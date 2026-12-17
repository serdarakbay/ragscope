"""The HTTP API: one preloaded `Pipeline` behind POST /search, GET /health and GET /config.

Each /search request may override the server's default settings (any field left out, or null,
takes the default; only an explicit `"rerank_model": null` means "no reranking"). The response
carries the ranking with display metadata, a trace of each stage's top docs, per-stage
milliseconds and the settings that were actually used.
A 422 `detail` is FastAPI's validation list for a malformed body, and `{"message", "options"}`
for settings the server cannot run.
"""

import threading
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
)

from ragscope.config import PipelineConfig, RerankConfig, RetrievalConfig
from ragscope.pipeline import Pipeline

K_MAX = 100
QUERY_MAX = 1000
AUTHORS_MAX = 300  # one kept arXiv paper (2507.06261) lists 60,660 characters of authors
# One query at a time on the GPU: per-stage timings stay honest and VRAM use stays bounded.
_RUN_LOCK = threading.Lock()


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=QUERY_MAX)
    ]
    retriever: Literal["bm25", "dense", "hybrid"] | None = None
    dense_model: str | None = None
    fusion: Literal["rrf", "weighted"] | None = None
    rrf_k: int | None = Field(None, ge=1)
    dense_weight: float | None = Field(None, ge=0.0, le=1.0)
    rerank_model: str | None = None
    rerank_top_n: int | None = Field(None, ge=1, le=100)
    rewrite: str = "none"
    k: int | None = Field(None, ge=1, le=K_MAX)
    trace_depth: int = Field(20, ge=0, le=100)

    @field_validator("rewrite")
    @classmethod
    def _no_rewrite_yet(cls, value: str) -> str:
        if value != "none":
            raise ValueError("query rewriting arrives in M3; only 'none' is supported")
        return value


def cut_authors(authors: str | None) -> str | None:
    """Cut an author list longer than AUTHORS_MAX at the last ", " before it, add " et al."."""
    if authors is None or len(authors) <= AUTHORS_MAX:
        return authors
    cut = authors.rfind(", ", 0, AUTHORS_MAX)
    return authors[: cut if cut != -1 else AUTHORS_MAX] + " et al."


def _override(base: BaseModel, **values) -> dict:
    """The base config's fields, with every value the request gave (not None) on top."""
    return base.model_dump() | {key: v for key, v in values.items() if v is not None}


def _settings(r: RetrievalConfig, rerank: RerankConfig, k: int, rewrite: str) -> dict:
    return {
        "retriever": r.method,
        "dense_model": r.dense_model if r.method != "bm25" else None,  # BM25 uses no model
        "fusion": r.fusion,
        "rrf_k": r.rrf_k,
        "dense_weight": r.dense_weight,
        "rerank_model": rerank.model,
        "rerank_top_n": rerank.top_n,
        "k": k,
        "rewrite": rewrite,
    }


def create_app(pipeline: Pipeline, defaults: PipelineConfig) -> FastAPI:
    app = FastAPI(title="ragscope")
    bm25, dense = pipeline.bm25 is not None, bool(pipeline.encoders)
    options = {
        "retriever": [
            m for m, ok in (("bm25", bm25), ("dense", dense), ("hybrid", bm25 and dense)) if ok
        ],
        "dense_model": list(pipeline.encoders),
        "fusion": ["rrf", "weighted"],
        "rerank_model": [None, *pipeline.rerankers],
        "rewrite": ["none"],
        "k_max": K_MAX,
    }

    def reject(message: str) -> HTTPException:
        return HTTPException(status_code=422, detail={"message": message, "options": options})

    @app.post("/search")
    def search(req: SearchRequest) -> dict:
        try:
            retrieval = RetrievalConfig(
                **_override(
                    defaults.retrieval,
                    method=req.retriever,
                    dense_model=req.dense_model,
                    fusion=req.fusion,
                    rrf_k=req.rrf_k,
                    dense_weight=req.dense_weight,
                )
            )
            # Omitted rerank_model takes the default; an explicit null turns reranking off.
            explicit = "rerank_model" in req.model_fields_set
            rerank = RerankConfig(
                **_override(defaults.rerank, top_n=req.rerank_top_n)
                | {"model": req.rerank_model if explicit else defaults.rerank.model}
            )
        except ValidationError as exc:
            raise reject("; ".join(e["msg"] for e in exc.errors())) from exc
        if req.dense_model is not None and req.dense_model not in pipeline.encoders:
            # check_loaded only looks at the dense model when the retriever uses one.
            raise reject(f"dense model {req.dense_model!r} not loaded")
        try:
            pipeline.check_loaded(retrieval, rerank)
        except ValueError as exc:
            raise reject(str(exc)) from exc
        k = req.k if req.k is not None else defaults.k
        with _RUN_LOCK:
            res = pipeline.run(req.query, retrieval, rerank, k, trace_depth=req.trace_depth)

        results = []
        for rank, (doc_id, score) in enumerate(res.ranking.items(), start=1):
            doc, meta = pipeline.docs[doc_id], pipeline.meta.get(doc_id, {})
            results.append(
                {
                    "rank": rank,
                    "doc_id": doc_id,
                    "score": float(score),
                    "title": doc.title,
                    "abstract": doc.text,
                    "authors": cut_authors(meta.get("authors")),
                    "date": meta.get("date"),
                    "categories": meta.get("categories"),
                    "url": meta.get("url"),
                }
            )
        stages = {
            stage: [
                {"rank": i, "doc_id": doc_id, "score": float(score)}
                for i, (doc_id, score) in enumerate(ranking, start=1)
            ]
            for stage, ranking in res.stages.items()
        }
        return {
            "results": results,
            "trace": {"stages": stages, "rerank_moves": res.rerank_moves},
            "timings_ms": {stage: round(s * 1000, 3) for stage, s in res.timings.items()},
            "settings": _settings(retrieval, rerank, k, req.rewrite),
        }

    @app.get("/health")
    def health() -> dict:
        qdrant = None  # no dense model loaded: Qdrant is not used
        if pipeline.indexes:
            try:
                next(iter(pipeline.indexes.values())).client.get_collections()
                qdrant = True
            except Exception:  # any connection or HTTP error means Qdrant is not usable
                qdrant = False
        return {
            "status": "ok",
            "n_docs": len(pipeline.docs),
            "bm25": bm25,
            "dense_models": list(pipeline.encoders),
            "rerank_models": list(pipeline.rerankers),
            "qdrant": qdrant,
        }

    @app.get("/config")
    def config() -> dict:
        return {
            "defaults": _settings(defaults.retrieval, defaults.rerank, defaults.k, "none"),
            "options": options,
        }

    return app
