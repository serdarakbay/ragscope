"""The HTTP API: one preloaded `Pipeline` behind POST /search, GET /health and GET /config.

Each /search request may override the server's default settings (any field left out, or null,
takes the default; only an explicit `"rerank_model": null` means "no reranking"). The response
carries the ranking with display metadata, a trace of each stage's top docs, per-stage
milliseconds and the settings that were actually used.
POST /ask adds a cited answer from the top `k_context` results; /search and /ask can rewrite the
query first with the server's rewrite LLM.
A 422 `detail` is FastAPI's validation list for a malformed body, and `{"message", "options"}`
for settings the server cannot run.
"""

import threading
from collections.abc import Callable
from functools import partial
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

from ragscope.config import LLMConfig, PipelineConfig, RerankConfig, RetrievalConfig
from ragscope.generate.answer import answer_question
from ragscope.llm import (
    BudgetExceeded,
    LLMClient,
    LLMHTTPError,
    LLMUnavailable,
    QuotaExhausted,
    make_client,
    read_env_key,
)
from ragscope.llm.http import get_json
from ragscope.pipeline import Pipeline
from ragscope.rewrite import REWRITE_MODES, rewrite_query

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
    def _known_rewrite_mode(cls, value: str) -> str:
        if value not in REWRITE_MODES:
            raise ValueError(f"rewrite must be one of {list(REWRITE_MODES)}")
        return value


class AskRequest(SearchRequest):
    generator: str | None = None  # a name from /config options; None takes the first available
    k_context: int = Field(5, ge=1, le=10)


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


def backend_reachable(base_url: str) -> bool:
    """True when a local LLM server answers GET {base_url}/models within 1 s."""
    try:
        get_json(f"{base_url.rstrip('/')}/models", timeout=1.0)
        return True
    except (LLMUnavailable, LLMHTTPError, ValueError):  # ValueError: a 200 that is not JSON
        return False


def _usable(cfg: LLMConfig) -> bool:
    """Gemini needs its key; a local backend needs to answer."""
    if cfg.backend == "gemini":
        return read_env_key(cfg.api_key_env) is not None
    return backend_reachable(cfg.base_url)


def _default_client_factory(defaults: PipelineConfig) -> Callable[[LLMConfig], LLMClient]:
    return partial(make_client, cache_dir=defaults.cache_dir)


def create_app(
    pipeline: Pipeline,
    defaults: PipelineConfig,
    *,
    llm_configs: dict[str, LLMConfig] | None = None,
    rewrite_config: LLMConfig | None = None,
    client_factory: Callable[[LLMConfig], LLMClient] | None = None,
) -> FastAPI:
    """`llm_configs` maps generator names ("<backend>:<model>") to configs; `rewrite_config` is
    the LLM used for query rewriting. Clients are built on first use and kept."""
    app = FastAPI(title="ragscope")
    llm_configs = llm_configs or {}
    client_factory = client_factory or _default_client_factory(defaults)
    clients: dict[str, LLMClient] = {}
    bm25, dense = pipeline.bm25 is not None, bool(pipeline.encoders)
    fixed_options = {
        "retriever": [
            m for m, ok in (("bm25", bm25), ("dense", dense), ("hybrid", bm25 and dense)) if ok
        ],
        "dense_model": list(pipeline.encoders),
        "fusion": ["rrf", "weighted"],
        "rerank_model": [None, *pipeline.rerankers],
        "rewrite": list(REWRITE_MODES) if rewrite_config else ["none"],
        "k_max": K_MAX,
    }

    def available_generators() -> list[str]:
        # Checked on every call: a server can come up or go down while the API runs.
        return [name for name, cfg in llm_configs.items() if _usable(cfg)]

    def current_options() -> dict:
        return {**fixed_options, "generator": available_generators()}

    def reject(message: str) -> HTTPException:
        return HTTPException(
            status_code=422, detail={"message": message, "options": current_options()}
        )

    def client_for(name: str, cfg: LLMConfig) -> LLMClient:
        if name not in clients:
            clients[name] = client_factory(cfg)
        return clients[name]

    def llm_failure(what: str, exc: Exception) -> HTTPException:
        return reject(f"{what} failed: {exc}")

    def run_search(req: SearchRequest, min_k: int = 0):
        """Validate the request, rewrite the query if asked, run the pipeline. The caller holds
        `_RUN_LOCK`. Retrieves max(k, min_k) docs; the returned k is the requested one."""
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
        rewrite = None
        if req.rewrite != "none":
            if rewrite_config is None:
                raise reject(f"rewrite {req.rewrite!r} needs a rewrite LLM; none is configured")
            try:
                llm = client_for("rewrite", rewrite_config)
                rewrite = rewrite_query(llm, req.query, req.rewrite)
            except (
                LLMUnavailable,
                LLMHTTPError,
                QuotaExhausted,
                BudgetExceeded,
                ValueError,
            ) as exc:
                raise llm_failure("rewrite", exc) from exc
        res = pipeline.run(
            req.query,
            retrieval,
            rerank,
            max(k, min_k),
            trace_depth=req.trace_depth,
            rewrite=rewrite,
        )
        return res, retrieval, rerank, k

    def doc_fields(rank: int, doc_id: str, score: float) -> dict:
        doc, meta = pipeline.docs[doc_id], pipeline.meta.get(doc_id, {})
        return {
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

    def trace_of(res, rewrite: str) -> dict:
        stages = {
            stage: [
                {"rank": i, "doc_id": doc_id, "score": float(score)}
                for i, (doc_id, score) in enumerate(ranking, start=1)
            ]
            for stage, ranking in res.stages.items()
        }
        trace = {"stages": stages, "rerank_moves": res.rerank_moves}
        if rewrite != "none":
            trace["queries"] = res.queries
        return trace

    @app.post("/search")
    def search(req: SearchRequest) -> dict:
        with _RUN_LOCK:
            res, retrieval, rerank, k = run_search(req)
        results = [
            doc_fields(rank, doc_id, score)
            for rank, (doc_id, score) in enumerate(res.ranking.items(), start=1)
        ]
        return {
            "results": results,
            "trace": trace_of(res, req.rewrite),
            "timings_ms": {stage: round(s * 1000, 3) for stage, s in res.timings.items()},
            "settings": _settings(retrieval, rerank, k, req.rewrite),
        }

    @app.post("/ask")
    def ask(req: AskRequest) -> dict:
        if req.generator is not None:
            name = req.generator
            if name not in llm_configs or not _usable(llm_configs[name]):
                raise reject(f"generator {name!r} is not available")
        else:
            available = available_generators()
            if not available:
                raise reject("no generator is available")
            name = available[0]
        with _RUN_LOCK:
            res, retrieval, rerank, k = run_search(req, min_k=req.k_context)
            sources = [
                doc_fields(rank, doc_id, score)
                for rank, (doc_id, score) in enumerate(
                    list(res.ranking.items())[: req.k_context], 1
                )
            ]
            try:
                llm = client_for(name, llm_configs[name])
                answer = answer_question(
                    llm,
                    req.query,
                    [
                        {"doc_id": s["doc_id"], "title": s["title"], "text": s["abstract"]}
                        for s in sources
                    ],
                )
            except (
                LLMUnavailable,
                LLMHTTPError,
                QuotaExhausted,
                BudgetExceeded,
                ValueError,
            ) as exc:
                raise llm_failure(f"generation with {name!r}", exc) from exc
        by_id = {s["doc_id"]: (n, s) for n, s in enumerate(sources, start=1)}
        citations = [
            {
                "n": by_id[d][0],
                "doc_id": d,
                "title": by_id[d][1]["title"],
                "url": by_id[d][1]["url"],
            }
            for d in answer.cited_doc_ids
        ]
        timings = {stage: round(s * 1000, 3) for stage, s in res.timings.items()}
        timings["generation"] = round(answer.seconds * 1000, 3)
        timings["total"] = round(timings["total"] + timings["generation"], 3)
        return {
            "answer": answer.text,
            "citations": citations,
            "invalid_citations": answer.invalid_citations,
            "abstained": answer.abstained,
            "uncited": answer.uncited,
            "results": sources,
            "trace": trace_of(res, req.rewrite),
            "timings_ms": timings,
            "settings": _settings(retrieval, rerank, k, req.rewrite)
            | {"generator": name, "k_context": req.k_context},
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
            "options": current_options(),
        }

    return app
