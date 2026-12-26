"""Search, evidence and document fields on one loaded `Pipeline`, without any HTTP.

The API, the agent's tools and the evaluation call the same functions. Problems are raised as
`BadRequest` (the caller asked for something this pipeline cannot do) or `Unavailable` (Qdrant is
down); the API turns them into status codes. Every method that uses the GPU takes `RUN_LOCK`
itself, so callers must not hold it.
"""

import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import ValidationError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from ragscope.config import PipelineConfig, RerankConfig, RetrievalConfig
from ragscope.data.beir import dataset_name
from ragscope.gate.gate import GateConfig, evidence_score, passes, retrieval_fields
from ragscope.gate.signals import K_AGREE, compute_signals
from ragscope.generate.evidence import closest_sentences
from ragscope.pipeline import Pipeline, SearchResult
from ragscope.retrieve.filters import NoMatch, PaperFilter
from ragscope.rewrite import Rewrite

SCORER_SIGNALS = ("rerank_top", "logistic")  # gate signals that need the cross-encoder
NO_METADATA = "this corpus has no dates and categories to filter by"
AUTHORS_MAX = 300  # one kept arXiv paper (2507.06261) lists 60,660 characters of authors
# One query at a time on the GPU: per-stage timings stay honest and VRAM use stays bounded.
RUN_LOCK = threading.Lock()


class BadRequest(ValueError):
    """The settings or the query cannot be run on this pipeline."""


class Unavailable(RuntimeError):
    """The request is fine; something the server depends on is down."""


@dataclass(frozen=True)
class GateResult:
    score: float
    passed: bool
    calibrated: bool  # the request ran what the gate was calibrated on
    seconds: float


def cut_authors(authors: str | None) -> str | None:
    """Cut an author list longer than AUTHORS_MAX at the last ", " before it, add " et al."."""
    if authors is None or len(authors) <= AUTHORS_MAX:
        return authors
    cut = authors.rfind(", ", 0, AUTHORS_MAX)
    return authors[: cut if cut != -1 else AUTHORS_MAX] + " et al."


class SearchService:
    """`gate_scorer(question, doc_ids)` returns the cross-encoder score of each doc."""

    def __init__(
        self,
        pipeline: Pipeline,
        defaults: PipelineConfig,
        gate: GateConfig | None = None,
        gate_scorer: Callable[[str, list[str]], list[float]] | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.defaults = defaults
        self.gate = gate
        self.gate_scorer = gate_scorer

    def settings(
        self, retrieval: dict | None = None, rerank: dict | None = None
    ) -> tuple[RetrievalConfig, RerankConfig]:
        """The defaults with the given fields on top, checked against the loaded models."""
        retrieval = retrieval or {}
        try:
            r = RetrievalConfig(**self.defaults.retrieval.model_dump() | retrieval)
            rr = RerankConfig(**self.defaults.rerank.model_dump() | (rerank or {}))
        except ValidationError as exc:
            raise BadRequest("; ".join(e["msg"] for e in exc.errors())) from exc
        model = retrieval.get("dense_model")
        if model is not None and model not in self.pipeline.encoders:
            # check_loaded only looks at the dense model when the retriever uses one.
            raise BadRequest(f"dense model {model!r} not loaded")
        try:
            self.pipeline.check_loaded(r, rr)
        except ValueError as exc:
            raise BadRequest(str(exc)) from exc
        return r, rr

    def search(
        self,
        query: str,
        retrieval: RetrievalConfig,
        rerank: RerankConfig,
        k: int,
        trace_depth: int = 0,
        rewrite: Rewrite | None = None,
        only: PaperFilter | None = None,
    ) -> SearchResult:
        if only is not None and not self.has_metadata():
            raise BadRequest(NO_METADATA)
        with RUN_LOCK:
            return self._run(query, retrieval, rerank, k, trace_depth, rewrite, only)

    def check_filter(self, only: PaperFilter) -> None:
        """Raise BadRequest when no paper can match, before anything is counted or run."""
        if not self.has_metadata():
            raise BadRequest(NO_METADATA)
        if not any(only.matches(m) for m in self.pipeline.meta.values()):
            raise BadRequest("No paper matches the filter.")

    def has_metadata(self) -> bool:
        meta = self.pipeline.meta
        return bool(meta) and {"date", "categories"} <= next(iter(meta.values())).keys()

    def filter_options(self) -> dict | None:
        """The categories, most frequent first, and the first and last date."""
        if not self.has_metadata():
            return None
        meta = self.pipeline.meta.values()
        dates = [m["date"] for m in meta]
        return {
            "categories": Counter(c for m in meta for c in m["categories"]).most_common(),
            "date_min": min(dates),
            "date_max": max(dates),
        }

    def _run(
        self, query, retrieval, rerank, k, trace_depth, rewrite=None, only=None
    ) -> SearchResult:
        try:
            return self.pipeline.run(
                query, retrieval, rerank, k, trace_depth=trace_depth, rewrite=rewrite, only=only
            )
        except NoMatch as exc:
            raise BadRequest(str(exc)) from exc
        except (ResponseHandlingException, UnexpectedResponse) as exc:
            raise Unavailable(f"Qdrant does not answer: {exc}") from exc

    def score(self, text: str, doc_ids: list[str]) -> list[float]:
        """Cross-encoder score of each paper for `text`."""
        with RUN_LOCK:
            return self.gate_scorer(text, doc_ids)

    def document(self, rank: int, doc_id: str, score: float | None) -> dict:
        """What a person or a model needs to know about one ranked paper."""
        doc, meta = self.pipeline.docs[doc_id], self.pipeline.meta.get(doc_id, {})
        return {
            "rank": rank,
            "doc_id": doc_id,
            "score": None if score is None else float(score),  # None: the agent found it
            "title": doc.title,
            "abstract": doc.text,
            "authors": cut_authors(meta.get("authors")),
            "date": meta.get("date"),
            "categories": meta.get("categories"),
            "url": meta.get("url"),
        }

    def documents(self, ranking: dict[str, float], k: int | None = None) -> list[dict]:
        top = list(ranking.items())[:k]
        return [self.document(n, doc_id, score) for n, (doc_id, score) in enumerate(top, 1)]

    def closest_sentences(
        self, answer: str, abstracts: list[str], model: str
    ) -> tuple[list[dict], float]:
        """For each citation in `answer` the nearest sentence of its abstract, and the seconds it
        took. Empty on a server without a dense model."""
        encoders = self.pipeline.encoders
        encoder = encoders.get(model) or next(iter(encoders.values()), None)
        if encoder is None:
            return [], 0.0
        started = time.perf_counter()
        with RUN_LOCK:
            found = closest_sentences(answer, abstracts, encoder.encode_passages)
        return found, time.perf_counter() - started

    def check_gate_ready(self) -> None:
        if self.gate is None:
            raise BadRequest("gate requested but the server has no gate config")
        if self.gate_scorer is None and self.gate.signal in SCORER_SIGNALS:
            raise BadRequest("gate requested but the server has no gate scorer")

    def run_gate(
        self,
        query: str,
        res: SearchResult,
        retrieval: RetrievalConfig,
        rerank: RerankConfig,
        doc_ids: list[str],
        k_context: int,
        rewritten: bool = False,
    ) -> GateResult:
        """Score the evidence of the context docs `doc_ids` of one search (traced to K_AGREE)."""
        if retrieval.method != "hybrid":
            raise BadRequest(
                "the gate needs hybrid retrieval (BM25 and dense stages); "
                f"this request uses retriever {retrieval.method!r}"
            )
        started = time.perf_counter()
        with RUN_LOCK:
            if "bm25" not in res.stages or "dense" not in res.stages:
                # multi_query traces no per-text first stage: run the original query once more
                res = self._run(query, retrieval, rerank, len(res.ranking), K_AGREE)
            try:
                scorer = self.gate_scorer if self.gate.signal in SCORER_SIGNALS else None
                scores = scorer(query, doc_ids) if scorer else None
                signals = compute_signals(res, scores)
            except (ValueError, IndexError) as exc:  # empty ranking or context
                raise BadRequest(f"gate could not score this query: {exc}") from exc
        score = evidence_score(signals, self.gate)
        calibrated = (
            not rewritten
            and self.gate.dataset == dataset_name(self.defaults.dataset)
            and self.gate.retrieval == retrieval_fields(retrieval)
            and rerank.model is None
            and k_context == self.gate.k_context
        )
        seconds = time.perf_counter() - started
        return GateResult(score, passes(score, self.gate), calibrated, seconds)
