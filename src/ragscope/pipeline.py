"""The retrieval pipeline: BM25 and/or dense -> fusion -> optional rerank.

`Pipeline` loads its components once: what the config uses, or with `preload_all=True` BM25,
every dense model and every reranker (the API server picks among them per request).
`run` handles one query with per-call settings and returns the ranking, per-stage seconds and,
if asked, a trace of each stage's top docs. `search` is `run` with the config's own settings
(what the M1 eval runner calls). With `read_only=True` it never writes
to Qdrant. One query at a time, so every stage gets an honest latency.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ragscope.config import PipelineConfig, RerankConfig, RetrievalConfig
from ragscope.data.beir import dataset_name
from ragscope.data.dataset import Dataset, corpus_fingerprint
from ragscope.rerank.cross_encoder import RERANK_MODELS, CrossEncoderReranker
from ragscope.retrieve.bm25 import BM25Retriever, load_or_build_bm25
from ragscope.retrieve.dense import (
    DENSE_MODELS,
    DenseEncoder,
    MemoryIndex,
    QdrantIndex,
    encode_corpus_cached,
    model_slug,
)
from ragscope.retrieve.filters import NoMatch, PaperFilter
from ragscope.retrieve.hybrid import rrf, weighted
from ragscope.rewrite import Rewrite


@dataclass
class SearchResult:
    ranking: dict[str, float]  # final ranking, best first, cut to k
    timings: dict[str, float]  # seconds per stage, then "total"
    stages: dict[str, list[tuple[str, float]]] = field(default_factory=dict)  # trace
    rerank_moves: list[dict] = field(default_factory=list)  # {"doc_id", "before", "after"}
    queries: list[str] = field(default_factory=list)  # the texts actually searched


class Pipeline:
    def __init__(
        self,
        cfg: PipelineConfig,
        dataset: Dataset,
        *,
        preload_all: bool = False,
        read_only: bool = False,
        also: Sequence[str] = (),  # dense models to load next to the others
    ):
        self.cfg = cfg
        self.read_only = read_only
        self.docs = dataset.docs
        self.meta = dataset.meta
        self.index_seconds: dict[str, float | None] = {}  # None = loaded from cache
        self.bm25: BM25Retriever | None = None
        self.encoders: dict[str, DenseEncoder] = {}
        self.indexes: dict[str, QdrantIndex | MemoryIndex] = {}
        self.rerankers: dict[str, CrossEncoderReranker] = {}
        r, name = cfg.retrieval, dataset_name(cfg.dataset)
        # Caches and Qdrant collections are keyed on the exact corpus (hashed once here).
        self.fingerprint = corpus_fingerprint(dataset.docs)

        if preload_all or r.method in ("bm25", "hybrid"):
            bm25_dir = cfg.cache_dir / "bm25" / name if r.bm25_cache else None
            self.bm25, self.index_seconds["bm25_index"] = load_or_build_bm25(
                dataset.docs, bm25_dir, self.fingerprint
            )

        # The config's own models always load; preload_all adds every known one.
        dense_models = [r.dense_model] if r.method in ("dense", "hybrid") else []
        rerank_models = [cfg.rerank.model] if cfg.rerank.model else []
        if preload_all:
            dense_models = list(dict.fromkeys(DENSE_MODELS + dense_models))
            rerank_models = list(dict.fromkeys(RERANK_MODELS + rerank_models))
        dense_models = list(dict.fromkeys([*dense_models, *also]))
        for model in dense_models:
            self._load_dense(model, dataset, name, several=len(dense_models) > 1)
        for model in rerank_models:
            self.rerankers[model] = CrossEncoderReranker(model)

    def _load_dense(self, model: str, dataset: Dataset, name: str, several: bool) -> None:
        """Load the encoder; encode the corpus and fill Qdrant only if the collection was not
        already built from this exact corpus (then the cached embeddings are not even read)."""
        suffix = f"[{model_slug(model)}]" if several else ""  # one model: M1 key names
        encoder = DenseEncoder(model)
        if self.cfg.vector_store == "memory":
            ids, emb, enc_s = encode_corpus_cached(
                encoder,
                dataset.docs,
                self.cfg.cache_dir / "embeddings" / name,
                self.fingerprint,
                cached_only=self.read_only,
            )
            self.index_seconds["corpus_encode" + suffix] = enc_s
            self.encoders[model] = encoder
            self.indexes[model] = MemoryIndex(ids, emb)
            return
        # A server searches one query at a time: a Qdrant that hangs must not hold it for a minute.
        timeout = 5 if self.read_only else 60
        index = QdrantIndex(self.cfg.qdrant_url, f"{name}__{model_slug(model)}", timeout)
        if index.matches(self.fingerprint, len(dataset.docs)):
            if dataset.meta and not self.read_only:
                index.index_payloads()  # an older version, or a run stopped halfway, made none
            index.wait_until_indexed(confirmations=1, read_only=self.read_only)
            enc_s = upload_s = None
        elif self.read_only:  # building would delete a collection made from another corpus
            raise ValueError(
                f"Qdrant collection {index.collection!r} at {self.cfg.qdrant_url} was not built "
                "from this corpus; run `ragscope index` first"
            )
        else:
            ids, emb, enc_s = encode_corpus_cached(
                encoder, dataset.docs, self.cfg.cache_dir / "embeddings" / name, self.fingerprint
            )
            payloads = [dataset.meta[i] for i in ids] if dataset.meta else None
            upload_s = index.ensure(ids, emb, self.fingerprint, payloads)
        self.index_seconds["corpus_encode" + suffix] = enc_s
        self.index_seconds["qdrant_upload" + suffix] = upload_s
        self.encoders[model] = encoder
        self.indexes[model] = index

    def check_loaded(self, r: RetrievalConfig, rerank: RerankConfig) -> None:
        """Raise ValueError, naming what is loaded, if the settings need a missing component."""
        if r.method != "dense" and self.bm25 is None:
            raise ValueError(f"BM25 not loaded; loaded dense models: {list(self.encoders)}")
        if r.method != "bm25" and r.dense_model not in self.encoders:
            raise ValueError(
                f"dense model {r.dense_model!r} not loaded; loaded: {list(self.encoders)}"
            )
        if rerank.model and rerank.model not in self.rerankers:
            raise ValueError(
                f"reranker {rerank.model!r} not loaded; loaded: {list(self.rerankers)}"
            )

    def warm_up(self) -> None:
        """Run one throwaway query through every loaded encoder and reranker (cold CUDA kernels).

        Nothing is timed or saved. It warms the model kernels only;
        the Qdrant search may still be cold.
        """
        for encoder in self.encoders.values():
            encoder.encode_queries(["warm up"])
        ranking = {doc_id: 0.0 for doc_id in list(self.docs)[:2]}
        for reranker in self.rerankers.values():
            reranker.rerank("warm up", ranking, self.docs, top_n=len(ranking))

    def _first_stage(
        self,
        text: str,
        r: RetrievalConfig,
        timings: dict[str, float],
        trace,
        as_passage: bool,
        only: PaperFilter | None = None,
        mask: np.ndarray | None = None,
    ) -> dict[str, float]:
        """BM25 and/or dense, then hybrid fusion, for one text. Stage seconds are added to
        `timings` (summed when called once per rewritten text)."""
        bm25_ranking: dict[str, float] = {}
        dense_ranking: dict[str, float] = {}

        def add(stage: str, start: float) -> None:
            timings[stage] = timings.get(stage, 0.0) + time.perf_counter() - start

        if r.method != "dense":
            start = time.perf_counter()
            bm25_ranking = self.bm25.search(
                text, r.candidates, **({} if mask is None else {"mask": mask})
            )
            add("bm25", start)
            trace("bm25", bm25_ranking)

        if r.method != "bm25":
            encoder = self.encoders[r.dense_model]
            start = time.perf_counter()
            encode = encoder.encode_passages if as_passage else encoder.encode_queries
            vec = encode([text])[0]
            add("dense_encode", start)
            start = time.perf_counter()
            index, only_args = self.indexes[r.dense_model], {}
            if only:
                in_memory = self.cfg.vector_store == "memory"
                only_args = {"mask": mask} if in_memory else {"only": only}
            dense_ranking = index.search(vec, r.candidates, **only_args)
            add("dense_search", start)
            trace("dense", dense_ranking)

        if r.method != "hybrid":
            return bm25_ranking if r.method == "bm25" else dense_ranking
        start = time.perf_counter()
        if r.fusion == "rrf":
            ranking = rrf([bm25_ranking, dense_ranking], k=r.rrf_k)
        else:
            ranking = weighted(
                [bm25_ranking, dense_ranking], weights=[1 - r.dense_weight, r.dense_weight]
            )
        add("fusion", start)
        trace("fused", ranking)
        return ranking

    def run(
        self,
        query: str,
        retrieval: RetrievalConfig,
        rerank: RerankConfig,
        k: int,
        trace_depth: int = 0,
        rewrite: Rewrite | None = None,
        only: PaperFilter | None = None,
    ) -> SearchResult:
        """Run one query. `stages` holds the top `trace_depth` docs of each stage that ran.
        With `only`, both retrievers search among the matching papers; NoMatch if there is none.

        With a rewrite (mode other than "none") the first stage runs once per rewritten text and
        several rankings are fused by RRF; the reranker still scores against the original `query`.
        Per-text first-stage traces would overwrite each other, so with several texts only
        `rewrite_fused` and the later stages are traced.
        """
        self.check_loaded(retrieval, rerank)
        r = retrieval
        timings: dict[str, float] = {}
        stages: dict[str, list[tuple[str, float]]] = {}

        def trace(stage: str, ranking: dict[str, float], depth: int = trace_depth) -> None:
            if depth > 0:
                stages[stage] = list(ranking.items())[:depth]

        if rewrite is None or rewrite.mode == "none":
            texts, as_passage = [query], False
        else:
            texts, as_passage = rewrite.queries, rewrite.as_passage
            timings["rewrite"] = rewrite.seconds

        first_stage_trace = trace if len(texts) == 1 else lambda *args, **kwargs: None
        mask = None
        if only:
            start = time.perf_counter()
            mask = only.mask(list(self.docs), self.meta)
            timings["filter"] = time.perf_counter() - start
            if not mask.any():
                raise NoMatch("No paper matches the filter.")
        rankings = [
            self._first_stage(t, r, timings, first_stage_trace, as_passage, only, mask)
            for t in texts
        ]
        if len(rankings) == 1:
            ranking = rankings[0]
        else:
            start = time.perf_counter()
            ranking = rrf(rankings, k=60)
            timings["rewrite_fusion"] = time.perf_counter() - start
            trace("rewrite_fused", ranking)

        before_rerank = None
        if rerank.model:
            before_rerank = ranking
            start = time.perf_counter()
            ranking = self.rerankers[rerank.model].rerank(query, ranking, self.docs, rerank.top_n)
            timings["rerank"] = time.perf_counter() - start
            # Only the top_n carry cross-encoder scores; the tail below has placeholder scores.
            trace("reranked", ranking, depth=min(trace_depth, rerank.top_n))

        timings["total"] = sum(timings.values())
        top = dict(list(ranking.items())[:k])
        moves = []
        if before_rerank is not None:
            rank_before = {doc_id: i for i, doc_id in enumerate(before_rerank, start=1)}
            moves = [
                {"doc_id": doc_id, "before": rank_before[doc_id], "after": i}
                for i, doc_id in enumerate(top, start=1)
            ]
        return SearchResult(top, timings, stages, moves, texts)

    def search(self, query: str) -> tuple[dict[str, float], dict[str, float]]:
        """Return (ranking best first, truncated to cfg.k; seconds per stage)."""
        res = self.run(query, self.cfg.retrieval, self.cfg.rerank, self.cfg.k)
        return res.ranking, res.timings
