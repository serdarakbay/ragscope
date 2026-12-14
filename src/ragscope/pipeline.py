"""The retrieval pipeline a config describes: BM25 and/or dense -> fusion -> optional rerank.

`search` handles one query at a time so every stage gets an honest per-query latency.
"""

import time

from ragscope.config import PipelineConfig
from ragscope.data.beir import dataset_name
from ragscope.data.dataset import Dataset
from ragscope.retrieve.hybrid import rrf, weighted


class Pipeline:
    def __init__(self, cfg: PipelineConfig, dataset: Dataset):
        self.cfg = cfg
        self.docs = dataset.docs
        self.index_seconds: dict[str, float | None] = {}
        r = cfg.retrieval
        self.bm25 = self.encoder = self.index = self.reranker = None

        if r.method in ("bm25", "hybrid"):
            from ragscope.retrieve.bm25 import BM25Retriever

            start = time.perf_counter()
            self.bm25 = BM25Retriever(dataset.docs)
            self.index_seconds["bm25_index"] = time.perf_counter() - start

        if r.method in ("dense", "hybrid"):
            from ragscope.retrieve.dense import (
                DenseEncoder,
                QdrantIndex,
                encode_corpus_cached,
                model_slug,
            )

            name = dataset_name(cfg.dataset)
            self.encoder = DenseEncoder(r.dense_model)
            ids, emb, enc_s = encode_corpus_cached(
                self.encoder, dataset.docs, cfg.cache_dir / "embeddings" / name
            )
            self.index_seconds["corpus_encode"] = enc_s  # None = loaded from cache
            self.index = QdrantIndex(cfg.qdrant_url, f"{name}__{model_slug(r.dense_model)}")
            self.index_seconds["qdrant_upload"] = self.index.ensure(ids, emb)

        if cfg.rerank.model:
            from ragscope.rerank.cross_encoder import CrossEncoderReranker

            self.reranker = CrossEncoderReranker(cfg.rerank.model)

    def search(self, query: str) -> tuple[dict[str, float], dict[str, float]]:
        """Return (ranking best first, truncated to cfg.k; seconds per stage)."""
        r, timings, rankings = self.cfg.retrieval, {}, []

        if self.bm25 is not None:
            start = time.perf_counter()
            rankings.append(self.bm25.search(query, r.candidates))
            timings["bm25"] = time.perf_counter() - start

        if self.encoder is not None:
            start = time.perf_counter()
            vec = self.encoder.encode_queries([query])[0]
            timings["dense_encode"] = time.perf_counter() - start
            start = time.perf_counter()
            rankings.append(self.index.search(vec, r.candidates))
            timings["dense_search"] = time.perf_counter() - start

        if r.method == "hybrid":
            start = time.perf_counter()
            bm25_ranking, dense_ranking = rankings
            if r.fusion == "rrf":
                ranking = rrf([bm25_ranking, dense_ranking], k=r.rrf_k)
            else:
                ranking = weighted(
                    [bm25_ranking, dense_ranking], weights=[1 - r.dense_weight, r.dense_weight]
                )
            timings["fusion"] = time.perf_counter() - start
        else:
            ranking = rankings[0]

        if self.reranker is not None:
            start = time.perf_counter()
            ranking = self.reranker.rerank(query, ranking, self.docs, self.cfg.rerank.top_n)
            timings["rerank"] = time.perf_counter() - start

        timings["total"] = sum(timings.values())
        return dict(list(ranking.items())[: self.cfg.k]), timings
