"""Sparse retrieval with bm25s (Lucene BM25, k1=1.5, b=0.75), English stopwords + stemmer."""

import time
from pathlib import Path

import bm25s
import numpy as np
import Stemmer

from ragscope.data.dataset import Doc, corpus_fingerprint


class BM25Retriever:
    def __init__(self, docs: dict[str, Doc]):
        self.ids = list(docs)
        self.stemmer = Stemmer.Stemmer("english")
        tokens = bm25s.tokenize(
            [d.full_text for d in docs.values()],
            stopwords="en",
            stemmer=self.stemmer,
            show_progress=False,
        )
        self.model = bm25s.BM25()
        self.model.index(tokens, show_progress=False)

    def search(self, query: str, k: int, mask: np.ndarray | None = None) -> dict[str, float]:
        """Top-k {doc_id: score}. Docs with score 0 (no shared term, or masked out) are dropped."""
        tokens = bm25s.tokenize(
            [query], stopwords="en", stemmer=self.stemmer, return_ids=False, show_progress=False
        )
        idx, scores = self.model.retrieve(
            tokens, k=min(k, len(self.ids)), show_progress=False, weight_mask=mask
        )
        return {self.ids[i]: float(s) for i, s in zip(idx[0], scores[0], strict=True) if s > 0}

    @classmethod
    def load(cls, cache_dir: Path, ids: list[str]) -> "BM25Retriever":
        self = cls.__new__(cls)
        self.ids = ids
        self.stemmer = Stemmer.Stemmer("english")
        self.model = bm25s.BM25.load(cache_dir, show_progress=False)
        return self

    def save(self, cache_dir: Path, fingerprint: str) -> None:
        """Write the bm25s files, then the corpus fingerprint last: a crash mid-save leaves
        no fingerprint, so the half-written cache is never trusted."""
        cache_dir.mkdir(parents=True, exist_ok=True)
        fp_path = cache_dir / "fingerprint"
        fp_path.unlink(missing_ok=True)
        self.model.save(cache_dir, show_progress=False)
        fp_path.write_text(fingerprint, encoding="utf-8")


def load_or_build_bm25(
    docs: dict[str, Doc], cache_dir: Path | None, fingerprint: str | None = None
) -> tuple[BM25Retriever, float | None]:
    """Return (retriever, seconds spent building or None on a cache hit).

    Cache: bm25s files + a `fingerprint` file (see `corpus_fingerprint`) in cache_dir. A cache
    built from any other corpus, or one that fails to load, is rebuilt and overwritten.
    cache_dir=None always builds and writes nothing.
    """
    if cache_dir:
        fingerprint = fingerprint or corpus_fingerprint(docs)
        fp_path = cache_dir / "fingerprint"
        if fp_path.exists() and fp_path.read_text(encoding="utf-8") == fingerprint:
            try:
                return BM25Retriever.load(cache_dir, list(docs)), None
            except Exception:  # damaged files: fall through and rebuild
                pass

    start = time.perf_counter()
    retriever = BM25Retriever(docs)
    seconds = time.perf_counter() - start
    if cache_dir:
        retriever.save(cache_dir, fingerprint)
    return retriever, seconds
