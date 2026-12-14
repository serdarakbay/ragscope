"""Sparse retrieval with bm25s (Lucene BM25, k1=1.5, b=0.75), English stopwords + stemmer."""

import json
import time
from pathlib import Path

import bm25s
import Stemmer

from ragscope.data.dataset import Doc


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

    def search(self, query: str, k: int) -> dict[str, float]:
        """Top-k {doc_id: score}. Docs with score 0 (no shared term) are dropped."""
        tokens = bm25s.tokenize(
            [query], stopwords="en", stemmer=self.stemmer, return_ids=False, show_progress=False
        )
        idx, scores = self.model.retrieve(tokens, k=min(k, len(self.ids)), show_progress=False)
        return {self.ids[i]: float(s) for i, s in zip(idx[0], scores[0], strict=True) if s > 0}

    @classmethod
    def load(cls, cache_dir: Path) -> "BM25Retriever":
        self = cls.__new__(cls)
        self.ids = json.loads((cache_dir / "ids.json").read_text(encoding="utf-8"))
        self.stemmer = Stemmer.Stemmer("english")
        self.model = bm25s.BM25.load(cache_dir, show_progress=False)
        return self

    def save(self, cache_dir: Path) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.model.save(cache_dir, show_progress=False)
        (cache_dir / "ids.json").write_text(json.dumps(self.ids), encoding="utf-8")


def load_or_build_bm25(
    docs: dict[str, Doc], cache_dir: Path | None
) -> tuple[BM25Retriever, float | None]:
    """Return (retriever, seconds spent building or None on a cache hit).

    Cache: bm25s files + ids.json in cache_dir. A cache whose ids differ from the corpus
    is ignored and overwritten. cache_dir=None always builds and writes nothing.
    """
    ids_path = cache_dir / "ids.json" if cache_dir else None
    if ids_path and ids_path.exists():
        if json.loads(ids_path.read_text(encoding="utf-8")) == list(docs):
            return BM25Retriever.load(cache_dir), None

    start = time.perf_counter()
    retriever = BM25Retriever(docs)
    seconds = time.perf_counter() - start
    if cache_dir:
        retriever.save(cache_dir)
    return retriever, seconds
