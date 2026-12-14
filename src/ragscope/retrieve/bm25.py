"""Sparse retrieval with bm25s (Lucene BM25, k1=1.5, b=0.75), English stopwords + stemmer."""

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
