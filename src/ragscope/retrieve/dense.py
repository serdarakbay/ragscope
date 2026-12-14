"""Dense retrieval: sentence-transformers encoder, embeddings cached on disk, search in Qdrant."""

import json
import time
from pathlib import Path

import numpy as np

from ragscope.data.dataset import Doc

_BGE_QUERY = "Represent this sentence for searching relevant passages: "

# model -> (query prefix, passage prefix), from each model card.
PREFIXES = {
    "BAAI/bge-small-en-v1.5": (_BGE_QUERY, ""),
    "BAAI/bge-base-en-v1.5": (_BGE_QUERY, ""),
    "intfloat/e5-base-v2": ("query: ", "passage: "),
}
DENSE_MODELS = list(PREFIXES)


def model_slug(model_name: str) -> str:
    return model_name.replace("/", "__")


class DenseEncoder:
    def __init__(self, model_name: str, batch_size: int = 64):
        if model_name not in PREFIXES:
            raise ValueError(f"No query/passage prefixes known for {model_name!r}")
        import torch
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.query_prefix, self.passage_prefix = PREFIXES[model_name]
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name)
        if torch.cuda.is_available():
            self.model.half()  # fp16: half the VRAM, faster on the RTX 4060

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        return self.model.encode(
            [prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 1000,
        ).astype(np.float32)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.query_prefix)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.passage_prefix)


def encode_corpus_cached(
    encoder, docs: dict[str, Doc], cache_dir: Path
) -> tuple[list[str], np.ndarray, float | None]:
    """Return (doc ids, embeddings, seconds spent encoding or None on a cache hit).

    Cache files: <cache_dir>/<model slug>.npy and .ids.json. A cache whose ids differ
    from the corpus is ignored and overwritten.
    """
    ids = list(docs)
    emb_path = cache_dir / f"{model_slug(encoder.name)}.npy"
    ids_path = emb_path.with_suffix(".ids.json")
    if emb_path.exists() and ids_path.exists():
        if json.loads(ids_path.read_text(encoding="utf-8")) == ids:
            return ids, np.load(emb_path), None

    start = time.perf_counter()
    emb = encoder.encode_passages([d.full_text for d in docs.values()])
    seconds = time.perf_counter() - start
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, emb)
    ids_path.write_text(json.dumps(ids), encoding="utf-8")
    return ids, emb, seconds


class QdrantIndex:
    """One Qdrant collection per (dataset, embedding model). Cosine distance, default HNSW."""

    def __init__(self, url: str, collection: str):
        from qdrant_client import QdrantClient

        self.client = QdrantClient(url=url, timeout=60)
        self.collection = collection

    def ensure(
        self, ids: list[str], vectors: np.ndarray, payloads: list[dict] | None = None
    ) -> float | None:
        """Create and fill the collection unless it already holds exactly these docs.

        Each point's payload is {"doc_id": id} plus payloads[i] if given.
        Returns upload seconds, or None if the existing collection was reused.
        """
        from qdrant_client import models

        if self.client.collection_exists(self.collection):
            info = self.client.get_collection(self.collection)
            if info.points_count == len(ids):
                return None
            self.client.delete_collection(self.collection)

        start = time.perf_counter()
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(
                size=vectors.shape[1], distance=models.Distance.COSINE
            ),
        )
        self.client.upload_collection(
            self.collection,
            vectors=vectors,
            ids=list(range(len(ids))),
            payload=[
                {"doc_id": doc_id} | (payloads[i] if payloads else {})
                for i, doc_id in enumerate(ids)
            ],
            batch_size=256,
            wait=True,
        )
        return time.perf_counter() - start

    def search(self, vector: np.ndarray, k: int) -> dict[str, float]:
        points = self.client.query_points(
            self.collection, query=vector.tolist(), limit=k, with_payload=True
        ).points
        return {p.payload["doc_id"]: float(p.score) for p in points}
