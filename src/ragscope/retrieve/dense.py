"""Dense retrieval: sentence-transformers encoder, embeddings cached on disk, search in Qdrant."""

import json
import logging
import time
from pathlib import Path

import numpy as np

from ragscope.data.dataset import Doc, corpus_fingerprint
from ragscope.env import read_env_key
from ragscope.hf import load_local_first
from ragscope.retrieve.filters import PaperFilter

logger = logging.getLogger(__name__)

_BGE_QUERY = "Represent this sentence for searching relevant passages: "

SPECTER3 = "allenai/specter3-base"

# model -> (query prefix, passage prefix), from each model card.
PREFIXES = {
    "BAAI/bge-small-en-v1.5": (_BGE_QUERY, ""),
    "BAAI/bge-base-en-v1.5": (_BGE_QUERY, ""),
    "intfloat/e5-base-v2": ("query: ", "passage: "),
    SPECTER3: (
        "Instruct: Given a query, find relevant scientific papers using their title and abstract."
        "\nQuery: ",
        "",
    ),
}
# Loaded only by name (`ragscope serve --also`): with every model and vLLM on one 8 GB GPU, SPECTER3
# leaves almost no memory, and encoding the arXiv corpus with it takes about 80 minutes.
OPTIONAL_MODELS = [SPECTER3]
DENSE_MODELS = [m for m in PREFIXES if m not in OPTIONAL_MODELS]


def model_slug(model_name: str) -> str:
    return model_name.replace("/", "__")


def document_text(model_name: str, doc: Doc) -> str:
    """The text of a paper as its model card wants it.

    The cache and the collection know the corpus, not this format: after a change here, of a prefix
    or of max_seq_length, delete both."""
    return (
        f"Title: {doc.title}\n\nAbstract: {doc.text}" if model_name == SPECTER3 else doc.full_text
    )


class DenseEncoder:
    def __init__(self, model_name: str, batch_size: int = 64):
        if model_name not in PREFIXES:
            raise ValueError(f"No query/passage prefixes known for {model_name!r}")
        import torch
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.query_prefix, self.passage_prefix = PREFIXES[model_name]
        self.batch_size = batch_size
        self.model = load_local_first(SentenceTransformer, model_name)
        if model_name == SPECTER3:
            self.model.max_seq_length = 1024  # as measured; a longer abstract is cut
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


def _cache_is_current(emb_path: Path, ids: list[str], fingerprint: str) -> bool:
    fp_path = emb_path.with_suffix(".fingerprint")
    if not emb_path.exists():
        return False
    if fp_path.exists():
        return fp_path.read_text(encoding="utf-8") == fingerprint
    # Caches written before fingerprints existed (all of M1) stored only the id list. Those
    # corpora were never edited, so a matching id list is trusted once: the fingerprint is
    # written and the old id file removed, so this upgrade can never fire a second time.
    ids_path = emb_path.with_suffix(".ids.json")
    if ids_path.exists() and json.loads(ids_path.read_text(encoding="utf-8")) == ids:
        fp_path.write_text(fingerprint, encoding="utf-8")
        ids_path.unlink()
        return True
    return False


def encode_corpus_cached(
    encoder,
    docs: dict[str, Doc],
    cache_dir: Path,
    fingerprint: str | None = None,
    cached_only: bool = False,
) -> tuple[list[str], np.ndarray, float | None]:
    """Return (doc ids, embeddings, seconds spent encoding or None on a cache hit).

    Cache files: <cache_dir>/<model slug>.npy and .fingerprint (see `corpus_fingerprint`).
    A cache built from any other corpus is ignored and overwritten, or an error if `cached_only`.
    """
    ids = list(docs)
    fingerprint = fingerprint or corpus_fingerprint(docs)
    emb_path = cache_dir / f"{model_slug(encoder.name)}.npy"
    if _cache_is_current(emb_path, ids, fingerprint):
        try:
            return ids, np.load(emb_path), None
        except (OSError, ValueError, EOFError):  # damaged file: encode again and overwrite it
            pass

    if cached_only:
        raise ValueError(f"no vectors of this corpus in {emb_path}; run `ragscope index` first")
    start = time.perf_counter()
    emb = encoder.encode_passages([document_text(encoder.name, d) for d in docs.values()])
    seconds = time.perf_counter() - start
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp_path = emb_path.with_suffix(".fingerprint")
    fp_path.unlink(missing_ok=True)  # written last: a crash mid-save leaves no valid cache
    emb_path.with_suffix(".ids.json").unlink(missing_ok=True)  # pre-fingerprint format
    np.save(emb_path, emb)
    fp_path.write_text(fingerprint, encoding="utf-8")
    return ids, emb, seconds


class MemoryIndex:
    """Exact search over the vectors in memory. For the public demo, which then needs no Qdrant."""

    def __init__(self, ids: list[str], vectors: np.ndarray):
        # float16 on disk is fine, but numpy multiplies it about nine times slower
        self.ids, self.vectors = ids, np.array(vectors, dtype=np.float32)
        # Encoded in fp16, so the lengths are up to 0.0006 off; Qdrant corrects that as well.
        self.vectors /= np.linalg.norm(self.vectors, axis=1, keepdims=True)

    def search(
        self, vector: np.ndarray, k: int, mask: np.ndarray | None = None
    ) -> dict[str, float]:
        """`mask`: 1 for the papers that may be found, in the order of the ids."""
        scores = self.vectors @ vector
        n = len(self.ids)
        if mask is not None:
            scores[mask == 0] = -np.inf
            n = int(np.count_nonzero(mask))
        k = min(k, n)
        best = np.argpartition(-scores, k - 1)[:k]
        best = best[np.argsort(-scores[best], kind="stable")]
        return {self.ids[i]: float(scores[i]) for i in best}


class CollectionFailed(RuntimeError):
    """Qdrant reports the collection as red."""


class QdrantIndex:
    """One Qdrant collection per (dataset, embedding model). Cosine distance, default HNSW."""

    # How an unfiltered search reads the index, e.g. {"hnsw_ef": 256} or {"exact": True}.
    params: dict = {}

    def __init__(self, url: str, collection: str, timeout: int = 60):
        from qdrant_client import QdrantClient

        # Qdrant Cloud needs a key; the local container has none.
        self.client = QdrantClient(url=url, api_key=read_env_key("QDRANT_API_KEY"), timeout=timeout)
        self.collection = collection

    def matches(self, fingerprint: str, n_docs: int) -> bool:
        """True if the collection exists and was built from exactly this corpus."""
        if not self.client.collection_exists(self.collection):
            return False
        info = self.client.get_collection(self.collection)
        metadata = info.config.metadata or {}
        return info.points_count == n_docs and metadata.get("corpus") == fingerprint

    def ensure(
        self,
        ids: list[str],
        vectors: np.ndarray,
        fingerprint: str,
        payloads: list[dict] | None = None,
    ) -> float | None:
        """Create and fill the collection unless it was already built from this corpus.

        Each point's payload is {"doc_id": id} plus payloads[i] if given. The corpus
        fingerprint is stored as collection metadata. Returns the seconds until the collection
        is searchable at full speed (upload plus HNSW build), or None if it was reused.
        """
        from qdrant_client import models

        if payloads is not None and len(payloads) != len(ids):
            raise ValueError(f"{len(payloads)} payloads for {len(ids)} ids")
        if self.matches(fingerprint, len(ids)):
            self.wait_until_indexed(confirmations=1)
            return None
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)

        start = time.perf_counter()
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(
                size=vectors.shape[1], distance=models.Distance.COSINE
            ),
            metadata={"corpus": fingerprint},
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
        if payloads:
            self.index_payloads()
        self.wait_until_indexed()
        return time.perf_counter() - start

    def index_payloads(self) -> None:
        """For PaperFilter; Qdrant Cloud refuses filters on fields without an index. Asking again
        for an index that exists changes nothing."""
        from qdrant_client import models

        for field, schema in (
            ("categories", models.PayloadSchemaType.KEYWORD),
            ("date", models.PayloadSchemaType.DATETIME),
        ):
            self.client.create_payload_index(self.collection, field, field_schema=schema)

    def wait_until_indexed(
        self,
        confirmations: int = 3,
        timeout: float = 1800.0,
        poll: float = 1.0,
        read_only: bool = False,
    ) -> None:
        """Block until Qdrant has finished optimizing (HNSW built), so latency is never
        measured while searches still fall back to brute force.

        Done = status green on `confirmations` polls in a row. Right after an upload the
        optimizer may not have started yet, so one green is not enough there (default 3);
        for a collection that was built earlier one green is (`confirmations=1`).
        Grey (optimizations pending) needs a write to go on; with `read_only` it is accepted.
        """
        from qdrant_client import models

        deadline, greens = time.monotonic() + timeout, 0
        while greens < confirmations:
            status = self.client.get_collection(self.collection).status
            if status == models.CollectionStatus.RED:
                raise CollectionFailed(f"Qdrant collection {self.collection!r} is red (failed)")
            if status == models.CollectionStatus.GREY:  # optimizations pending, not started
                if read_only:
                    logger.warning(
                        "Qdrant collection %r is not optimised; searches may be slower",
                        self.collection,
                    )
                    return
                self.client.update_collection(
                    self.collection, optimizers_config=models.OptimizersConfigDiff()
                )
            greens = greens + 1 if status == models.CollectionStatus.GREEN else 0
            if greens < confirmations:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{self.collection!r} not indexed after {timeout:.0f} s")
                time.sleep(poll)

    def search(
        self, vector: np.ndarray, k: int, only: PaperFilter | None = None
    ) -> dict[str, float]:
        from qdrant_client import models

        # Only doc_id: metadata for display comes from memory, so it is not sent per query.
        points = self.client.query_points(
            self.collection,
            query=vector.tolist(),
            limit=k,
            with_payload=["doc_id"],
            query_filter=only.for_qdrant() if only else None,
            # HNSW misses papers under a filter: 25% of the true top 10 among 52K cs.CL papers.
            search_params=models.SearchParams(**({"exact": True} if only else self.params)),
        ).points
        return {p.payload["doc_id"]: float(p.score) for p in points}
