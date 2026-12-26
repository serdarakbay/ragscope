"""The demo's search over vectors in memory: exact, with the same filters, and without Qdrant."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ragscope.api.app import create_app
from ragscope.config import PipelineConfig
from ragscope.data.dataset import Dataset, Doc
from ragscope.pipeline import Pipeline
from ragscope.retrieve.dense import MemoryIndex

rng = np.random.default_rng(0)
VECTORS = rng.normal(size=(300, 16)).astype(np.float32)
VECTORS /= np.linalg.norm(VECTORS, axis=1, keepdims=True)
IDS = [f"d{n}" for n in range(300)]


def brute(query, k, allowed):
    order = sorted(allowed, key=lambda n: -float(VECTORS[n] @ query))
    return [IDS[n] for n in order[:k]]


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_same_as_a_full_sort(dtype):
    index = MemoryIndex(IDS, VECTORS.astype(dtype))
    found = index.search(VECTORS[7], 10)
    assert list(found) == brute(VECTORS[7], 10, range(300)) and next(iter(found)) == "d7"
    assert list(found.values()) == sorted(found.values(), reverse=True)


def test_vectors_that_are_not_quite_normalized():
    lengths = np.linspace(0.9, 1.1, 300, dtype=np.float32)[:, None]
    index = MemoryIndex(IDS, VECTORS * lengths)
    assert list(index.search(VECTORS[7], 10)) == brute(VECTORS[7], 10, range(300))


def test_mask_and_more_results_than_papers():
    index, allowed = MemoryIndex(IDS, VECTORS), [3, 50, 51, 299]
    mask = np.isin(np.arange(300), allowed).astype(np.float32)
    assert list(index.search(VECTORS[7], 10, mask=mask)) == brute(VECTORS[7], 10, allowed)
    assert list(index.search(VECTORS[7], 2, mask=mask)) == brute(VECTORS[7], 2, allowed)
    assert len(index.search(VECTORS[7], 1000)) == 300


class Letters:
    name = "BAAI/bge-base-en-v1.5"

    def __init__(self, name):
        pass

    def encode_passages(self, texts):
        rows = np.array([[t.lower().count(chr(c)) for c in range(97, 123)] for t in texts], float)
        return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)

    encode_queries = encode_passages


def test_a_server_without_qdrant(tmp_path, monkeypatch):
    monkeypatch.setattr("ragscope.pipeline.DenseEncoder", Letters)
    monkeypatch.setattr("ragscope.pipeline.QdrantIndex", None)  # any use of it would fail
    docs = {
        i: Doc(i, t, f"About {t}.") for i, t in (("a", "graphs"), ("b", "speech"), ("c", "maps"))
    }
    meta = {
        i: {"categories": ["cs.AI" if i == "c" else "cs.CL"], "date": f"2026-0{n}-01"}
        for n, i in enumerate(docs, 1)
    }
    data = Dataset(name="tiny", docs=docs, queries={}, qrels={}, meta=meta)
    cfg = PipelineConfig(
        name="demo",
        dataset="tiny",
        cache_dir=tmp_path,
        vector_store="memory",
        retrieval={"method": "hybrid", "dense_model": Letters.name, "fusion": "weighted"},
    )
    with pytest.raises(ValueError, match="run `ragscope index` first"):
        Pipeline(cfg, data, read_only=True)
    Pipeline(cfg, data)  # what `ragscope index` does
    client = TestClient(create_app(Pipeline(cfg, data, read_only=True), cfg))
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["qdrant"] is None
    every = client.post("/search", json={"query": "graphs"}).json()["results"]
    assert every[0]["doc_id"] == "a"
    only = client.post("/search", json={"query": "graphs", "categories": ["cs.AI"]}).json()
    assert [r["doc_id"] for r in only["results"]] == ["c"]
