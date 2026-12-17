"""The FastAPI app on the fixture with a BM25-only pipeline (CPU, no Qdrant, no downloads)."""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ragscope.api.app import create_app, cut_authors
from ragscope.config import PipelineConfig, RerankConfig, RetrievalConfig
from ragscope.data.dataset import load_beir_dir
from ragscope.pipeline import Pipeline
from ragscope.rerank.cross_encoder import merge_reranked

FIXTURE = Path(__file__).parent / "fixtures" / "tiny"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    cfg = PipelineConfig(
        name="api", dataset=str(FIXTURE), cache_dir=tmp_path_factory.mktemp("cache"), k=10
    )
    return TestClient(create_app(Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny")), cfg))


def test_search_default(client):
    r = client.post("/search", json={"query": "reciprocal rank fusion"})
    assert r.status_code == 200
    body = r.json()
    assert body["results"][0]["doc_id"] == "d07" and body["results"][0]["rank"] == 1
    assert len(body["results"]) <= 10 and "bm25" in body["trace"]["stages"]
    assert body["settings"]["retriever"] == "bm25" and "total" in body["timings_ms"]


def test_search_result_fields(client):
    body = client.post("/search", json={"query": "reciprocal rank fusion", "k": 2}).json()
    first = body["results"][0]
    assert len(body["results"]) == 2 and isinstance(first["score"], float)
    assert first["title"] and first["abstract"]
    # The BEIR fixture has no metadata: those fields are null.
    assert [first[f] for f in ("authors", "date", "categories", "url")] == [None] * 4
    assert body["trace"]["stages"]["bm25"][0] == {
        "rank": 1,
        "doc_id": "d07",
        "score": first["score"],
    }
    assert body["trace"]["rerank_moves"] == [] and body["settings"]["k"] == 2


def test_metadata_from_pipeline_meta(tmp_path):
    cfg = PipelineConfig(name="api", dataset=str(FIXTURE), cache_dir=tmp_path, k=10)
    ds = load_beir_dir(FIXTURE, name="tiny")
    ds.meta = {
        i: {"authors": "A. B", "date": "2026-01-02", "categories": ["cs.IR"], "url": f"u/{i}"}
        for i in ds.docs
    }
    client = TestClient(create_app(Pipeline(cfg, ds), cfg))
    first = client.post("/search", json={"query": "reciprocal rank fusion"}).json()["results"][0]
    assert first["authors"] == "A. B" and first["date"] == "2026-01-02"
    assert first["categories"] == ["cs.IR"] and first["url"] == "u/d07"


def test_k_limit(client):
    assert client.post("/search", json={"query": "x", "k": 101}).status_code == 422


def test_blank_query(client):
    assert client.post("/search", json={"query": "   "}).status_code == 422


def test_query_too_long(client):
    assert client.post("/search", json={"query": "a" * 1001}).status_code == 422


def test_unknown_field(client):
    assert client.post("/search", json={"query": "x", "top_k": 5}).status_code == 422


def test_rewrite_not_yet(client):
    r = client.post("/search", json={"query": "fusion", "rewrite": "hyde"})
    assert r.status_code == 422 and "M3" in r.text


def test_unloaded_dense_model(client):
    r = client.post(
        "/search",
        json={"query": "fusion", "retriever": "dense", "dense_model": "BAAI/bge-base-en-v1.5"},
    )
    assert r.status_code == 422
    assert r.json()["detail"]["options"]["dense_model"] == []


def test_dense_without_model_rejected(client):
    r = client.post("/search", json={"query": "fusion", "retriever": "dense"})
    assert r.status_code == 422 and "needs dense_model" in r.json()["detail"]["message"]


def test_unloaded_dense_model_rejected_for_bm25(client):
    r = client.post("/search", json={"query": "fusion", "retriever": "bm25", "dense_model": "junk"})
    assert r.status_code == 422 and "junk" in r.json()["detail"]["message"]


def test_unloaded_reranker(client):
    r = client.post("/search", json={"query": "fusion", "rerank_model": "no/such-reranker"})
    assert r.status_code == 422 and "no/such-reranker" in r.json()["detail"]["message"]
    assert r.json()["detail"]["options"]["rerank_model"] == [None]


def test_stopword_query_empty_results(client):
    r = client.post("/search", json={"query": "the"})
    assert r.status_code == 200 and r.json()["results"] == []


def test_trace_depth_zero(client):
    r = client.post("/search", json={"query": "reciprocal rank fusion", "trace_depth": 0})
    assert r.status_code == 200
    assert r.json()["trace"]["stages"] == {} and r.json()["results"][0]["doc_id"] == "d07"


def test_health_and_config(client):
    health = client.get("/health").json()
    assert health == {
        "status": "ok",
        "n_docs": 30,
        "bm25": True,
        "dense_models": [],
        "rerank_models": [],
        "qdrant": None,
    }
    config = client.get("/config").json()
    assert config["options"]["rewrite"] == ["none"] and config["options"]["k_max"] == 100
    assert config["options"]["retriever"] == ["bm25"]
    assert config["options"]["rerank_model"] == [None]
    assert config["defaults"]["retriever"] == "bm25" and config["defaults"]["k"] == 10


def test_cut_authors():
    assert cut_authors(None) is None
    assert cut_authors("A. One, B. Two") == "A. One, B. Two"
    long = ", ".join(f"Author{i:05d}" for i in range(5000))  # 64,998 characters
    cut = cut_authors(long)
    assert cut.endswith(" et al.") and len(cut) <= 300 + len(" et al.")
    assert cut.removesuffix(" et al.") == long[: long.rfind(", ", 0, 300)]
    assert not cut.removesuffix(" et al.").endswith(",")
    assert cut_authors("x" * 400) == "x" * 300 + " et al."  # no ", " before 300


# --- Settings that need a reranker or a dense model: stubs injected into a fresh pipeline. ---


class StubReranker:  # reverses the top_n
    def rerank(self, query, ranking, docs, top_n):
        top = list(ranking)[:top_n]
        return merge_reranked(ranking, top, [float(i) for i in range(len(top))])


class StubEncoder:
    def encode_queries(self, texts):
        return np.zeros((len(texts), 2))


class StubIndex:
    def search(self, vector, k):
        return {}


def _stub_client(tmp_path, **defaults) -> TestClient:
    cfg = PipelineConfig(name="api", dataset=str(FIXTURE), cache_dir=tmp_path, k=10)
    pipeline = Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny"))
    pipeline.rerankers["stub"] = StubReranker()
    pipeline.encoders["stub"] = StubEncoder()
    pipeline.indexes["stub"] = StubIndex()
    return TestClient(create_app(pipeline, cfg.model_copy(update=defaults)))


def test_explicit_null_reranker_turns_reranking_off(tmp_path):
    client = _stub_client(tmp_path, rerank=RerankConfig(model="stub", top_n=3))
    query = {"query": "retrieval"}

    default = client.post("/search", json=query).json()  # omitted: the default reranker runs
    assert default["settings"]["rerank_model"] == "stub"
    assert "reranked" in default["trace"]["stages"] and default["trace"]["rerank_moves"]

    off = client.post("/search", json=query | {"rerank_model": None}).json()
    assert off["settings"]["rerank_model"] is None
    assert "reranked" not in off["trace"]["stages"] and off["trace"]["rerank_moves"] == []


def test_settings_dense_model_null_for_bm25(tmp_path):
    hybrid = RetrievalConfig(method="hybrid", dense_model="stub")
    client = _stub_client(tmp_path, retrieval=hybrid)
    assert client.post("/search", json={"query": "fusion"}).json()["settings"]["dense_model"] == (
        "stub"
    )
    for body in ({"retriever": "bm25"}, {"retriever": "bm25", "dense_model": "stub"}):
        r = client.post("/search", json={"query": "fusion"} | body)
        assert r.status_code == 200 and r.json()["settings"]["dense_model"] is None
