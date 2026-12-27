"""Pipeline.run on the fixture with BM25 only (CPU, no downloads): per-call settings and trace."""

from pathlib import Path

import numpy as np
import pytest

from ragscope.config import PipelineConfig, RerankConfig, RetrievalConfig
from ragscope.data.dataset import load_beir_dir
from ragscope.pipeline import Pipeline
from ragscope.rerank.cross_encoder import merge_reranked

FIXTURE = Path(__file__).parent / "fixtures" / "tiny"
BM25 = RetrievalConfig(method="bm25")
NO_RERANK = RerankConfig()


@pytest.fixture
def pipeline(tmp_path):
    cfg = PipelineConfig(name="trace", dataset=str(FIXTURE), cache_dir=tmp_path, k=10)
    return Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny"))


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


def test_trace_stages_bm25(pipeline):
    res = pipeline.run("reciprocal rank fusion", BM25, NO_RERANK, k=5, trace_depth=3)
    assert set(res.stages) == {"bm25"} and len(res.stages["bm25"]) == 3
    assert res.stages["bm25"][0][0] == "d07" and list(res.ranking)[0] == "d07"
    assert res.rerank_moves == []


def test_trace_depth_zero_has_no_stages(pipeline):
    res = pipeline.run("reciprocal rank fusion", BM25, NO_RERANK, k=5)
    assert res.stages == {}
    assert list(res.ranking)[0] == "d07" and len(res.ranking) <= 5


def test_rerank_moves(pipeline):
    pipeline.rerankers["stub"] = StubReranker()
    query = "retrieval"  # 7 BM25 hits on the fixture ("fusion" has only 2)
    res = pipeline.run(query, BM25, RerankConfig(model="stub", top_n=4), k=4, trace_depth=4)
    before = [d for d, _ in res.stages["bm25"]]
    assert [d for d, _ in res.stages["reranked"]] == before[::-1]
    assert res.rerank_moves[0] == {"doc_id": before[3], "before": 4, "after": 1}
    assert [m["after"] for m in res.rerank_moves] == [1, 2, 3, 4]


def test_missing_component_raises(pipeline):
    dense = RetrievalConfig(method="dense", dense_model="BAAI/bge-base-en-v1.5")
    with pytest.raises(ValueError, match="bge-base"):
        pipeline.run("x", dense, NO_RERANK, k=5)
    with pytest.raises(ValueError, match="no-such-reranker"):
        pipeline.run("x", BM25, RerankConfig(model="no-such-reranker"), k=5)


def test_missing_bm25_raises(pipeline):
    pipeline.bm25 = None
    with pytest.raises(ValueError, match="BM25"):
        pipeline.run("x", BM25, NO_RERANK, k=5)


def test_search_matches_run(pipeline):
    ranking, timings = pipeline.search("fusion")
    res = pipeline.run("fusion", pipeline.cfg.retrieval, pipeline.cfg.rerank, pipeline.cfg.k)
    assert ranking == res.ranking
    assert list(timings) == list(res.timings) == ["bm25", "total"]


def test_stopword_query_hybrid_ok(pipeline):
    pipeline.encoders["stub"] = StubEncoder()
    pipeline.indexes["stub"] = StubIndex()
    for fusion in ("weighted", "rrf"):
        hybrid = RetrievalConfig(method="hybrid", dense_model="stub", fusion=fusion)
        res = pipeline.run("the", hybrid, NO_RERANK, k=5, trace_depth=5)
        assert res.stages["bm25"] == [] and res.stages["dense"] == []
        assert res.stages["fused"] == [] and res.ranking == {}


def test_reranked_trace_stops_at_top_n(pipeline):
    """Docs below top_n carry placeholder scores, not cross-encoder scores: keep them out."""
    pipeline.rerankers["stub"] = StubReranker()
    res = pipeline.run("retrieval", BM25, RerankConfig(model="stub", top_n=3), k=6, trace_depth=6)
    assert len(res.stages["bm25"]) == 6 and len(res.stages["reranked"]) == 3


# --- Loading (preload_all, cache dirs, payloads) with every heavy component stubbed out. ---


class _LoadStubs:
    def __init__(self, monkeypatch, collection_ready=False):
        import ragscope.pipeline as pl

        self.encoded, self.ensured, self.rerankers = [], [], []
        stubs = self

        class Encoder:
            def __init__(self, name):
                self.name = name

        class Index:
            def __init__(self, url, collection, timeout=60):
                self.collection = collection

            def matches(self, fingerprint, n_docs):
                return collection_ready

            def wait_until_indexed(self, confirmations=3, read_only=False):
                pass

            def ensure(self, ids, emb, fingerprint, payloads=None):
                stubs.ensured.append((self.collection, fingerprint, payloads))
                return 1.5

        def encode(encoder, docs, cache_dir, fingerprint=None):
            stubs.encoded.append((encoder.name, cache_dir))
            return list(docs), np.zeros((len(docs), 2)), 2.5

        class Reranker:
            def __init__(self, name):
                stubs.rerankers.append(name)

        monkeypatch.setattr(pl, "DenseEncoder", Encoder)
        monkeypatch.setattr(pl, "QdrantIndex", Index)
        monkeypatch.setattr(pl, "encode_corpus_cached", encode)
        monkeypatch.setattr(pl, "CrossEncoderReranker", Reranker)


def _fixture_with_meta():
    ds = load_beir_dir(FIXTURE, name="tiny")
    ds.meta = {i: {"url": f"u/{i}"} for i in ds.docs}
    return ds


def test_preload_all_loads_every_model(tmp_path, monkeypatch):
    from ragscope.rerank.cross_encoder import RERANK_MODELS
    from ragscope.retrieve.dense import DENSE_MODELS, model_slug

    stubs = _LoadStubs(monkeypatch)
    cfg = PipelineConfig(name="p", dataset=str(FIXTURE), cache_dir=tmp_path)
    ds = _fixture_with_meta()
    p = Pipeline(cfg, ds, preload_all=True)

    assert p.bm25 is not None and list(p.encoders) == DENSE_MODELS
    assert stubs.rerankers == RERANK_MODELS
    for model in DENSE_MODELS:  # several models: one key per model
        assert p.index_seconds[f"corpus_encode[{model_slug(model)}]"] == 2.5
        assert p.index_seconds[f"qdrant_upload[{model_slug(model)}]"] == 1.5
    collection, fingerprint, payloads = stubs.ensured[0]
    assert collection == f"tiny__{model_slug(DENSE_MODELS[0])}"
    assert fingerprint == p.fingerprint
    assert payloads[0] == ds.meta[next(iter(ds.docs))]  # metadata payloads, in corpus order
    assert stubs.encoded[0][1] == tmp_path / "embeddings" / "tiny"


def test_an_optional_model_is_loaded_only_by_name(tmp_path, monkeypatch):
    from ragscope.retrieve.dense import DENSE_MODELS, SPECTER3

    _LoadStubs(monkeypatch, collection_ready=True)
    retrieval = {"method": "hybrid", "dense_model": DENSE_MODELS[1]}
    cfg = PipelineConfig(name="p", dataset=str(FIXTURE), cache_dir=tmp_path, retrieval=retrieval)
    ds = load_beir_dir(FIXTURE, name="tiny")
    assert SPECTER3 not in Pipeline(cfg, ds, preload_all=True, read_only=True).encoders
    p = Pipeline(cfg, ds, read_only=True, also=[SPECTER3])
    assert list(p.encoders) == [DENSE_MODELS[1], SPECTER3]


def test_preload_all_keeps_config_models(tmp_path, monkeypatch):
    stubs = _LoadStubs(monkeypatch)
    cfg = PipelineConfig(
        name="p", dataset=str(FIXTURE), cache_dir=tmp_path, rerank={"model": "my/reranker"}
    )
    Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny"), preload_all=True)
    assert stubs.rerankers[-1] == "my/reranker"


def test_ready_collection_skips_embeddings(tmp_path, monkeypatch):
    stubs = _LoadStubs(monkeypatch, collection_ready=True)
    cfg = PipelineConfig(
        name="p",
        dataset=str(FIXTURE),
        cache_dir=tmp_path,
        retrieval={"method": "dense", "dense_model": "BAAI/bge-small-en-v1.5"},
    )
    p = Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny"))
    assert stubs.encoded == [] and stubs.ensured == []  # cached embeddings never read
    assert p.index_seconds == {"corpus_encode": None, "qdrant_upload": None}  # M1 key names


def test_bm25_cache_dir_used_when_enabled(tmp_path):
    cfg = PipelineConfig(
        name="p", dataset=str(FIXTURE), cache_dir=tmp_path, retrieval={"bm25_cache": True}
    )
    first = Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny"))
    second = Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny"))
    assert (tmp_path / "bm25" / "tiny" / "fingerprint").exists()
    assert first.index_seconds["bm25_index"] is not None
    assert second.index_seconds["bm25_index"] is None


def test_warm_up_calls_every_encoder_and_reranker_once(pipeline):
    calls = []

    class CountingEncoder(StubEncoder):
        def encode_queries(self, texts):
            calls.append("encoder")
            return super().encode_queries(texts)

    class CountingReranker(StubReranker):
        def rerank(self, query, ranking, docs, top_n):
            calls.append("reranker")
            return super().rerank(query, ranking, docs, top_n)

    pipeline.encoders = {"a": CountingEncoder(), "b": CountingEncoder()}
    pipeline.rerankers = {"r": CountingReranker()}
    pipeline.warm_up()
    assert sorted(calls) == ["encoder", "encoder", "reranker"]


def test_the_time_of_a_filter_is_reported(tmp_path):
    from ragscope.retrieve.filters import PaperFilter

    ds = load_beir_dir(FIXTURE, name="tiny")
    ds.meta = {i: {"categories": ["cs.CL"], "date": "2026-01-01"} for i in ds.docs}
    cfg = PipelineConfig(name="p", dataset=str(FIXTURE), cache_dir=tmp_path)
    p = Pipeline(cfg, ds)
    plain = p.run("fusion", cfg.retrieval, cfg.rerank, 5).timings
    only = PaperFilter(categories=("cs.CL",))
    timed = p.run("fusion", cfg.retrieval, cfg.rerank, 5, only=only).timings
    assert set(timed) - set(plain) == {"filter"} and "filter" not in plain
    assert timed["total"] == pytest.approx(timed["filter"] + timed["bm25"])
