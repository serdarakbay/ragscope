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
