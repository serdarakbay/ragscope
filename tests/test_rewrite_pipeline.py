"""Pipeline.run with a Rewrite: first stage per text, RRF across texts, rerank on the original."""

from pathlib import Path

import numpy as np
import pytest

from ragscope.config import PipelineConfig, RerankConfig, RetrievalConfig
from ragscope.data.dataset import load_beir_dir
from ragscope.pipeline import Pipeline
from ragscope.retrieve.hybrid import rrf
from ragscope.rewrite import Rewrite

FIXTURE = Path(__file__).parent / "fixtures" / "tiny"
BM25 = RetrievalConfig(method="bm25")
HYBRID = RetrievalConfig(method="hybrid", dense_model="stub", fusion="rrf")
NO_RERANK = RerankConfig()
QUERIES = [
    "reciprocal rank fusion",
    "retrieval",
    "fusion",
    "dense retrieval encoder",
    "the",
]


def make_rewrite(queries, mode="multi_query", as_passage=False):
    return Rewrite(mode, queries, as_passage, seconds=0.25, cached=False, fallback=False)


@pytest.fixture
def pipeline(tmp_path):
    cfg = PipelineConfig(name="rw", dataset=str(FIXTURE), cache_dir=tmp_path, k=10)
    return Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny"))


class SpyEncoder:
    def __init__(self):
        self.calls = []

    def encode_queries(self, texts):
        self.calls.append(("queries", texts))
        return np.zeros((len(texts), 2))

    def encode_passages(self, texts):
        self.calls.append(("passages", texts))
        return np.zeros((len(texts), 2))


class StubIndex:
    def search(self, vector, k):
        return {"d01": 1.0, "d02": 0.5}


class SpyReranker:
    def __init__(self):
        self.queries = []

    def rerank(self, query, ranking, docs, top_n):
        self.queries.append(query)
        return ranking


class StubBM25:  # fixed ranking per query text
    def __init__(self, rankings):
        self.rankings = rankings

    def search(self, text, k):
        return self.rankings[text]


@pytest.mark.parametrize("rewrite", [None, make_rewrite(["x"], mode="none")])
def test_rewrite_none_identical_to_m1(pipeline, rewrite):
    for query in QUERIES:
        base = pipeline.run(query, BM25, NO_RERANK, k=5, trace_depth=3)
        res = pipeline.run(query, BM25, NO_RERANK, k=5, trace_depth=3, rewrite=rewrite)
        assert list(res.ranking.items()) == list(base.ranking.items())
        assert list(res.timings) == list(base.timings) == ["bm25", "total"]
        assert res.stages == base.stages


def test_multi_query_fuses_variants_with_rrf(pipeline):
    rankings = {
        "orig": {"a": 3.0, "b": 2.0, "c": 1.0},
        "v1": {"c": 3.0, "a": 2.0},
        "v2": {"b": 3.0, "c": 2.0},
    }
    pipeline.bm25 = StubBM25(rankings)
    res = pipeline.run(
        "orig", BM25, NO_RERANK, k=5, trace_depth=5, rewrite=make_rewrite(list(rankings))
    )
    expected = rrf(list(rankings.values()), k=60)
    assert list(res.ranking) == list(expected) == ["c", "a", "b"]
    assert res.ranking == pytest.approx(expected)
    assert [d for d, _ in res.stages["rewrite_fused"]] == ["c", "a", "b"]
    assert "bm25" not in res.stages  # per-text first stages are not traced


def test_hyde_uses_passage_encoder(pipeline):
    spy = SpyEncoder()
    pipeline.encoders["stub"], pipeline.indexes["stub"] = spy, StubIndex()
    rewrite = make_rewrite(["a hypothetical passage"], mode="hyde", as_passage=True)
    res = pipeline.run("retrieval", HYBRID, NO_RERANK, k=5, rewrite=rewrite)
    assert spy.calls == [("passages", ["a hypothetical passage"])]
    assert "rewrite_fusion" not in res.timings  # one text: nothing to fuse
    assert res.queries == ["a hypothetical passage"]


def test_dense_uses_query_encoder_without_as_passage(pipeline):
    spy = SpyEncoder()
    pipeline.encoders["stub"], pipeline.indexes["stub"] = spy, StubIndex()
    pipeline.run("retrieval", HYBRID, NO_RERANK, k=5, rewrite=make_rewrite(["q1", "q2"]))
    assert [kind for kind, _ in spy.calls] == ["queries", "queries"]


def test_rerank_uses_original_query(pipeline):
    spy = SpyReranker()
    pipeline.rerankers["spy"] = spy
    rewrite = make_rewrite(["retrieval", "fusion"])
    pipeline.run("original text", BM25, RerankConfig(model="spy", top_n=3), k=3, rewrite=rewrite)
    assert spy.queries == ["original text"]


def test_rewrite_timings_and_queries_recorded(pipeline):
    rewrite = make_rewrite(["retrieval", "fusion", "rank"])
    res = pipeline.run("retrieval", BM25, NO_RERANK, k=5, rewrite=rewrite)
    assert list(res.timings) == ["rewrite", "bm25", "rewrite_fusion", "total"]
    assert res.timings["rewrite"] == 0.25
    assert res.timings["total"] == pytest.approx(
        sum(v for k, v in res.timings.items() if k != "total")
    )
    assert res.queries == ["retrieval", "fusion", "rank"]


def test_stage_seconds_summed_over_texts(pipeline):
    res = pipeline.run("a", BM25, NO_RERANK, k=5, rewrite=make_rewrite(["retrieval", "fusion"]))
    assert res.timings["bm25"] > 0 and len(res.queries) == 2


def test_as_passage_without_dense_leg_has_no_effect(pipeline):
    rewrite = make_rewrite(["retrieval"], mode="hyde", as_passage=True)
    res = pipeline.run("x", BM25, NO_RERANK, k=5, rewrite=rewrite)
    assert list(res.ranking) == list(pipeline.run("retrieval", BM25, NO_RERANK, k=5).ranking)
