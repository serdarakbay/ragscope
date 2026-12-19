from ragscope.data.dataset import Doc
from ragscope.gate.signals import K_AGREE, SIGNALS, compute_signals
from ragscope.pipeline import SearchResult
from ragscope.rerank.cross_encoder import CrossEncoderReranker


def _res(ranking, bm25=(), dense=()):
    return SearchResult(
        ranking=ranking,
        timings={},
        stages={"bm25": [(d, 1.0) for d in bm25], "dense": [(d, 1.0) for d in dense]},
    )


def test_agreement_is_overlap_over_k():
    bm25 = [f"b{i}" for i in range(6)] + ["s0", "s1", "s2", "s3"]
    dense = ["s0", "s1", "s2", "s3"] + [f"d{i}" for i in range(6)]
    sig = compute_signals(_res({"a": 1.0}, bm25, dense), [0.0])
    assert sig["agreement"] == 0.4
    sig = compute_signals(_res({"a": 1.0}, ["x", "y", "z"], ["x", "y", "q"]), [0.0])
    assert sig["agreement"] == 0.2
    assert K_AGREE == 10


def test_margin_top1_minus_top2():
    assert compute_signals(_res({"a": 0.9, "b": 0.6}), [0.0])["margin"] == 0.9 - 0.6
    assert compute_signals(_res({"a": 0.7}), [0.0])["margin"] == 0.7


def test_rerank_top_is_max_context_score():
    assert compute_signals(_res({"a": 1.0}), [0.1, 2.3, -1.0])["rerank_top"] == 2.3
    assert SIGNALS == ("rerank_top", "margin", "agreement")


def test_no_context_scores_leaves_rerank_top_out():
    sig = compute_signals(_res({"a": 0.9, "b": 0.6}), None)
    assert set(sig) == {"margin", "agreement"}


def test_reranker_score_keeps_input_order():
    class Stub:
        def predict(self, pairs, batch_size, show_progress_bar):
            self.pairs = pairs
            return [0.5, -2.0]

    rr = CrossEncoderReranker.__new__(CrossEncoderReranker)
    rr.model, rr.batch_size = Stub(), 8
    docs = {"a": Doc(id="a", title="T", text="x"), "b": Doc(id="b", title="", text="y")}
    out = rr.score("q", ["b", "a"], docs)
    assert out == [0.5, -2.0]
    assert [p[1] for p in rr.model.pairs] == [docs["b"].full_text, docs["a"].full_text]
