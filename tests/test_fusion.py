import pytest

from ragscope.retrieve.hybrid import rrf, weighted


def test_rrf_hand_computed():
    a = {"a": 3.0, "b": 2.0, "c": 1.0}
    b = {"b": 10.0, "d": 5.0}
    fused = rrf([a, b], k=60)
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 63)
    assert fused["d"] == pytest.approx(1 / 62)
    assert list(fused) == ["b", "a", "d", "c"]  # returned sorted, best first


def test_rrf_ignores_score_scale():
    # Only ranks matter: multiplying one retriever's scores by 1000 changes nothing.
    a = {"a": 3.0, "b": 2.0}
    b = {"b": 0.9, "a": 0.1}
    assert rrf([a, b]) == rrf([{d: s * 1000 for d, s in a.items()}, b])


def test_weighted_hand_computed():
    a = {"a": 10.0, "b": 5.0, "c": 0.0}  # min-max -> a 1.0, b 0.5, c 0.0
    b = {"b": 3.0, "c": 1.0}  # min-max -> b 1.0, c 0.0
    fused = weighted([a, b], weights=[0.6, 0.4])
    assert fused["a"] == pytest.approx(0.6)  # missing from b counts as 0
    assert fused["b"] == pytest.approx(0.6 * 0.5 + 0.4 * 1.0)
    assert fused["c"] == pytest.approx(0.0)
    assert list(fused) == ["b", "a", "c"]


def test_weighted_single_doc_list_normalizes_to_one():
    fused = weighted([{"a": 7.0}, {"b": 1.0, "c": 0.0}], weights=[0.5, 0.5])
    assert fused["a"] == pytest.approx(0.5)


def test_weighted_rejects_wrong_weight_count():
    with pytest.raises(ValueError):
        weighted([{"a": 1.0}, {"b": 1.0}], weights=[1.0])


def test_weighted_skips_zero_weight_ranking():
    fused = weighted([{"hi": 10.0, "lo": 1.0}, {"a_zero": 0.9, "b_zero": 0.5}], weights=[1.0, 0.0])
    assert list(fused) == ["hi", "lo"]


def test_ties_broken_by_doc_id():
    fused = rrf([{"z": 1.0}, {"a": 1.0}])  # both rank 1 in one list
    assert list(fused) == ["a", "z"]
