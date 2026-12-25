"""The sentence behind a citation: which claim a bracket belongs to, and the nearest sentence."""

import numpy as np

from ragscope.generate.evidence import claims, closest_sentences, spans

ABSTRACT = "Search is hard. We merge two rankings by rank. It helps, e.g. on small sets."


def words(texts: list[str]) -> np.ndarray:
    """Normalized bags of words: a stand-in for the dense model."""
    vocabulary = sorted({w for t in texts for w in t.lower().replace(".", "").split()})
    rows = np.array([[w in t.lower().replace(".", "").split() for w in vocabulary] for t in texts])
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def test_spans_point_into_the_text():
    assert [ABSTRACT[s:e] for s, e in spans(ABSTRACT)] == [
        "Search is hard.",
        "We merge two rankings by rank.",
        "It helps, e.g. on small sets.",
    ]
    assert [" \n One two.\n\nThree. "[s:e] for s, e in spans(" \n One two.\n\nThree. ")] == [
        "One two.",
        "Three.",
    ]


def test_a_bracket_belongs_to_its_own_sentence():
    answer = "It merges rankings [1]. It helps [2, 3]."
    assert claims(answer, 3) == [
        (19, 1, "It merges rankings"),
        (33, 2, "It helps"),
        (33, 3, "It helps"),
    ]


def test_a_bracket_after_the_full_stop_belongs_to_the_sentence_before():
    assert [c[2] for c in claims("It merges rankings. [1] It helps. [2]", 2)] == [
        "It merges rankings",
        "It helps",
    ]
    assert [c[2] for c in claims("It merges rankings.\n\n[1]", 1)] == ["It merges rankings"]


def test_brackets_without_a_source_or_a_sentence_are_left_out():
    assert claims("It merges rankings [4].", 3) == []
    assert claims("[1]", 1) == [] and claims("", 1) == []


def test_nearest_sentence_with_its_position():
    answer = "They merge two rankings by rank [1]."
    [found] = closest_sentences(answer, [ABSTRACT], words, min_score=0.3)
    assert ABSTRACT[found["start"] : found["end"]] == "We merge two rankings by rank."
    assert found["at"] == answer.index("[1]") and found["n"] == 1
    assert 0.3 <= found["score"] <= 1


def test_no_sentence_below_the_minimum_and_none_in_an_empty_abstract():
    assert closest_sentences("Cats sleep [1].", [ABSTRACT], words, min_score=0.3) == []
    assert closest_sentences("Cats sleep [1].", [""], words, min_score=0.0) == []
