"""The sentence behind a citation: which claim a bracket belongs to, and which sentence is shown."""

from ragscope.generate.evidence import claims, closest_sentences, shared, spans

ABSTRACT = "Search is hard. We merge two rankings by rank. It helps, e.g. on small sets."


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


def test_a_bracket_in_front_of_its_sentence_on_a_line_that_starts_with_one():
    assert [c[1:] for c in claims("One thing.\n[1] It is fast. [2] It is small.", 2)] == [
        (1, "It is fast"),
        (2, "It is small"),
    ]
    assert [c[1:] for c in claims("[1] It is fast. [1] It is small. [2]", 2)] == [
        (1, "It is fast"),
        (1, "It is fast"),
        (2, "It is small"),
    ]


def test_brackets_without_a_source_or_a_sentence_are_left_out():
    assert claims("It merges rankings [4].", 3) == []
    assert claims("[1]", 1) == [] and claims("", 1) == []


def test_the_sentence_with_the_most_shared_words_and_its_position():
    answer = "They merge the rankings by rank [1]."
    [found] = closest_sentences(answer, [ABSTRACT])
    assert ABSTRACT[found["start"] : found["end"]] == "We merge two rankings by rank."
    assert found["at"] == answer.index("[1]") and found["n"] == 1
    assert found["score"] == 0.75  # merge, rankings and rank, not they


def test_the_first_of_equally_good_sentences():
    [found] = closest_sentences("Rankings help [1].", ["Rankings are lists. Rankings are old."])
    assert found["start"] == 0 and found["score"] == 0.5


def test_no_sentence_below_the_minimum_and_none_in_an_empty_abstract():
    one_of_four = "Rankings make sleepy cats [1]."
    assert closest_sentences(one_of_four, [ABSTRACT]) == []
    assert closest_sentences("Cats sleep [1].", [ABSTRACT, ""]) == []
    assert closest_sentences("Cats sleep [1].", [""]) == []


def test_shared_words_skip_short_words_but_keep_numbers():
    assert shared("graph neural networks", "Neural networks on graphs") == 2 / 3
    assert shared("a gain of 12", "It gains 12 points") == 0.5
    assert shared("so be it", "so be it") == 0
