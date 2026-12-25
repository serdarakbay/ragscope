"""Unit tests for cited answer generation: prompt, citation parsing, abstention."""

from ragscope.generate.answer import (
    ABSTAIN_PHRASE,
    PROMPT_VERSION,
    Answer,
    answer_question,
    build_prompt,
    is_abstention,
    parse_citations,
)
from ragscope.llm.base import LLMBadResponse
from ragscope.llm.fake import FakeLLM

SOURCES = [
    {"doc_id": f"d{i}", "title": f"Title {i}", "text": f"Body text {i}."} for i in range(1, 6)
]


def test_prompt_numbers_sources():
    system, prompt = build_prompt("What is BM25?", SOURCES)
    assert PROMPT_VERSION == "m3-v1"
    assert "[1] Title 1" in prompt and "Body text 1." in prompt
    assert "[5] Title 5" in prompt and "Body text 5." in prompt
    assert "What is BM25?" in prompt
    assert ABSTAIN_PHRASE in system
    assert "[n]" in system


def test_parse_single_multi_and_adjacent_citations():
    assert parse_citations("A [2].", 5) == ([2], [])
    assert parse_citations("A [1, 3].", 5) == ([1, 3], [])
    assert parse_citations("A [1][2] and [2].", 5) == ([1, 2], [])
    assert parse_citations("No citation here.", 5) == ([], [])


def test_out_of_range_citation_is_invalid():
    valid, invalid = parse_citations("Claim [7], also [0] and [2] and [7].", 5)
    assert valid == [2]
    assert invalid == [7, 0]


def test_abstention_detected_with_case_and_punctuation_changes():
    assert is_abstention(ABSTAIN_PHRASE)
    assert is_abstention("not enough evidence in the corpus")
    assert is_abstention("  NOT ENOUGH   EVIDENCE in the corpus!! ")
    assert is_abstention("Sorry. Not enough evidence in the corpus.")
    assert not is_abstention("BM25 is a ranking function [1].")


def test_uncited_answer_flagged():
    llm = FakeLLM(lambda p, s: "BM25 is a ranking function.")
    ans = answer_question(llm, "What is BM25?", SOURCES)
    assert isinstance(ans, Answer)
    assert ans.uncited is True and ans.abstained is False
    assert ans.cited_doc_ids == [] and ans.invalid_citations == []
    assert ans.backend == "fake" and ans.model == "fake" and ans.cached is False

    abstain = answer_question(FakeLLM(lambda p, s: ABSTAIN_PHRASE), "q", SOURCES)
    assert abstain.abstained is True and abstain.uncited is False

    only_invalid = answer_question(FakeLLM(lambda p, s: "Claim [7]."), "q", SOURCES)
    assert only_invalid.uncited is True and only_invalid.invalid_citations == [7]


def test_cited_doc_ids_follow_first_appearance():
    llm = FakeLLM(lambda p, s: "First [3]. Second [1, 3]. Bad [9]. Third [2].")
    ans = answer_question(llm, "q", SOURCES)
    assert ans.cited_doc_ids == ["d3", "d1", "d2"]
    assert ans.invalid_citations == [9]
    assert ans.uncited is False


def test_bad_llm_response_is_a_non_answer():
    def blocked(prompt, system):
        raise LLMBadResponse("safety block")

    ans = answer_question(FakeLLM(blocked), "q", SOURCES)
    assert ans.text == "" and ans.cited_doc_ids == [] and ans.invalid_citations == []
    assert ans.abstained is False and ans.uncited is True
    assert ans.cached is False and ans.backend == "fake" and ans.seconds >= 0.0


def test_answer_that_used_every_token_is_marked_as_cut():
    def reply(prompt, system):
        return "It merges two rankings [1]."  # FakeLLM counts five words as five tokens

    assert answer_question(FakeLLM(reply, max_tokens=5), "q", SOURCES).truncated is True
    assert answer_question(FakeLLM(reply, max_tokens=6), "q", SOURCES).truncated is False
