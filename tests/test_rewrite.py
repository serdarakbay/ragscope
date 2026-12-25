"""Unit tests for query rewriting modes and parse fallbacks."""

import pytest

from ragscope.llm.base import LLMBadResponse
from ragscope.llm.fake import FakeLLM
from ragscope.rewrite import PROMPT_VERSION, REWRITE_MODES, Rewrite, rewrite_query


def test_none_makes_no_llm_call():
    llm = FakeLLM(lambda p, s: "should not be called")
    res = rewrite_query(llm, "bm25 vs dense", "none")
    assert isinstance(res, Rewrite)
    assert res.mode == "none"
    assert res.queries == ["bm25 vs dense"]
    assert res.as_passage is False
    assert res.seconds == 0.0 and res.cached is False and res.fallback is False
    assert llm.calls == 0
    assert "none" in REWRITE_MODES and PROMPT_VERSION


def test_none_allows_missing_llm():
    res = rewrite_query(None, "bm25 vs dense", "none")
    assert res.queries == ["bm25 vs dense"] and res.fallback is False


def test_rewrite_strips_labels_and_quotes():
    llm = FakeLLM(lambda p, s: 'Rewritten query: "BM25 lexical matching versus dense retrieval"\n')
    res = rewrite_query(llm, "bm25 vs dense", "rewrite")
    assert res.queries == ["BM25 lexical matching versus dense retrieval"]
    assert res.as_passage is False and res.fallback is False
    assert llm.calls == 1


def test_multi_query_parses_numbered_and_bulleted_lines():
    llm = FakeLLM(lambda p, s: "1. a\n2) b\n- c\n- a")
    res = rewrite_query(llm, "orig", "multi_query", n_variants=5)
    assert res.queries == ["orig", "a", "b", "c"]
    assert res.as_passage is False and res.fallback is False


def test_multi_query_caps_at_n_variants():
    llm = FakeLLM(lambda p, s: "1. v1\n2. v2\n3. v3\n4. v4\n5. v5")
    res = rewrite_query(llm, "orig", "multi_query", n_variants=3)
    assert res.queries == ["orig", "v1", "v2", "v3"]


def test_hyde_marks_passage():
    llm = FakeLLM(lambda p, s: "A hypothetical abstract explaining retrieval augmented generation.")
    res = rewrite_query(llm, "rag eval", "hyde")
    assert res.queries == ["A hypothetical abstract explaining retrieval augmented generation."]
    assert res.as_passage is True and res.fallback is False


@pytest.mark.parametrize("mode", ["rewrite", "multi_query", "hyde"])
def test_empty_output_falls_back(mode):
    llm = FakeLLM(lambda p, s: "   \n  ")
    res = rewrite_query(llm, "original query", mode)
    assert res.queries == ["original query"]
    assert res.as_passage is False
    assert res.fallback is True


def test_multi_query_unparseable_non_empty_falls_back():
    llm = FakeLLM(lambda p, s: "Here are no numbered items, just prose.")
    res = rewrite_query(llm, "original query", "multi_query")
    assert res.queries == ["original query"] and res.fallback is True


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="bogus"):
        rewrite_query(FakeLLM({}), "q", "bogus")


@pytest.mark.parametrize("mode", ["rewrite", "multi_query", "hyde"])
def test_llm_required_for_non_none(mode):
    with pytest.raises(ValueError, match="LLM"):
        rewrite_query(None, "q", mode)


@pytest.mark.parametrize(
    "reply",
    [
        "Here is the rewritten query:\n\nfoo bar",
        "Sure! Here is the rewritten query:\nfoo bar",
        "Sure, here's a better query\nfoo bar",
    ],
)
def test_rewrite_drops_preamble_lines(reply):
    res = rewrite_query(FakeLLM(lambda p, s: reply), "orig", "rewrite")
    assert res.queries == ["foo bar"] and res.fallback is False


def test_rewrite_preamble_only_falls_back():
    llm = FakeLLM(lambda p, s: "Here is the rewritten query:")
    res = rewrite_query(llm, "orig", "rewrite")
    assert res.queries == ["orig"] and res.fallback is True


def test_multi_query_drops_preamble_lines():
    llm = FakeLLM(lambda p, s: "Sure, here are 3 variants:\n\n1. a\n2. b\n3. c")
    res = rewrite_query(llm, "orig", "multi_query")
    assert res.queries == ["orig", "a", "b", "c"] and res.fallback is False


def test_multi_query_preamble_only_falls_back():
    llm = FakeLLM(lambda p, s: "Sure, here are 3 variants:")
    res = rewrite_query(llm, "orig", "multi_query")
    assert res.queries == ["orig"] and res.fallback is True


def test_multi_query_drops_numbered_preamble_item():
    llm = FakeLLM(lambda p, s: "1. Here are the variants:\n2. a")
    res = rewrite_query(llm, "orig", "multi_query")
    assert res.queries == ["orig", "a"]


@pytest.mark.parametrize("mode", ["rewrite", "multi_query", "hyde"])
def test_bad_llm_response_falls_back(mode):
    def blocked(prompt, system):
        raise LLMBadResponse("blocked by safety filter")

    res = rewrite_query(FakeLLM(blocked), "original query", mode)
    assert res.queries == ["original query"]
    assert res.as_passage is False
    assert res.fallback is True


@pytest.mark.parametrize(
    "reply",
    [
        "Here is a passage:\nBM25 saturates term frequency.",
        "Sure, here's the abstract:\n\nBM25 saturates term frequency.",
        "Abstract:\nBM25 saturates term frequency.",
    ],
)
def test_hyde_drops_preamble_line(reply):
    rw = rewrite_query(FakeLLM(lambda p, s: reply), "bm25", "hyde")
    assert rw.queries == ["BM25 saturates term frequency."]
    assert rw.fallback is False


def test_hyde_keeps_passage_starting_with_here():
    text = "Here we show that BM25 saturates term frequency."
    assert rewrite_query(FakeLLM(lambda p, s: text), "bm25", "hyde").queries == [text]


def test_rewrite_drops_search_verb_before_quoted_query():
    reply = 'search "marmoset brain region homologous to Broca\'s area"'
    rw = rewrite_query(FakeLLM(lambda p, s: reply), "q", "rewrite")
    assert rw.queries == ["marmoset brain region homologous to Broca's area"]


def test_rewrite_keeps_query_that_starts_with_search():
    reply = "search engine ranking with BM25"
    assert rewrite_query(FakeLLM(lambda p, s: reply), "q", "rewrite").queries == [reply]


@pytest.mark.parametrize(
    "reply",
    [
        "```\nfoo bar\n```",
        "```text\nfoo bar\n```",
        "Here is the query:\n```\nfoo bar\n```",
        "```foo bar```",
    ],
)
@pytest.mark.parametrize("mode", ["rewrite", "hyde"])
def test_code_fences_are_not_part_of_the_text(mode, reply):
    rw = rewrite_query(FakeLLM(lambda p, s: reply), "orig", mode)
    assert rw.queries == ["foo bar"] and rw.fallback is False


def test_hyde_fence_closed_on_the_last_text_line():
    rw = rewrite_query(FakeLLM(lambda p, s: "```text\nWe show.\nIt works.```"), "orig", "hyde")
    assert rw.queries == ["We show.\nIt works."]


def test_multi_query_in_a_code_fence():
    rw = rewrite_query(FakeLLM(lambda p, s: "```text\n1. a\n2. b\n```"), "orig", "multi_query")
    assert rw.queries == ["orig", "a", "b"]


@pytest.mark.parametrize("mode", ["rewrite", "hyde"])
def test_reply_of_only_a_fence_falls_back(mode):
    rw = rewrite_query(FakeLLM(lambda p, s: "```\n```"), "orig", mode)
    assert rw.queries == ["orig"] and rw.fallback is True


@pytest.mark.parametrize("text", ["OK-VQA benchmark", "Sure independence screening"])
def test_text_that_only_looks_like_a_preamble_is_kept(text):
    def queries(mode, reply):
        return rewrite_query(FakeLLM(lambda p, s: reply), "orig", mode).queries

    assert queries("rewrite", text) == [text]
    assert queries("multi_query", f"1. {text}\n2. a") == ["orig", text, "a"]
    assert queries("hyde", f"{text}\nis studied.") == [f"{text}\nis studied."]


@pytest.mark.parametrize("first", ["Sure here is the query", "Sure", "Okay - the query", "OK."])
def test_filler_line_without_a_colon_is_dropped(first):
    for mode in ("rewrite", "hyde"):
        rw = rewrite_query(FakeLLM(lambda p, s: f"{first}\nfoo bar"), "orig", mode)
        assert rw.queries == ["foo bar"]
    rw = rewrite_query(FakeLLM(lambda p, s: f"1. {first}\n2. a"), "orig", "multi_query")
    assert rw.queries == ["orig", "a"]
