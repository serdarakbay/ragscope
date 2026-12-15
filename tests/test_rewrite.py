"""Unit tests for query rewriting modes and parse fallbacks."""

import pytest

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
