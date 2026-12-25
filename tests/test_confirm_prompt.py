"""scripts/confirm_prompt.py with fake models: selection, judging and the decision rule."""

import importlib.util
from pathlib import Path

import pytest

from ragscope.generate.answer import ABSTAIN_PHRASE, SYSTEMS
from ragscope.llm import FakeLLM

SCRIPTS = Path(__file__).parents[1] / "scripts"


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("confirm_prompt", SCRIPTS / "confirm_prompt.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def question(n: int, kind: str) -> dict:
    return {
        "qid": f"{kind}-{n}",
        "type": kind,
        "gold": "a" if kind == "answerable" else None,
        "flagged": False,
        "question": f"{kind} question {n}?",
        "source_text": "The abstract.",
        "sources": [{"doc_id": d, "title": d, "text": f"text of {d}"} for d in "abcde"],
    }


def generator(prompt: str, system: str) -> str:
    """The new prompt cites every sentence, the old one leaves the second without a source."""
    if "unindexed" in prompt:
        return ABSTAIN_PHRASE
    if system == SYSTEMS["cite-check"]:
        return "First fact [1]. Second fact [1]."
    return "First fact [1]. Second fact."


def judge(prompt: str, system: str) -> str:
    if prompt.startswith("Split"):
        second = "[1]" if "Second fact [1]" in prompt else "[]"
        return f'[{{"claim": "First", "citations": [1]}}, {{"claim": "Second", "citations": {second}}}]'  # noqa: E501
    return "NOTICED" if prompt.startswith("Abstract") else "yes"


def test_selection_keeps_the_drawn_order(script):
    items = [question(n, "answerable") for n in range(300)] + [question(0, "trap")]
    chosen = script.select(items)
    assert [i["qid"] for i in chosen[:2]] == ["answerable-0", "answerable-1"]
    assert len(chosen) == 241 and chosen[-1]["type"] == "trap"


def test_more_citations_raise_faithfulness_and_keep_the_prompt(script):
    rows = [question(n, k) for k in ("answerable", "unindexed", "trap") for n in range(4)]
    script.answers(rows, FakeLLM(generator))
    script.judge(rows, FakeLLM(judge), workers=2)
    s = script.summarize(rows)
    assert (s["faithfulness"]["old"], s["faithfulness"]["new"]) == (0.5, 1.0)
    assert (s["coverage"]["old"], s["coverage"]["new"]) == (0.5, 1.0)
    assert s["cited_support"]["difference"]["mean"] == 0
    assert s["citation_recall"]["new"] == s["unindexed_refused"]["new"] == 1.0
    assert s["traps"]["cite-check"]["noticed"] == 4 and s["keep_new_prompt"] is True


def test_prompt_goes_when_it_stops_refusing(script):
    rows = [question(n, k) for k in ("answerable", "unindexed", "trap") for n in range(4)]
    script.answers(rows, FakeLLM(generator))
    for r in rows:
        if r["type"] == "unindexed":
            r["cite-check"]["abstained"] = False
    script.judge(rows, FakeLLM(judge), workers=2)
    assert script.summarize(rows)["keep_new_prompt"] is False
