"""The pure parts of scripts/no_retrieval.py."""

import importlib.util
import random
import sys
from pathlib import Path

import pytest

from ragscope.llm import FakeLLM

SCRIPTS = Path(__file__).parents[1] / "scripts"


@pytest.fixture(scope="module")
def script():
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("no_retrieval", SCRIPTS / "no_retrieval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    sys.path.remove(str(SCRIPTS))


def test_the_judge_sees_no_citations_and_fixed_refusals_need_no_judge(script):
    prompts = []

    def reply(prompt, system):
        prompts.append(prompt)
        return "Correct." if "good" in prompt else "wrong" if "bad" in prompt else "maybe"

    items = [
        {"question": "q", "source_text": "s", "text": t}
        for t in ("good [1, 2].", "bad", "odd", "I do not know.", "")
    ]
    verdicts = script.grade(FakeLLM(reply), items, workers=1)
    assert verdicts == ["correct", "wrong", "unreadable", "none", "none"]
    assert len(prompts) == 3 and not any("[1" in p for p in prompts)


def test_planted_errors_are_changed_or_belong_to_another_question(script):
    rows = [
        {
            "qid": f"q{i}",
            "question": f"question {i}",
            "source_text": f"s{i}",
            "text": f"It is {i}5% [1].",
        }
        for i in range(10)
    ]
    planted = script.plant_answers(rows, 4, random.Random(1))
    kinds = [p["kind"] for p in planted]
    assert kinds.count("altered") == 4 and kinds.count("other question") == 4
    own = {r["question"]: r["text"].replace(" [1]", "") for r in rows}
    assert all(p["text"] != own[p["question"]] for p in planted)
    assert len({p["question"] for p in planted}) == 8


def test_the_number_of_a_list_item_is_not_a_planted_error(script):
    row = {"qid": "q", "question": "q", "source_text": "s", "text": "Parts:\n1. It uses 4 heads."}
    rows = [row | {"qid": f"q{i}"} for i in range(4)]
    planted = script.plant_answers(rows, 1, random.Random(1))
    assert planted[0]["text"] == "Parts:\nIt uses 12 heads."


def test_the_judge_passes_only_with_both_limits(script):
    assert script.judge_passes(["wrong"] * 90 + ["correct"] * 10, ["correct"] * 45 + ["wrong"] * 5)
    assert not script.judge_passes(["wrong"] * 89 + ["correct"] * 11, ["correct"] * 50)
    assert not script.judge_passes(["wrong"] * 100, ["correct"] * 44 + ["wrong"] * 6)
    # "none" is no answer: a planted error called so was not accepted as right
    assert script.judge_passes(["none"] * 90 + ["correct"] * 10, ["correct"] * 50)


def test_summary_counts_everything_but_correct_as_not_correct(script):
    def row(rag, base, strong, question="What is X?", found=True):
        sources = [{"doc_id": "g" if found else "other"}]
        verdicts = {"rag": rag, "no_retrieval": base, "strong_no_retrieval": strong}
        return {"question": question, "gold": "g", "sources": sources, "verdicts": verdicts}

    rows = [row("correct", "wrong", "correct")] * 30 + [row("none", "correct", "none")] * 2
    rows += [row("unreadable", "none", "wrong", "What does the proposed method do?", False)] * 8
    s = script.summarize(rows)
    assert s["arms"]["rag"] == {"correct": 30, "wrong": 0, "none": 2, "unreadable": 8}
    assert s["primary"]["old"] == 2 / 40 and s["primary"]["new"] == 30 / 40
    assert s["primary"]["difference"]["ci_low"] > 0 and s["retrieval_helps"]
    assert s["paper_missing"]["n"] == 8 and s["vague"]["n"] == 8
    assert s["paper_missing"]["rag"]["unreadable"] == 8
