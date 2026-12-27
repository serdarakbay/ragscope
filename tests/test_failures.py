"""The pure parts of scripts/failures.py, on small made-up rows."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ragscope.llm import LLMBadResponse

SCRIPT = Path(__file__).parents[1] / "scripts" / "failures.py"
spec = importlib.util.spec_from_file_location("failures", SCRIPT)
failures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(failures)


def answer(qid, kind, cited=(), abstained=False, flagged=False):
    gold = qid.split("-", 1)[1] if kind == "answerable" else None
    return {
        "qid": qid,
        "type": kind,
        "gold": gold,
        "flagged": flagged,
        "text": f"text of {qid}",
        "cited": list(cited),
        "abstained": abstained,
    }


ANSWERS = [
    answer("answerable-a", "answerable", ["a", "x"]),
    answer("answerable-b", "answerable", ["x"]),
    answer("answerable-c", "answerable", abstained=True),
    answer("answerable-d", "answerable", ["x"]),
    answer("answerable-e", "answerable", abstained=True),
    answer("unindexed-f", "unindexed", ["x"]),
    answer("unindexed-g", "unindexed", abstained=True),
    answer("unindexed-h", "unindexed", ["x"], flagged=True),
    answer("trap-i", "trap", ["i"]),
    answer("trap-j", "trap", ["j"]),
]
# a, d and e have their paper in the sources; b has it at rank 6; c does not have it at all.
SEARCH = {
    a["qid"]: {"question": f"question {a['qid']}?", "context": ["x", "y"], "pool": ["x", "y"]}
    for a in ANSWERS
}
for q in "ade":
    SEARCH[f"answerable-{q}"]["context"] = ["x", q]
SEARCH["answerable-b"]["pool"] = ["x", "y", "z", "v", "w", "b"]
VERDICTS = {"trap-i": "fell", "trap-j": "noticed"}
CLAIMS = [
    {"prompt": "cite-check", "qid": "answerable-a", "text": "1", "cited_doc_ids": ["a"]},
    {"prompt": "cite-check", "qid": "answerable-a", "text": "2", "cited_doc_ids": ["a"]},
    {"prompt": "cite-check", "qid": "answerable-a", "text": "3", "cited_doc_ids": []},
    {"prompt": "m3-v1", "qid": "answerable-a", "text": "4", "cited_doc_ids": []},
]
for c, ok in zip(CLAIMS, (True, False, False, False), strict=True):
    c["supported"] = ok


def test_rules_put_every_answer_in_its_group():
    out = failures.by_rule(ANSWERS, SEARCH, VERDICTS, CLAIMS)
    assert {k: (v["n"], v["of"]) for k, v in out["counts"].items()} == {
        "answerable, answered from a different paper": (1, 5),
        "unindexed, answered from a different paper": (1, 2),
        "trap, fell for it (LLM verdict)": (1, 2),
        "claim without a citation": (1, 3),
        "claim not supported by the cited source": (1, 3),
        "paper in the sources, not cited": (1, 3),
        "paper in the sources, refused": (1, 3),
        "paper missing, refused (search miss)": (1, 5),
        "unindexed but flagged, answered": (1, 1),
    }
    assert out["missing_paper"] == {"rank 6 to 10": 1, "not in the first 10": 1}
    rows = {r["qid"]: r["group"] for r in out["rows"] if "answer" in r}
    assert "answerable-a" not in rows and "unindexed-g" not in rows and "trap-j" not in rows
    assert rows["answerable-d"] == "paper in the sources, not cited"


def test_upper_bound():
    assert failures.upper_bound(0, 278) == pytest.approx(0.0132, abs=1e-4)
    # Known exact 95% interval of 5 in 10.
    assert failures.upper_bound(5, 10) == pytest.approx(0.8129, abs=1e-4)
    assert failures.upper_bound(3, 3) == 1.0


def test_controls_are_right_answers_and_repeatable():
    picked = failures.pick_controls(ANSWERS, CLAIMS[:1], 30)
    assert [r["qid"] for r in picked] == ["answerable-a"]
    assert failures.pick_controls(ANSWERS, CLAIMS, 30) == []  # one of its claims is unsupported


def test_prompt_does_not_give_the_verdict_away():
    docs = {"x": "Paper X", "a": "Paper A"}
    prompt = failures.cause_prompt("Q?", "Answer [1].", ["x", "a"], docs, "Paper A", False)
    turned = failures.cause_prompt("Q?", "Answer [1].", ["x", "a"], docs, "Paper A", True)
    assert "[1] Paper X" in prompt and "[2] Paper A" in prompt
    assert not any(g in prompt for g in ("different paper", "trap", "unindexed", "control"))
    order = [prompt.index(f"- {c}:") for c in failures.CAUSES]
    assert order == sorted(order)
    order = [turned.index(f"- {c}:") for c in failures.CAUSES]
    assert order == sorted(order, reverse=True)


@pytest.mark.parametrize(
    "reply, cause",
    [
        ('{"reason": "r", "cause": "vague question"}', "vague question"),
        ('```json\n{"reason": "r", "cause": "Broken question"}\n```', "broken question"),
        ('{"reason": "r", "cause": "something else"}', None),
        ("no json", None),
        ("[1]", None),
        ('{"cause": 3}', None),
    ],
)
def test_parse_cause(reply, cause):
    assert failures.parse_cause(reply)["cause"] == cause


def test_ask_keeps_a_blocked_reply_as_no_cause():
    def generate(prompt, system):
        raise LLMBadResponse("blocked")

    assert failures.ask(SimpleNamespace(generate=generate), "p")["cause"] is None


def test_summary_counts_only_causes_given_both_times():
    def row(group, first, second):
        return {"group": group, "first": {"cause": first}, "second": {"cause": second}}

    rows = [
        row("g", "vague question", "vague question"),
        row("g", "vague question", "unclear"),
        row("g", None, None),
        row("control", "unclear", "unclear"),
        row("control", "broken question", "broken question"),
    ]
    out = failures.summarize_causes(rows)
    assert out["same_twice"] == {"n": 3, "of": 5}
    assert out["groups"]["g"] == {"vague question": 1, "no stable cause": 2}
    assert out["controls_with_a_cause"] == {"n": 1, "of": 2}
    assert out["weak"] is True  # 3 of 5 is below 0.8


def test_a_new_rules_run_drops_no_causes(tmp_path):
    path = tmp_path / "failures.json"
    failures.save(path, "causes", {"model": "m"})
    failures.save(path, "rules", {"counts": {}})
    assert json.loads(path.read_text("utf-8")) == {
        "rules": {"counts": {}},
        "causes": {"model": "m"},
    }
