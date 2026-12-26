"""scripts/checker_exam.py: planted errors, thresholds and the rule."""

import importlib.util
import random
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"


@pytest.fixture
def exam(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("checker_exam", SCRIPTS / "checker_exam.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_negation(exam):
    assert exam.negate("The method is fast") == "The method is not fast"
    assert exam.negate("The method is not fast") is None and exam.negate("It works") is None


def test_every_kind_is_planted_with_the_right_source(exam):
    texts = ["It needs 5 steps", "It gives higher scores", "It is a survey", "They use graphs"]
    claims = [
        {"qid": f"q{n}", "text": texts[n % 4], "cited": ["right"], "others": ["other"]}
        for n in range(40)
    ]
    items = exam.plant(claims, random.Random(1))
    by_kind = {k: [i for i in items if i["kind"] == k] for k in {i["kind"] for i in items}}
    assert set(by_kind) == {"unchanged", "number", "direction", "negation", "other source"}
    assert {i["text"] for i in by_kind["number"]} == {"It needs 15 steps"}
    assert {i["text"] for i in by_kind["direction"]} == {"It gives lower scores"}
    assert all(i["docs"] == ["other"] for i in by_kind["other source"])
    assert all(i["docs"] == ["right"] for i in by_kind["negation"])
    changed = [i["qid"] for i in items if i["kind"] != "unchanged"]
    assert len(changed) == len(set(changed))


def test_threshold_and_grades(exam):
    kinds = np.array((["unchanged"] * 10 + ["number"] * 5 + ["other source"] * 5) * 2)
    scores = np.array(([0.5 + n / 100 for n in range(10)] + [0.1] * 5 + [0.1] * 4 + [0.9]) * 2)
    first = np.arange(40) < 20
    with np.errstate(invalid="ignore"), pytest.warns(RuntimeWarning):  # kinds without an item
        g = exam.grade(scores, kinds, first)
    assert g["threshold"] == pytest.approx(0.51) and g["rejects_unchanged"] == pytest.approx(0.1)
    assert g["catches_changed"] == 1.0 and g["catches"]["other source"] == pytest.approx(0.8)
    weak = {"rejects_unchanged": 0.1, "catches_changed": 0.3, "catches": {"other source": 0.2}}
    assert exam.passes({"word overlap": weak, "m": g}, "m")
    assert not exam.passes({"word overlap": g, "m": g}, "m")


def test_auc(exam):
    assert exam.auc(np.array([0.1, 0.2]), np.array([0.8, 0.9])) == 1.0
    assert exam.auc(np.array([0.5]), np.array([0.5])) == 0.5


def test_second_checker_compares_answers_not_claims(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import second_checker as second

    def claim(qid, gemma, mini, cited=("a",)):
        return {"qid": qid, "supported": gemma, "minicheck": mini, "cited_doc_ids": list(cited)}

    old = [claim("q1", True, True), claim("q1", False, False, cited=()), claim("q2", True, False)]
    new = [claim("q1", True, True), claim("q2", True, True), claim("q3", None, True)]
    gemma = second.compare(old, new, "supported")
    assert (gemma["old"], gemma["new"], gemma["difference"]["n"]) == (0.75, 1.0, 2)
    assert second.compare(old, new, "minicheck")["old"] == 0.25
    unread = [*old, claim("q1", None, False)]  # no Gemma label: left out for MiniCheck as well
    assert second.compare(unread, new, "minicheck")["old"] == 0.25
    both = second.agreement([*old, *new])
    assert both["claims"] == 4 and both["same_verdict"] == 0.75
