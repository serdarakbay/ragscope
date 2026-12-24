"""Owner labels: blind CSV export, import with kappa, judge cross-check, kappa statistics."""

import csv
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ragscope.cli import app
from ragscope.config import load_answer_eval_config
from ragscope.data import arxiv
from ragscope.eval import faithfulness, labels
from ragscope.eval.stats import cohen_kappa, kappa_ci
from ragscope.llm import BudgetExceeded, CachedClient, FakeLLM
from ragscope.llm.base import LLMResult

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "tiny"
cli = CliRunner()

# Two generators, two answers each with one claim. Judge verdicts by claim text; the owner
# disagrees with the judge on one claim (gb-2).
CLAIMS = {"ga-1": "yes", "ga-2": "yes", "gb-1": "no", "gb-2": "no"}
OWNER = {"ga-1": "yes", "ga-2": "yes", "gb-1": "no", "gb-2": "yes"}


def _set_item(qid, split="test", fallback=False, type_="answerable"):
    return {
        "qid": qid,
        "question": f"What about {qid}?",
        "type": type_,
        "gold": "d01" if type_ == "answerable" else None,
        "source_id": "d01",
        "source_text": f"abstract of {qid}",
        "jaccard": 0.1,
        "flagged": False,
        "fallback": fallback,
        "split": split,
    }


def _row(qid, claim):
    return {
        "qid": qid,
        "type": "answerable",
        "gold": "d01",
        "question": f"q {qid}",
        "context": ["d01", "d02"],
        "answer": f"{claim} [1].",
        "cited_doc_ids": ["d01"],
        "invalid_citations": [],
        "abstained": False,
        "uncited": False,
    }


def _judge_reply(prompt, system):
    if "Reply with yes or no" in prompt:
        return CLAIMS[prompt.split("Claim: ")[1].split("\n")[0]]
    claim = prompt.split("Answer:\n")[1].split(" [1]")[0]
    return json.dumps([{"claim": claim, "citations": [1]}])


def _judged_env(tmp_path, monkeypatch, extra_cfg="", cross=None):
    """Answer set + judged answers for generators `ga` and `gb`; returns the config path."""
    judge_yaml = tmp_path / "judge.yaml"
    judge_yaml.write_text("backend: ollama\nmodel: judge-model\n", encoding="utf-8")
    cross_yaml = tmp_path / "cross.yaml"
    cross_yaml.write_text(
        "backend: ollama\nmodel: cross-model\nbudget_tokens: 200\n", encoding="utf-8"
    )
    pipe = tmp_path / "pipe.yaml"
    pipe.write_text(
        f"base: {(ROOT / 'configs' / 'fixture.yaml').as_posix()}\n"
        f"dataset: {FIXTURE.as_posix()}\n"
        f"results_dir: {(tmp_path / 'results').as_posix()}\n"
        f"cache_dir: {(tmp_path / 'cache').as_posix()}\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "answer_eval.yaml"
    cfg_path.write_text(
        f"pipeline_config: {pipe.as_posix()}\n"
        f"question_llm: {judge_yaml.as_posix()}\njudge_llm: {judge_yaml.as_posix()}\n"
        f"generators: {{ga: {judge_yaml.as_posix()}, gb: {judge_yaml.as_posix()}}}\n"
        f"cross_check_llm: {cross_yaml.as_posix()}\n" + extra_cfg,
        encoding="utf-8",
    )
    set_dir = tmp_path / "processed"
    set_dir.mkdir()
    monkeypatch.setattr(arxiv, "ARXIV_DIR", set_dir)
    items = [
        _set_item("q1"),
        _set_item("q2", type_="trap"),
        _set_item("q3", split="dev"),
        _set_item("q4", fallback=True),
    ]
    arxiv._write_jsonl(set_dir / "answer_set.jsonl", items)

    out_dir = tmp_path / "results" / "tiny" / "answers"
    out_dir.mkdir(parents=True)
    for gen in ["ga", "gb"]:
        record = {
            "generator": {"name": gen, "backend": "ollama", "model": f"{gen}-model"},
            "per_question": [_row(f"{gen}q1", f"{gen}-1"), _row(f"{gen}q2", f"{gen}-2")],
        }
        (out_dir / f"{gen}__test.json").write_text(json.dumps(record), encoding="utf-8")

    judge = FakeLLM(_judge_reply, model="judge-model")
    monkeypatch.setattr(
        faithfulness,
        "make_client",
        lambda cfg, cache_dir=None: cross if cfg.model == "cross-model" else judge,
    )
    cfg = load_answer_eval_config(cfg_path)
    for gen in ["ga", "gb"]:
        faithfulness.judge_answers(cfg, gen)
    return cfg_path


def _read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_cohen_kappa_known_values():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    # 2x2 table over 10 items (a = rows, b = columns):
    #            b yes  b no
    #   a yes      4      1      a yes = 5/10
    #   a no       2      3      b yes = 6/10
    # observed agreement po = (4 + 3) / 10 = 0.7
    # chance agreement   pe = 0.5 * 0.6 + 0.5 * 0.4 = 0.3 + 0.2 = 0.5
    # kappa = (po - pe) / (1 - pe) = (0.7 - 0.5) / 0.5 = 0.4
    a = [True] * 4 + [True] * 1 + [False] * 2 + [False] * 3
    b = [True] * 4 + [False] * 1 + [True] * 2 + [False] * 3
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    # Full disagreement with balanced labels: po = 0, pe = 0.5, kappa = -1.
    assert cohen_kappa([True, False], [False, True]) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        cohen_kappa([True], [True, False])
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_kappa_ci_contains_point():
    a = [True] * 4 + [True] * 1 + [False] * 2 + [False] * 3
    b = [True] * 4 + [False] * 1 + [True] * 2 + [False] * 3
    point, lo, hi = kappa_ci(a * 3, b * 3, n_resamples=2000, seed=42)
    assert point == pytest.approx(0.4)
    assert lo <= point <= hi
    assert lo < hi
    assert kappa_ci(a * 3, b * 3, n_resamples=2000, seed=42) == (point, lo, hi)  # seeded


def test_export_hides_judge_labels(tmp_path, monkeypatch):
    cfg_path = _judged_env(tmp_path, monkeypatch, "n_label_questions: 5\nn_label_claims: 3\n")
    cfg = load_answer_eval_config(cfg_path)
    csv_path, key_path = labels.export_labels(cfg, tmp_path / "labels")

    rows = _read_csv(csv_path)
    assert list(rows[0]) == labels.CSV_COLUMNS
    questions = [r for r in rows if r["kind"] == "question"]
    claims = [r for r in rows if r["kind"] == "claim"]
    # Only usable test questions (q3 is dev, q4 a fallback); 3 of the 4 claims.
    assert sorted(r["question"] for r in questions) == ["What about q1?", "What about q2?"]
    assert questions[0]["source_text"].startswith("abstract of")
    assert len(claims) == 3
    assert all(r["source_text"].startswith("BM25 ranking function\n") for r in claims)
    for r in rows:
        for column in ["sensible", "answerable_from_gold", "gold_correct", "supported", "notes"]:
            assert r[column] == ""

    text = csv_path.read_text(encoding="utf-8-sig")
    for hidden in ["judge", "ga-model", "gb-model", "cross-model", '"ga"', ",ga,", ",gb,"]:
        assert hidden not in text

    key = json.loads(key_path.read_text(encoding="utf-8"))
    assert set(key["rows"]) == {r["row_id"] for r in rows}
    claim_keys = [v for v in key["rows"].values() if v["kind"] == "claim"]
    assert {k["generator"] for k in claim_keys} <= {"ga", "gb"}
    assert all("judge" in k and "claim_index" in k for k in claim_keys)
    question_keys = [v for v in key["rows"].values() if v["kind"] == "question"]
    assert sorted(k["type"] for k in question_keys) == ["answerable", "trap"]
    assert "trap" not in text  # the question type stays in the key only
    assert not any(v in ("answerable", "trap", "unindexed") for r in rows for v in r.values())

    # Seeded: a second export writes the same file.
    first = csv_path.read_text(encoding="utf-8-sig")
    labels.export_labels(cfg, tmp_path / "labels")
    assert csv_path.read_text(encoding="utf-8-sig") == first


def test_import_computes_kappa(tmp_path, monkeypatch):
    # NLI is stubbed: every claim is "entailed".
    monkeypatch.setattr(faithfulness, "nli_entailment", lambda name, pairs: [0.9] * len(pairs))
    cfg_path = _judged_env(
        tmp_path, monkeypatch, "n_label_questions: 5\nn_label_claims: 4\nnli_model: stub-nli\n"
    )
    labels_dir = tmp_path / "labels"
    result = cli.invoke(app, ["export-labels", "-c", str(cfg_path), "--out-dir", str(labels_dir)])
    assert result.exit_code == 0, result.output

    csv_path = labels_dir / "labels.csv"
    rows = _read_csv(csv_path)
    question_fill = {
        "What about q1?": {"sensible": "yes", "answerable_from_gold": "no", "gold_correct": ""},
        "What about q2?": {
            "sensible": " Yes ",
            "answerable_from_gold": "yes",
            "gold_correct": "maybe",
        },
    }
    for r in rows:
        if r["kind"] == "question":
            r.update(question_fill[r["question"]])
        else:
            r["supported"] = OWNER[r["claim"]]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=labels.CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    result = cli.invoke(app, ["import-labels", "-c", str(cfg_path), str(csv_path)])
    assert result.exit_code == 0, result.output
    saved = json.loads((tmp_path / "results" / "tiny" / "labels.json").read_text("utf-8"))

    # Rates per question type: "no" on a trap's answerable_from_gold is the intended answer.
    q = saved["questions_by_type"]
    assert set(q) == {"answerable", "trap"}
    assert q["answerable"]["sensible"] == {"n": 1, "n_yes": 1, "yes_rate": 1.0}
    assert q["answerable"]["answerable_from_gold"] == {"n": 1, "n_yes": 0, "yes_rate": 0.0}
    assert q["answerable"]["gold_correct"] == {"n": 0, "n_yes": 0, "yes_rate": None}
    assert q["trap"]["sensible"] == {"n": 1, "n_yes": 1, "yes_rate": 1.0}
    assert q["trap"]["answerable_from_gold"] == {"n": 1, "n_yes": 1, "yes_rate": 1.0}
    assert q["trap"]["gold_correct"] == {"n": 0, "n_yes": 0, "yes_rate": None}
    assert saved["n_blank"] == 1
    assert saved["n_unrecognised"] == 1
    # Judge T T F F vs owner T T F T: po = 3/4, pe = 0.5 * 0.75 + 0.5 * 0.25 = 0.5, kappa = 0.5.
    judge = saved["judge_vs_owner"]
    assert judge["n"] == 4
    assert judge["kappa"] == pytest.approx(0.5)
    assert judge["b_no_when_a_yes"] == 0.0 and judge["b_yes_when_a_no"] == pytest.approx(0.5)
    assert {s: v["population"] for s, v in judge["strata"].items()} == {"hard": 2, "easy": 2}
    # NLI all T vs owner T T F T: po = 3/4, pe = 1 * 0.75 = 0.75, kappa = 0.
    assert saved["nli_vs_owner"]["kappa"] == pytest.approx(0.0)
    assert saved["nli_vs_owner"]["n"] == 4


class BudgetedFake:
    """Cross-check judge that says yes, then hits its token budget on the third call."""

    backend = "gemini"
    model = "cross-model"

    def __init__(self):
        self.calls = 0
        self.tokens_used = 0

    def generate(self, prompt, *, system=None):
        if self.calls == 2:
            raise BudgetExceeded("cross-model: budget_tokens=200 (used 200)")
        self.calls += 1
        self.tokens_used += 100
        return LLMResult("yes", 90, 10, 0.01, self.backend, self.model)


def test_cross_check_stops_at_budget(tmp_path, monkeypatch):
    budgeted = BudgetedFake()
    cross = CachedClient(budgeted, tmp_path / "cache")  # as make_client builds it
    cfg_path = _judged_env(tmp_path, monkeypatch, "cross_check_n: 4\n", cross=cross)
    result = cli.invoke(app, ["cross-check", "-c", str(cfg_path)])
    assert result.exit_code == 0, result.output
    assert "Traceback" not in result.output
    saved = json.loads((tmp_path / "results" / "tiny" / "cross_check.json").read_text("utf-8"))

    assert saved["stopped_at_budget"] is True
    assert saved["n_sampled"] == 4
    assert saved["n_judged"] == 2
    assert saved["tokens_spent_this_run"] == 200
    assert saved["tokens_used_total"] == 200
    assert saved["budget_tokens"] == 200
    assert saved["cross_check_model"] == "cross-model"
    assert len(saved["items"]) == 2
    assert all(i["cross_check"] is True for i in saved["items"])
    # The two "no" claims are the hard ones and go first; the budget stop hits the easy ones.
    assert [i["stratum"] for i in saved["items"]] == ["hard", "hard"]
    assert saved["agreement"]["n"] == 2 and saved["agreement"]["kappa"] is None
    assert saved["agreement"]["strata"]["hard"]["disagree"] == 2

    # A rerun answers the judged claims from the cache: nothing spent this run.
    result = cli.invoke(app, ["cross-check", "-c", str(cfg_path)])
    assert result.exit_code == 0, result.output
    saved = json.loads((tmp_path / "results" / "tiny" / "cross_check.json").read_text("utf-8"))
    assert saved["n_judged"] == 2
    assert saved["tokens_spent_this_run"] == 0
    assert saved["tokens_used_total"] == 200
