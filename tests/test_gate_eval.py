import json

import pytest
from typer.testing import CliRunner

from ragscope.cli import app
from ragscope.config import PipelineConfig
from ragscope.data import arxiv
from ragscope.gate import run as gate_run
from ragscope.gate.evaluate import evaluate_gate
from ragscope.gate.gate import GateConfig, write_gate_config
from ragscope.pipeline import SearchResult

runner = CliRunner()


class _Reranker:
    name = "stub-rerank"

    def score(self, query, doc_ids, docs):
        return [float(query)] * len(doc_ids)  # the question text is the evidence score


class _Pipeline:
    docs = {}

    def run(self, query, retrieval, rerank, k, trace_depth=0, rewrite=None):
        ranking = {f"d{i}": 1.0 - 0.1 * i for i in range(k)}
        return SearchResult(
            ranking=ranking,
            timings={},
            stages={"bm25": [("d0", 1.0)], "dense": [("d0", 1.0)]},
        )


def _gate(threshold):
    return GateConfig(
        signal="rerank_top", threshold=threshold, target_met=True, calib_sha256="0" * 64
    )


# a1: answerable hit, a2: answerable miss (gold d9 not in top 5), u: unindexed, t: trap.
ITEMS = [
    {"qid": "a1", "type": "answerable", "gold": "d0", "question": "0.9", "flagged": False},
    {"qid": "a2", "type": "answerable", "gold": "d9", "question": "0.8", "flagged": False},
    {"qid": "u", "type": "unindexed", "gold": None, "question": "0.7", "flagged": False},
    {"qid": "t", "type": "trap", "gold": None, "question": "0.2", "flagged": False},
]
MODEL_ABSTAINED = {"a1": False, "a2": True, "u": False, "t": False}


def _answers(items=ITEMS):
    return {
        i["qid"]: {
            "qid": i["qid"],
            "abstained": MODEL_ABSTAINED.get(i["qid"], False),
            "cited_doc_ids": [] if MODEL_ABSTAINED.get(i["qid"]) else ["d0", "d1"],
            "gold": i["gold"],
            "context": ["d0", "d1", "d2", "d3", "d4"],
        }
        for i in items
    }


LOGISTIC = GateConfig(
    signal="logistic",
    threshold=0.5,
    weights=[1.0, 0.0, 0.0],
    bias=0.0,
    mean=[0.5, 0.0, 0.0],
    std=[0.1, 1.0, 1.0],
    target_met=True,
    calib_sha256="0" * 64,
)


def _rows(items=ITEMS):
    cfg = PipelineConfig(name="t", dataset="x")
    return gate_run.item_signals(_Pipeline(), _Reranker(), cfg, items)


def test_three_systems_on_hand_example():
    # threshold 0.75: the gate passes a1 and a2 only.
    res = evaluate_gate(_rows(), _gate(0.75), _answers(), {"a1": 0.5, "a2": None}, LOGISTIC)
    s = res["systems"]
    # model answers a1, u, t; errors u, t
    assert (s["model_only"]["coverage"], s["model_only"]["risk"]) == (0.75, pytest.approx(2 / 3))
    # gate answers a1, a2; error a2
    assert (s["gate_only"]["coverage"], s["gate_only"]["risk"]) == (0.5, 0.5)
    # gate and model answer a1 only
    assert (s["gate_then_model"]["coverage"], s["gate_then_model"]["risk"]) == (0.25, 0.0)
    assert s["model_only"]["correct_abstention_rate"]["unindexed"] == 0.0
    assert s["gate_only"]["correct_abstention_rate"]["trap"] == 1.0
    assert s["gate_then_model"]["correct_abstention_rate"]["unindexed"] == 1.0
    assert s["model_only"]["false_abstention_rate"] == 0.5
    assert s["gate_only"]["false_abstention_rate"] == 0.0
    # the model's one refusal (a2) is a question whose gold paper was not retrieved
    assert s["model_only"]["abstained_with_gold_rate"] == 0.0
    strict = evaluate_gate(_rows(), _gate(0.95), _answers(), None, LOGISTIC)["systems"]
    assert strict["gate_only"]["abstained_with_gold_rate"] == 1.0
    # answer-level metrics: gate_then_model answers only a1 (faithfulness 0.5, cites d0 of 2)
    assert s["gate_then_model"]["faithfulness"] == 0.5
    assert s["gate_then_model"]["citation_precision"] == 0.5
    assert s["model_only"]["n_answered"] == 3
    diff = res["paired_error_diff_vs_model_only"]
    assert diff["n_resamples"] == 10_000 and diff["seed"] == 42
    assert set(diff) >= {"gate_only", "gate_then_model"}
    assert diff["gate_then_model"]["mean_diff"] == pytest.approx(-0.5)
    assert res["curves"]["rerank_top"]["aurc"] >= 0
    assert set(res["curves"]) == {"rerank_top", "margin", "agreement", "logistic"}
    assert res["chosen"] == "rerank_top"
    # logistic on rerank_top alone ranks like rerank_top
    assert res["curves"]["logistic"]["aurc"] == res["curves"]["rerank_top"]["aurc"]
    # metric denominators: gate_then_model has one judged and one cited answer
    assert (s["gate_then_model"]["n_faith"], s["gate_then_model"]["n_cited"]) == (1, 1)
    assert (s["gate_only"]["n_faith"], s["gate_only"]["n_cited"]) == (1, 1)  # a2 cites nothing


def test_logistic_curve_from_the_gate_when_none_given():
    lg = LOGISTIC.model_copy(update={"threshold": 0.75})
    res = evaluate_gate(_rows(), lg, _answers(), None)
    assert res["chosen"] == "logistic" and "logistic" in res["curves"]
    with pytest.raises(ValueError, match="logistic"):
        evaluate_gate(_rows(), _gate(0.75), _answers(), None)


def test_context_differs_from_m3_row_raises():
    answers = _answers()
    answers["a2"]["context"] = ["d0", "d1", "d2", "d3", "d9"]
    with pytest.raises(ValueError, match="a2"):
        evaluate_gate(_rows(), _gate(0.75), answers, None, LOGISTIC)


def test_flagged_reported_apart_and_judge_absent():
    items = [
        *ITEMS,
        {"qid": "f", "type": "unindexed", "gold": None, "question": "0.1", "flagged": True},
    ]
    res = evaluate_gate(_rows(items), _gate(0.75), _answers(items), None, LOGISTIC)
    assert res["n_scored"] == 4 and res["n_flagged"] == 1
    s = res["systems"]
    assert s["model_only"]["n"] == 4 and s["model_only"]["coverage"] == 0.75
    assert s["model_only"]["correct_abstention_rate"]["unindexed_flagged"] == 0.0
    assert s["gate_only"]["correct_abstention_rate"]["unindexed_flagged"] == 1.0
    assert s["gate_then_model"]["faithfulness"] is None


def test_nothing_answered_gives_none_risk():
    res = evaluate_gate(_rows(), _gate(5.0), _answers(), None, LOGISTIC)
    s = res["systems"]["gate_only"]
    assert s["coverage"] == 0.0 and s["risk"] is None


def _cli_env(tmp_path, monkeypatch, answers=None, calibration=True):
    data = tmp_path / "data"
    data.mkdir()  # no calib_set.jsonl here
    lines = [{**i, "split": "test", "fallback": False, "jaccard": 0.0} for i in ITEMS]
    (data / "answer_set.jsonl").write_text("\n".join(json.dumps(i) for i in lines), "utf-8")
    monkeypatch.setattr(arxiv, "ARXIV_DIR", data)
    res_dir = tmp_path / "res"
    (res_dir / "arxiv" / "answers").mkdir(parents=True)
    rows = list((answers or _answers()).values())
    (res_dir / "arxiv" / "answers" / "local__test.json").write_text(
        json.dumps({"per_question": rows}), "utf-8"
    )
    if calibration:
        report = {
            "candidates": {"logistic": {"threshold": 0.5, "target_met": True}},
            "target_risk": 0.1,
            "calib_sha256": "0" * 64,
            "logistic": {k: getattr(LOGISTIC, k) for k in ("weights", "bias", "mean", "std")},
        }
        (res_dir / "arxiv" / "gate").mkdir(parents=True)
        (res_dir / "arxiv" / "gate" / "calibration.json").write_text(json.dumps(report), "utf-8")
    gate_path = tmp_path / "gate.yaml"
    write_gate_config(_gate(0.75), gate_path)
    cfg_path = tmp_path / "ae.yaml"
    cfg_path.write_text(
        "question_llm: q.yaml\njudge_llm: j.yaml\ngenerators: {local: l.yaml}\n"
        "cross_check_llm: c.yaml\n"
    )
    monkeypatch.setattr(
        gate_run,
        "build_parts",
        lambda cfg: (_Pipeline(), _Reranker(), PipelineConfig(name="t", dataset="x")),
    )
    args = ["eval-gate", "-c", str(cfg_path), "--generator", "local", "--gate", str(gate_path)]
    return runner.invoke(app, [*args, "--results-dir", str(res_dir)]), res_dir


def test_eval_gate_never_reads_calib(tmp_path, monkeypatch):
    result, res_dir = _cli_env(tmp_path, monkeypatch)
    assert result.exit_code == 0, result.output
    out = json.loads((res_dir / "arxiv" / "gate" / "test__local.json").read_text())
    assert out["systems"]["gate_then_model"]["coverage"] == 0.25
    assert out["systems"]["model_only"]["faithfulness"] is None
    assert "logistic" in out["curves"] and out["chosen"] == "rerank_top"


def test_eval_gate_missing_m3_row_exits_1(tmp_path, monkeypatch):
    answers = _answers()
    del answers["t"]
    result, _ = _cli_env(tmp_path, monkeypatch, answers)
    assert result.exit_code == 1 and "eval-gate failed: no M3 answer" in result.output
    assert "Traceback" not in result.output


def test_eval_gate_context_mismatch_exits_1(tmp_path, monkeypatch):
    answers = _answers()
    answers["u"]["context"] = ["d4", "d3", "d2", "d1", "d0"]
    result, _ = _cli_env(tmp_path, monkeypatch, answers)
    assert result.exit_code == 1 and "eval-gate failed:" in result.output and "u" in result.output


def test_eval_gate_without_calibration_exits_1(tmp_path, monkeypatch):
    result, _ = _cli_env(tmp_path, monkeypatch, calibration=False)
    assert result.exit_code == 1 and "eval-gate failed:" in result.output
    assert "calibration" in result.output
