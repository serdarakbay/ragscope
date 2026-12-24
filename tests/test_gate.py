import json
import math

import pytest
from typer.testing import CliRunner

from ragscope.cli import app
from ragscope.config import PipelineConfig
from ragscope.data import arxiv
from ragscope.gate import run as gate_run
from ragscope.gate.gate import (
    GateConfig,
    evidence_score,
    load_gate_config,
    passes,
)
from ragscope.pipeline import SearchResult

runner = CliRunner()


def _gate(**kw):
    base = {"signal": "margin", "threshold": 0.5, "target_met": True, "calib_sha256": "x"}
    return GateConfig(**{**base, **kw})


def test_evidence_score_single_signal():
    g = _gate(signal="margin", threshold=0.3)
    s = {"rerank_top": 1.0, "margin": 0.4, "agreement": 0.2}
    assert evidence_score(s, g) == 0.4
    assert passes(0.4, g) and passes(0.3, g) and not passes(0.29, g)


def test_evidence_score_logistic():
    g = _gate(
        signal="logistic",
        weights=[1.0, -2.0, 0.5],
        bias=0.25,
        mean=[1.0, 0.0, 0.5],
        std=[2.0, 1.0, 0.5],
    )
    s = {"rerank_top": 3.0, "margin": 0.5, "agreement": 1.0}
    z = 0.25 + 1.0 * (3 - 1) / 2 - 2.0 * 0.5 + 0.5 * (1.0 - 0.5) / 0.5
    assert evidence_score(s, g) == pytest.approx(1 / (1 + math.exp(-z)))


def test_gate_config_forbids_extra():
    with pytest.raises(ValueError):
        _gate(bogus=1)


def _row(qid, typ, top, margin, agree, error, flagged=False):
    return {
        "qid": qid,
        "type": typ,
        "flagged": flagged,
        "signals": {"rerank_top": top, "margin": margin, "agreement": agree},
        "error": error,
    }


ROWS = [
    _row("a1", "answerable", 5.0, 0.9, 0.7, False),
    _row("a2", "answerable", 4.0, 0.2, 0.6, False),
    _row("a3", "answerable", 3.0, 0.7, 0.5, False),
    _row("u1", "unindexed", -2.0, 0.1, 0.1, True),
    _row("u2", "unindexed", -3.0, 0.8, 0.0, True),
    _row("t1", "trap", 0.0, 0.3, 0.2, True),
]


def test_calibrate_gate_on_fixture():
    g, report = gate_run.calibrate_gate(ROWS, "sha")
    assert set(report["candidates"]) == {"rerank_top", "margin", "agreement", "logistic"}
    aurcs = {k: v["aurc"] for k, v in report["candidates"].items()}
    assert aurcs[report["chosen"]] == min(aurcs.values())
    assert g.signal == report["chosen"]
    assert g.calib_sha256 == "sha"
    assert g.signal == "rerank_top"  # separates the three answerable items perfectly
    assert g.threshold == 3.0 and g.target_met
    assert report["n_by_type"] == {"answerable": 3, "unindexed": 2, "trap": 1}


def test_flagged_left_out_of_fit():
    base, _ = gate_run.calibrate_gate(ROWS, "sha")
    flagged = _row("u9", "unindexed", 9.0, 0.0, 1.0, True, flagged=True)
    g, report = gate_run.calibrate_gate([*ROWS, flagged], "sha")
    assert g == base
    assert report["n_flagged_excluded"] == 1 and report["n_fit"] == 6


def test_logistic_threshold_uses_serving_score():
    rows = [_row(f"a{i}", "answerable", 1.0, 0.1 * i, 0.5, False) for i in range(1, 11)] + [
        _row(f"t{i}", "trap", 1.0, 0.1 * i, 0.5, True) for i in range(1, 11)
    ]
    _, report = gate_run.calibrate_gate(rows, "sha")
    assert set(report["candidates"]) == {"rerank_top", "margin", "agreement", "logistic"}
    g = gate_run.logistic_gate(report)
    share = sum(passes(evidence_score(r["signals"], g), g) for r in rows) / len(rows)
    assert report["candidates"]["logistic"]["coverage"] == share
    assert 0.0 < share <= 1.0


def test_calibration_report_keeps_logistic_fit_and_sha():
    g, report = gate_run.calibrate_gate(ROWS, "sha", k_context=3)
    assert report["calib_sha256"] == "sha" and g.k_context == 3
    fit = report["logistic"]
    assert set(fit) == {"weights", "bias", "mean", "std"} and len(fit["weights"]) == 3
    lg = gate_run.logistic_gate(report)
    assert lg.signal == "logistic" and lg.k_context == 3
    assert lg.threshold == report["candidates"]["logistic"]["threshold"]
    assert lg.weights == fit["weights"] and lg.calib_sha256 == "sha"


def test_gate_config_k_context_default_for_old_yaml(tmp_path):
    path = tmp_path / "gate.yaml"
    path.write_text(
        "signal: margin\nthreshold: 0.5\ntarget_met: true\ncalib_sha256: x\n", encoding="utf-8"
    )
    assert load_gate_config(path).k_context == 5


class _Reranker:
    name = "stub-rerank"

    def score(self, query, doc_ids, docs):
        return [float(len(d)) for d in doc_ids]


class _Pipeline:
    docs = {}

    def __init__(self):
        self.calls = []

    def run(self, query, retrieval, rerank, k, trace_depth=0, rewrite=None):
        self.calls.append((k, trace_depth))
        ranking = {f"d{i}": 1.0 - 0.1 * i for i in range(k)}
        return SearchResult(
            ranking=ranking,
            timings={},
            stages={"bm25": [("d0", 1.0)], "dense": [("d0", 1.0), ("d1", 0.5)]},
        )


def test_item_signals_errors():
    cfg = PipelineConfig(name="t", dataset="x")
    items = [
        {"qid": "a-hit", "type": "answerable", "gold": "d4", "question": "q", "flagged": False},
        {"qid": "a-miss", "type": "answerable", "gold": "d5", "question": "q", "flagged": False},
        {"qid": "u", "type": "unindexed", "gold": None, "question": "q", "flagged": True},
        {"qid": "t", "type": "trap", "gold": None, "question": "q", "flagged": False},
    ]
    pipe = _Pipeline()
    rows = gate_run.item_signals(pipe, _Reranker(), cfg, items)
    assert [r["error"] for r in rows] == [False, True, True, True]
    assert [r["flagged"] for r in rows] == [False, False, True, False]
    assert rows[0]["context"] == ["d0", "d1", "d2", "d3", "d4"]
    assert rows[0]["signals"]["agreement"] == pytest.approx(0.1)
    assert all(td == 10 for _, td in pipe.calls)


def test_calibrate_gate_cli(tmp_path, monkeypatch):
    calib = tmp_path / "data"
    calib.mkdir()
    lines = []
    for i in range(3):
        lines.append({"qid": f"answerable-{i}", "type": "answerable", "gold": "d1"})
    for i in range(3):
        lines.append({"qid": f"trap-{i}", "type": "trap", "gold": None})
    for it in lines:
        it.update(question="q", flagged=False, split="calib", fallback=False, jaccard=0.0)
    (calib / "calib_set.jsonl").write_text("\n".join(json.dumps(i) for i in lines), "utf-8")
    monkeypatch.setattr(arxiv, "ARXIV_DIR", calib)
    cfg_path = tmp_path / "ae.yaml"
    cfg_path.write_text(
        "question_llm: q.yaml\njudge_llm: j.yaml\ngenerators: {}\ncross_check_llm: c.yaml\n"
    )
    monkeypatch.setattr(
        gate_run,
        "build_parts",
        lambda cfg: (_Pipeline(), _Reranker(), PipelineConfig(name="t", dataset="x")),
    )
    out = tmp_path / "gate.yaml"
    result = runner.invoke(
        app,
        [
            "calibrate-gate",
            "-c",
            str(cfg_path),
            "--gate-out",
            str(out),
            "--results-dir",
            str(tmp_path / "res"),
        ],
    )
    assert result.exit_code == 0, result.output
    g = load_gate_config(out)
    report = json.loads((tmp_path / "res" / "arxiv" / "gate" / "calibration.json").read_text())
    assert g.signal == report["chosen"]
    assert len(g.calib_sha256) == 64 and report["calib_sha256"] == g.calib_sha256
    assert g.k_context == 5 and "logistic" in report


def test_item_signals_empty_retrieval_names_qid():
    class _Empty(_Pipeline):
        def run(self, *args, **kwargs):
            return SearchResult(ranking={}, timings={})

    cfg = PipelineConfig(name="t", dataset="x")
    item = {"qid": "a-none", "type": "trap", "gold": None, "question": "q", "flagged": False}
    with pytest.raises(ValueError, match="no documents for a-none"):
        gate_run.item_signals(_Empty(), _Reranker(), cfg, [item])
