"""The CI quality check: a fresh run is compared with the committed result."""

import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
ci_eval = runpy.run_path(str(ROOT / "scripts" / "ci_eval.py"))
BASE = {"nDCG@10": 0.6863, "R@10": 0.8187}


def test_same_metrics_pass():
    assert ci_eval["regressions"](BASE, dict(BASE), tolerance=0.005) == []


def test_drop_beyond_tolerance_is_a_regression():
    fresh = {"nDCG@10": 0.6700, "R@10": 0.8187}
    assert ci_eval["regressions"](BASE, fresh, tolerance=0.005) == ["nDCG@10"]


def test_small_drop_and_any_gain_pass():
    fresh = {"nDCG@10": 0.6823, "R@10": 0.9000}
    assert ci_eval["regressions"](BASE, fresh, tolerance=0.005) == []


def test_missing_metric_is_a_regression():
    assert ci_eval["regressions"](BASE, {"nDCG@10": 0.6863}, tolerance=0.005) == ["R@10"]


def _fixture_setup(tmp_path: Path, ndcg_shift: float) -> list[str]:
    """A BM25 config on the tiny fixture and a baseline shifted from its real metrics."""
    from ragscope.config import load_config
    from ragscope.eval.runner import run_config

    config = tmp_path / "bm25.yaml"
    fixture = (ROOT / "tests" / "fixtures" / "tiny").as_posix()
    config.write_text(
        f"name: bm25\ndataset: {fixture}\nresults_dir: {(tmp_path / 'first').as_posix()}\n",
        encoding="utf-8",
    )
    record = json.loads(run_config(load_config(config)).read_text(encoding="utf-8"))
    record["metrics"]["nDCG@10"] += ndcg_shift
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(record), encoding="utf-8")
    return ["--config", str(config), "--baseline", str(baseline), "--out", str(tmp_path / "ci")]


@pytest.mark.parametrize(("shift", "code"), [(0.0, 0), (0.1, 1)])
def test_main_exit_code_and_table(tmp_path, capsys, monkeypatch, shift, code):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert ci_eval["main"](_fixture_setup(tmp_path, shift)) == code
    assert "| nDCG@10 |" in capsys.readouterr().out
    assert "| nDCG@10 |" in summary.read_text(encoding="utf-8")
