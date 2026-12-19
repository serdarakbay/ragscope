import json

import pytest
from typer.testing import CliRunner

from ragscope.cli import app
from ragscope.eval.variance import variance_summary

runner = CliRunner()


def _row(qid, text="a", abstained=False, cited=("d1",)):
    return {"qid": qid, "answer": text, "abstained": abstained, "cited_doc_ids": list(cited)}


def _runs(n_runs=3, n=4):
    return [[_row(f"q{i}") for i in range(n)] for _ in range(n_runs)]


def test_variance_identical_runs_zero():
    out = variance_summary(_runs())
    assert out["n_questions"] == 4 and out["n_runs"] == 3
    for key in ("text_changed", "abstain_flipped", "citations_changed"):
        assert out[key] == 0.0
        assert all(p[key] == 0.0 for p in out["pairs"].values())
    assert set(out["pairs"]) == {"r1-r2", "r1-r3", "r2-r3"}


def test_variance_one_flip():
    runs = _runs()
    runs[1][2] = _row("q2", abstained=True)
    out = variance_summary(runs)
    assert out["abstain_flipped"] == 1 / 4
    assert out["text_changed"] == 0.0
    assert out["pairs"]["r1-r2"]["abstain_flipped"] == 1 / 4
    assert out["pairs"]["r1-r3"]["abstain_flipped"] == 0.0
    assert out["pairs"]["r2-r3"]["abstain_flipped"] == 1 / 4


def test_variance_citations_order_insensitive_and_text_exact():
    runs = _runs(2, 2)
    runs[1][0] = _row("q0", cited=("d1",))
    runs[0][1] = _row("q1", cited=("d2", "d1"))
    runs[1][1] = _row("q1", text="a ", cited=("d1", "d2"))
    out = variance_summary(runs)
    assert out["citations_changed"] == 0.0
    assert out["text_changed"] == 1 / 2


def test_variance_matches_rows_by_qid():
    a = [_row("q0"), _row("q1", text="x")]
    b = [_row("q1", text="x"), _row("q0")]
    assert variance_summary([a, b])["text_changed"] == 0.0


def test_variance_different_qids_raise():
    with pytest.raises(ValueError, match="same qids"):
        variance_summary([[_row("q0")], [_row("q1")]])


def test_variance_repeats_length_must_match():
    with pytest.raises(ValueError, match="repeat numbers"):
        variance_summary(_runs(2, 1), [1, 2, 3])


def test_variance_duplicate_qid_in_a_run_raises():
    with pytest.raises(ValueError, match="duplicate qid q0"):
        variance_summary([[_row("q0"), _row("q0", text="b")], [_row("q0")]])


def _cfg(tmp_path):
    path = tmp_path / "ae.yaml"
    path.write_text(
        "question_llm: q.yaml\njudge_llm: j.yaml\ngenerators: {local: l.yaml}\n"
        "cross_check_llm: c.yaml\n"
    )
    return path


def _write(res, name, rows):
    d = res / "arxiv" / "answers"
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps({"per_question": rows}), "utf-8")


def test_cli_variance_writes_summary(tmp_path):
    res = tmp_path / "res"
    _write(res, "local__test__r10__c1.json", [_row("q0", abstained=True)])
    _write(res, "local__test__r2__c1.json", [_row("q0")])
    _write(res, "local__test__r3__c4.json", [_row("q0", text="zzz")])  # other workers
    result = runner.invoke(
        app,
        [
            "variance",
            "-c",
            str(_cfg(tmp_path)),
            "--generator",
            "local",
            "--workers",
            "1",
            "--results-dir",
            str(res),
        ],
    )
    assert result.exit_code == 0, result.output
    out = json.loads((res / "arxiv" / "variance" / "local__c1.json").read_text())
    assert out["n_runs"] == 2 and set(out["pairs"]) == {"r2-r10"}
    assert out["abstain_flipped"] == 1.0


def test_cli_variance_needs_two_files(tmp_path):
    res = tmp_path / "res"
    _write(res, "local__test__r1__c1.json", [_row("q0")])
    result = runner.invoke(
        app,
        ["variance", "-c", str(_cfg(tmp_path)), "--generator", "local", "--results-dir", str(res)],
    )
    assert result.exit_code == 1
    assert "at least 2" in result.output


def _invoke_against(tmp_path, res, a="1", b="8"):
    args = ["variance", "-c", str(_cfg(tmp_path)), "--generator", "local"]
    return runner.invoke(app, [*args, "--workers", a, "--against", b, "--results-dir", str(res)])


def test_cli_variance_against_pairs_matched_repeats(tmp_path):
    res = tmp_path / "res"
    _write(res, "local__test__r1__c1.json", [_row("q0"), _row("q1")])
    _write(res, "local__test__r2__c1.json", [_row("q0"), _row("q1")])
    _write(res, "local__test__r3__c1.json", [_row("q0"), _row("q1")])  # no c8 partner
    _write(res, "local__test__r1__c8.json", [_row("q0", text="b"), _row("q1")])
    _write(res, "local__test__r2__c8.json", [_row("q0"), _row("q1", abstained=True)])
    result = _invoke_against(tmp_path, res)
    assert result.exit_code == 0, result.output
    out = json.loads((res / "arxiv" / "variance" / "local__c1_vs_c8.json").read_text())
    assert out["workers"] == [1, 8] and out["repeats"] == [1, 2]
    assert set(out["pairs"]) == {"r1c1-r1c8", "r2c1-r2c8"}
    assert out["pairs"]["r1c1-r1c8"]["text_changed"] == 0.5
    assert out["pairs"]["r2c1-r2c8"]["abstain_flipped"] == 0.5
    assert out["text_changed"] == 0.25 and out["abstain_flipped"] == 0.25  # mean over pairs
    assert out["n_pairs"] == 2 and out["n_questions"] == 2


def test_cli_variance_against_needs_a_matched_repeat(tmp_path):
    res = tmp_path / "res"
    _write(res, "local__test__r1__c1.json", [_row("q0")])
    _write(res, "local__test__r2__c8.json", [_row("q0")])
    result = _invoke_against(tmp_path, res)
    assert result.exit_code == 1 and "no repeat number" in result.output
