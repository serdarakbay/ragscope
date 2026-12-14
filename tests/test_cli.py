import json
from pathlib import Path

from typer.testing import CliRunner

from ragscope.cli import app

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def _fixture_config(tmp_path: Path) -> Path:
    path = tmp_path / "fixture.yaml"
    fixture_dir = (ROOT / "tests" / "fixtures" / "tiny").as_posix()
    path.write_text(
        f"base: {(ROOT / 'configs' / 'fixture.yaml').as_posix()}\n"
        f"dataset: {fixture_dir}\n"
        f"results_dir: {tmp_path.as_posix()}\n"
    )
    return path


def test_help_lists_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ["ingest", "index", "eval-retrieval", "eval-answers", "serve"]:
        assert command in result.output


def test_eval_retrieval_writes_result(tmp_path):
    result = runner.invoke(app, ["eval-retrieval", "--config", str(_fixture_config(tmp_path))])
    assert result.exit_code == 0, result.output

    saved = json.loads((tmp_path / "tiny" / "test" / "fixture.json").read_text())
    assert saved["dataset"]["n_queries"] == 10
    assert set(saved["per_query"]["nDCG@10"]) == {f"q{i:02d}" for i in range(1, 11)}
    assert saved["metrics"]["nDCG@10"] > 0.5  # BM25 on hand-written queries with clear matches
    assert set(saved["latency_ms"]) == {"bm25", "total"}


def test_bad_config_path_fails():
    result = runner.invoke(app, ["eval-retrieval", "--config", "does/not/exist.yaml"])
    assert result.exit_code != 0


def test_later_milestone_stub_exits_1(tmp_path):
    result = runner.invoke(app, ["serve", "--config", str(_fixture_config(tmp_path))])
    assert result.exit_code == 1
    assert "not implemented" in result.output
