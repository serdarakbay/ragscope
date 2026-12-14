from pathlib import Path

from typer.testing import CliRunner

from ragscope.cli import app

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def test_help_lists_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ["ingest", "index", "eval-retrieval", "eval-answers", "serve"]:
        assert command in result.output


def test_eval_retrieval_validates_config():
    ok = runner.invoke(app, ["eval-retrieval", "--config", str(ROOT / "configs" / "fixture.yaml")])
    assert ok.exit_code == 1
    assert "not implemented" in ok.output

    bad = runner.invoke(app, ["eval-retrieval", "--config", "does/not/exist.yaml"])
    assert bad.exit_code != 0
    assert "not implemented" not in bad.output
