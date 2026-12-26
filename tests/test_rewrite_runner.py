"""Rewrite ablation runs: result file, CLI flags, fallback count and resumability."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ragscope.cli import app
from ragscope.config import PipelineConfig
from ragscope.eval import runner
from ragscope.llm import CachedClient, FakeLLM
from ragscope.rewrite import PROMPT_VERSION

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "tiny"
LLM_YAML = "backend: ollama\nmodel: fake-model\n"
cli = CliRunner()


def _config(tmp_path, extra=""):
    path = tmp_path / "fixture.yaml"
    path.write_text(
        f"base: {(ROOT / 'configs' / 'fixture.yaml').as_posix()}\n"
        f"dataset: {FIXTURE.as_posix()}\n"
        f"results_dir: {tmp_path.as_posix()}\n"
        f"cache_dir: {(tmp_path / 'cache').as_posix()}\n" + extra
    )
    return path


def _llm_config(tmp_path):
    path = tmp_path / "llm.yaml"
    path.write_text(LLM_YAML)
    return path


def _patch_client(monkeypatch, reply):
    fake = FakeLLM(reply, model="fake-model")
    monkeypatch.setattr(
        runner, "make_client", lambda cfg, cache_dir=None: CachedClient(fake, cache_dir)
    )
    return fake


def _run(tmp_path, mode="rewrite"):
    args = ["eval-retrieval", "-c", str(_config(tmp_path))]
    args += ["--rewrite", mode, "--llm-config", str(_llm_config(tmp_path))]
    return cli.invoke(app, args)


def test_rewrite_run_writes_suffixed_file_with_rewrite_block(tmp_path, monkeypatch):
    _patch_client(monkeypatch, lambda prompt, system: "retrieval fusion")
    result = _run(tmp_path)
    assert result.exit_code == 0, result.output

    saved = json.loads((tmp_path / "tiny" / "test" / "fixture__rewrite.json").read_text())
    assert saved["rewrite"] == {
        "mode": "rewrite",
        "n_variants": 3,
        "prompt_version": PROMPT_VERSION,
        "n_fallback": 0,
        "llm": {"backend": "ollama", "model": "fake-model"},
    }
    assert set(saved["latency_ms"]) == {"rewrite", "bm25", "total"}
    assert saved["config"]["name"] == "fixture__rewrite"


def test_none_run_has_no_rewrite_block(tmp_path):
    result = cli.invoke(app, ["eval-retrieval", "-c", str(_config(tmp_path))])
    assert result.exit_code == 0, result.output
    saved = json.loads((tmp_path / "tiny" / "test" / "fixture.json").read_text())
    assert "rewrite" not in saved
    assert set(saved["latency_ms"]) == {"bm25", "total"}


def test_rewrite_needs_llm_config(tmp_path):
    result = cli.invoke(app, ["eval-retrieval", "-c", str(_config(tmp_path)), "--rewrite", "hyde"])
    assert result.exit_code == 1
    assert "--llm-config" in result.output
    assert "Traceback" not in result.output


def test_unknown_rewrite_mode_is_rejected(tmp_path):
    result = _run(tmp_path, mode="nonsense")
    assert result.exit_code == 1
    assert "multi_query" in result.output


def test_fallback_count_recorded(tmp_path, monkeypatch):
    _patch_client(
        monkeypatch, lambda prompt, system: ""
    )  # nothing parseable: every query falls back
    result = _run(tmp_path)
    assert result.exit_code == 0, result.output
    saved = json.loads((tmp_path / "tiny" / "test" / "fixture__rewrite.json").read_text())
    assert saved["rewrite"]["n_fallback"] == saved["dataset"]["n_queries"] == 10


def test_second_run_makes_no_new_llm_calls(tmp_path, monkeypatch):
    fake = _patch_client(monkeypatch, lambda prompt, system: "retrieval fusion")
    assert _run(tmp_path).exit_code == 0
    first = fake.calls
    assert first == 10
    assert _run(tmp_path).exit_code == 0
    assert fake.calls == first


def test_rewrite_mode_needs_llm_in_config():
    with pytest.raises(ValueError, match="llm"):
        PipelineConfig(name="x", dataset="d", rewrite={"mode": "hyde"})


YAML_REWRITE = """rewrite: {mode: multi_query, n_variants: 5}
llm: {backend: ollama, model: yaml-model}
"""


@pytest.mark.parametrize(
    ("extra", "args", "expected"),
    [  # expected: result name, mode, n_variants, LLM model
        (YAML_REWRITE, [], ("fixture", "multi_query", 5, "yaml-model")),
        (
            YAML_REWRITE,
            ["--rewrite", "multi_query"],
            ("fixture__multi_query_n5", "multi_query", 5, "yaml-model"),
        ),
        (YAML_REWRITE, ["--rewrite", "hyde"], ("fixture__hyde", "hyde", 5, "yaml-model")),
        (YAML_REWRITE, ["--rewrite", "none"], ("fixture__none", "none", 5, "yaml-model")),
        (YAML_REWRITE, ["--llm-config"], ("fixture", "multi_query", 5, "fake-model")),
        ("", ["--rewrite", "none"], ("fixture", "none", 3, None)),
        (
            "",
            ["--rewrite", "multi_query", "--llm-config"],
            ("fixture__multi_query", "multi_query", 3, "fake-model"),
        ),
    ],
)
def test_rewrite_options_change_only_what_they_name(tmp_path, monkeypatch, extra, args, expected):
    seen = []

    def stub(cfg):
        seen.append(cfg)
        path = tmp_path / "out.json"
        path.write_text('{"metrics": {}}')
        return path

    monkeypatch.setattr(runner, "run_config", stub)
    if args[-1:] == ["--llm-config"]:
        args = [*args, str(_llm_config(tmp_path))]
    result = cli.invoke(app, ["eval-retrieval", "-c", str(_config(tmp_path, extra)), *args])
    assert result.exit_code == 0, result.output
    cfg = seen[0]
    model = cfg.llm.model if cfg.llm else None
    assert (cfg.name, cfg.rewrite.mode, cfg.rewrite.n_variants, model) == expected
