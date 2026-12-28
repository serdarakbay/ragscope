import json
import re
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ragscope import __version__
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


def test_version_flag():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"ragscope {__version__}"


def test_eval_retrieval_writes_result(tmp_path):
    result = runner.invoke(app, ["eval-retrieval", "--config", str(_fixture_config(tmp_path))])
    assert result.exit_code == 0, result.output

    saved = json.loads((tmp_path / "tiny" / "test" / "fixture.json").read_text())
    assert saved["dataset"]["n_queries"] == 10
    assert set(saved["per_query"]["nDCG@10"]) == {f"q{i:02d}" for i in range(1, 11)}
    assert saved["metrics"]["nDCG@10"] > 0.5  # BM25 on hand-written queries with clear matches
    assert set(saved["latency_ms"]) == {"bm25", "total"}


def test_eval_without_qrels_records_latency_only(tmp_path):
    src = ROOT / "tests" / "fixtures" / "tiny"
    data = tmp_path / "noqrels"
    data.mkdir()
    for name in ["corpus.jsonl", "queries.jsonl"]:
        shutil.copy(src / name, data / name)
    (data / "qrels.tsv").write_text("query-id\tcorpus-id\tscore\n")
    cfg = tmp_path / "noqrels.yaml"
    cfg.write_text(
        f"base: {(ROOT / 'configs' / 'fixture.yaml').as_posix()}\n"
        f"dataset: {data.as_posix()}\n"
        f"results_dir: {tmp_path.as_posix()}\n"
    )
    result = runner.invoke(app, ["eval-retrieval", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert re.search(r"latency total p50=\d+\.\d{2}ms p95=\d+\.\d{2}ms", result.output)

    saved = json.loads((tmp_path / "noqrels" / "test" / "fixture.json").read_text())
    assert "metrics" not in saved and "per_query" not in saved
    assert saved["dataset"]["n_queries"] == 10
    assert set(saved["latency_ms"]) == {"bm25", "total"}


def test_bad_config_path_fails():
    result = runner.invoke(app, ["eval-retrieval", "--config", "does/not/exist.yaml"])
    assert result.exit_code != 0


def test_serve_help_lists_options():
    result = runner.invoke(app, ["serve", "--help"])
    assert result.exit_code == 0
    # On CI (GITHUB_ACTIONS set) Typer forces colour; the escape codes split "-" from "-config".
    text = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    for option in ["--config", "--host", "--port"]:
        assert option in text


def test_serve_wires_pipeline_app_and_uvicorn(tmp_path, monkeypatch):
    import uvicorn

    import ragscope.api.app
    import ragscope.data.beir
    import ragscope.pipeline

    calls = {}

    class StubPipeline:
        def __init__(self, cfg, ds, *, preload_all=False, read_only=False, also=()):
            assert read_only  # serving must never rebuild a collection
            calls["pipeline"] = (self, cfg, ds, preload_all)
            calls["also"] = list(also)

        def warm_up(self):
            calls["order"] = ["warm_up"]

    def stub_create_app(pipeline, defaults, **llm):
        calls["create_app"] = (pipeline, defaults)
        calls["llm"] = llm
        return "app"

    monkeypatch.setattr(ragscope.data.beir, "load_dataset", lambda name, split: ("ds", name))
    monkeypatch.setattr(ragscope.pipeline, "Pipeline", StubPipeline)
    monkeypatch.setattr(ragscope.api.app, "create_app", stub_create_app)
    monkeypatch.setattr(
        uvicorn,
        "run",
        lambda app, host, port: calls.update(run=(app, host, port), order=[*calls["order"], "run"]),
    )

    cfg_path = _fixture_config(tmp_path)
    gen = tmp_path / "gen.yaml"
    gen.write_text("backend: ollama\nmodel: m1\n", encoding="utf-8")
    result = runner.invoke(
        app,
        ["serve", "-c", str(cfg_path), "--host", "0.0.0.0", "--port", "9001"]
        + ["--llm-config", str(gen), "--generator-config", str(gen)]
        + ["--generator-config", str(tmp_path / "missing.yaml")]  # a missing file is skipped
        + ["--gate-config", str(tmp_path / "no_gate.yaml")]  # the repo's own gate needs a model
        + ["--also", "a/b"],
    )
    assert calls["also"] == ["a/b"]
    assert result.exit_code == 0, result.output
    assert calls["llm"]["rewrite_config"].model == "m1"
    assert list(calls["llm"]["llm_configs"]) == ["ollama:m1"]

    pipeline, cfg, ds, preload_all = calls["pipeline"]
    assert preload_all is True and ds == ("ds", cfg.dataset) and cfg.name == "fixture"
    assert calls["create_app"] == (pipeline, cfg)
    assert calls["run"] == ("app", "0.0.0.0", 9001)
    assert calls["order"] == ["warm_up", "run"]  # warm-up happens before the server starts


def test_serve_margin_gate_loads_no_cross_encoder(tmp_path, monkeypatch):
    import uvicorn

    import ragscope.api.app
    import ragscope.data.beir
    import ragscope.pipeline
    import ragscope.rerank.cross_encoder

    calls = {}

    class StubPipeline:
        rerankers = {}

        def __init__(self, cfg, ds, *, preload_all=False, read_only=False, also=()):
            assert read_only  # serving must never rebuild a collection
            pass

        def warm_up(self):
            pass

    def no_cross_encoder(*args, **kwargs):
        raise AssertionError("a margin gate must not load the cross-encoder")

    monkeypatch.setattr(ragscope.data.beir, "load_dataset", lambda name, split: "ds")
    monkeypatch.setattr(ragscope.pipeline, "Pipeline", StubPipeline)
    monkeypatch.setattr(ragscope.rerank.cross_encoder, "CrossEncoderReranker", no_cross_encoder)
    monkeypatch.setattr(
        ragscope.api.app, "create_app", lambda pipeline, defaults, **kw: calls.update(kw)
    )
    monkeypatch.setattr(uvicorn, "run", lambda app, host, port: None)
    gate = tmp_path / "gate.yaml"
    gate.write_text(
        "signal: margin\nthreshold: 0.1\ntarget_met: true\ncalib_sha256: x\n", encoding="utf-8"
    )
    args = ["serve", "-c", str(_fixture_config(tmp_path)), "--gate-config", str(gate)]
    result = runner.invoke(app, [*args, "--generator-config", str(tmp_path / "none.yaml")])
    assert result.exit_code == 0, result.output
    assert calls["gate_config"].signal == "margin"  # nothing was scored, so nothing loaded


def test_serve_no_all_models_disables_unloaded_gate_scorer(tmp_path, monkeypatch):
    import uvicorn

    import ragscope.api.app
    import ragscope.data.beir
    import ragscope.pipeline

    calls = {}

    class StubPipeline:
        rerankers = {}

        def __init__(self, cfg, ds, *, preload_all=False, read_only=False, also=()):
            pass

        def warm_up(self):
            pass

    monkeypatch.setattr(ragscope.data.beir, "load_dataset", lambda name, split: "ds")
    monkeypatch.setattr(ragscope.pipeline, "Pipeline", StubPipeline)
    monkeypatch.setattr(
        ragscope.api.app, "create_app", lambda pipeline, defaults, **kw: calls.update(kw)
    )
    monkeypatch.setattr(uvicorn, "run", lambda app, host, port: None)
    gate = tmp_path / "gate.yaml"
    gate.write_text(
        "signal: logistic\nthreshold: 0.5\ntarget_met: false\ncalib_sha256: x\n", encoding="utf-8"
    )
    args = [
        "serve",
        "-c",
        str(_fixture_config(tmp_path)),
        "--gate-config",
        str(gate),
        "--no-all-models",
        "--generator-config",
        str(tmp_path / "none.yaml"),
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert calls["gate_scorer"] is None


def test_index_saves_times_and_keeps_them_on_reuse(tmp_path):
    cfg = _fixture_config(tmp_path)
    cfg.write_text(
        cfg.read_text() + f"cache_dir: {tmp_path.as_posix()}\nretrieval:\n  bm25_cache: true\n"
    )
    record = tmp_path / "tiny" / "index" / "fixture.json"

    assert runner.invoke(app, ["index", "--config", str(cfg)]).exit_code == 0
    built = json.loads(record.read_text())["index_seconds"]["bm25_index"]
    assert built is not None  # measured while building

    result = runner.invoke(app, ["index", "--config", str(cfg)])  # now a cache hit
    assert result.exit_code == 0
    assert json.loads(record.read_text())["index_seconds"]["bm25_index"] == built


def test_latency_stage_missing_in_some_queries():
    # multi_query falls back to the original query for some queries: no rewrite_fusion there.
    from ragscope.eval.runner import _latency_ms

    per_query = [
        {"bm25": 0.001, "rewrite_fusion": 0.002, "total": 0.003},
        {"bm25": 0.003, "total": 0.003},
        {"bm25": 0.002, "rewrite_fusion": 0.004, "total": 0.006},
    ]
    out = _latency_ms(per_query)
    assert out["rewrite_fusion"]["p50"] == pytest.approx(3.0) and out["rewrite_fusion"]["n"] == 2
    assert out["bm25"]["p50"] == pytest.approx(2.0) and "n" not in out["bm25"]


def _qdrant_errors():
    from qdrant_client.common.client_exceptions import ResourceExhaustedResponse
    from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

    from ragscope.retrieve.dense import CollectionFailed

    return [
        ResponseHandlingException(OSError("connection refused")),
        UnexpectedResponse(403, "Forbidden", b"no access", None),
        ResourceExhaustedResponse("rate limited", retry_after_s=1),
        CollectionFailed("collection is red"),
        TimeoutError("not indexed after 1800 s"),
    ]


@pytest.mark.parametrize("error", _qdrant_errors(), ids=lambda e: type(e).__name__)
def test_serve_reports_a_qdrant_error_without_a_traceback(tmp_path, monkeypatch, error):
    import ragscope.pipeline

    def broken(*args, **kwargs):
        raise error

    monkeypatch.setattr(ragscope.pipeline, "Pipeline", broken)
    result = runner.invoke(app, ["serve", "-c", str(_fixture_config(tmp_path))])
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
    assert "serve failed: Qdrant at " in result.output
