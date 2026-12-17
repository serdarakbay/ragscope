"""Bake-off and serving benchmark helpers, with fake clients (no server, no GPU)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from ragscope.llm import FakeLLM
from ragscope.llm.vram import PeakVRAM
from ragscope.rewrite.rewrite import rewrite_query

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = _load("llm_bench")
bakeoff = _load("llm_bakeoff")


def test_bench_metrics_from_fake_clients():
    prompts = bench.PROMPTS[:4]
    a = FakeLLM(lambda p, s: "one two three four", seconds=0.1)
    b = FakeLLM(lambda p, s: "one two" if p == prompts[0] else "one two three four", seconds=0.3)

    a_results, _ = bench.run_prompts(a, prompts, concurrency=1)
    b_results, _ = bench.run_prompts(b, prompts, concurrency=8)

    m = bench.bench_metrics(a_results, wall_seconds=2.0)
    assert m["n"] == 4
    assert m["output_tokens"] == 16
    assert m["throughput_tok_s"] == 8.0
    assert m["latency_ms"] == {"p50": pytest.approx(100.0), "p95": pytest.approx(100.0)}
    assert bench.bench_metrics(b_results, 1.0)["latency_ms"]["p95"] == pytest.approx(300.0)
    assert bench.exact_agreement([r.text for r in a_results], [r.text for r in b_results]) == 0.75
    assert len(bench.PROMPTS) == 50 and len(set(bench.PROMPTS)) == 50


def test_peak_vram_none_without_nvidia_smi(monkeypatch):
    monkeypatch.setattr("ragscope.llm.vram.shutil.which", lambda _: None)
    with PeakVRAM(interval=0.01) as vram:
        pass
    assert vram.peak_mib is None


def test_peak_vram_takes_max_of_samples(monkeypatch):
    samples = iter([100, 300, 200])
    monkeypatch.setattr("ragscope.llm.vram.shutil.which", lambda _: "nvidia-smi")
    monkeypatch.setattr(PeakVRAM, "_sample", lambda self: next(samples, None))
    vram = PeakVRAM(interval=60)  # no poll tick: one sample on enter, one on exit
    with vram:
        pass
    assert vram.peak_mib == 300


def test_bakeoff_compliance_counts():
    def reply(prompt, system):
        if "BAD" in prompt:
            return "Here are some queries:"  # preamble only -> every mode falls back
        return "1. alpha query\n2. beta query\n3. gamma query"

    llm = bakeoff.Recorder(FakeLLM(reply))
    queries = ["good one", "BAD one", "good two", "good three"]
    rewrites = [rewrite_query(llm, q, m) for m in ("rewrite", "multi_query") for q in queries]

    assert bakeoff.compliance(rewrites) == {"rewrite": 0.75, "multi_query": 0.75}
    assert len(llm.results) == 8
    assert bakeoff.tokens_per_second(llm.results) == pytest.approx(
        sum(r.output_tokens for r in llm.results) / (8 * 0.01)
    )


def test_bakeoff_empty_answers_count_against_valid_citation():
    rows = [
        {"qid": "a", "type": "answerable", "answer": "Yes [1].", "context": ["d1"],
         "cited_doc_ids": ["d1"], "invalid_citations": [], "abstained": False},
        {"qid": "b", "type": "answerable", "answer": "", "context": ["d1"],
         "cited_doc_ids": [], "invalid_citations": [], "abstained": False},
        {"qid": "c", "type": "answerable", "answer": "Not enough evidence.", "context": ["d1"],
         "cited_doc_ids": [], "invalid_citations": [], "abstained": True},
    ]  # fmt: skip
    doc = SimpleNamespace(title="T", text="Yes.")
    dataset = SimpleNamespace(docs={"d1": doc})
    judge = FakeLLM(lambda p, s: "unparseable")  # verdicts None: faithfulness unscored
    m = bakeoff.answer_metrics(rows, dataset=dataset, judge=judge, seed=0)
    assert m["n_empty"] == 1
    assert m["valid_citation_rate"] == 0.5  # 1 valid of 2 non-abstained (empty counts)


def _bench_record(backend, texts):
    return {"backend": backend, "model": "m", "by_concurrency": {}, "outputs_c1": texts}


def test_bench_combines_separate_backend_runs(tmp_path):
    bench.write_backend(tmp_path, _bench_record("ollama", ["a", "b"]))
    assert bench.combine(tmp_path) is None  # one backend: nothing to compare yet
    bench.write_backend(tmp_path, _bench_record("vllm", ["a", "c"]))
    result = bench.combine(tmp_path)
    assert [b["backend"] for b in result["backends"]] == ["ollama", "vllm"]
    assert result["exact_agreement"] == 0.5
    assert "outputs_c1" not in result["backends"][0]
