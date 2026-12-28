"""The M2 arXiv section of the report, built from a fake results tree."""

import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "make_report", Path(__file__).resolve().parents[1] / "scripts" / "make_report.py"
)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)

STAGES = {"bm25": {"p50": 4.0, "p95": 6.0}, "total": {"p50": 5.5, "p95": 9.0}}


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def fake_results(tmp_path: Path) -> Path:
    arxiv = tmp_path / "arxiv"
    write(
        arxiv / "ingest.json",
        {
            "n_scanned": 3000,
            "n_matched": 1200,
            "n_kept": 1000,
            "date_min": "2020-01-01",
            "date_max": "2024-05-06",
            "n_queries": 200,
        },
    )
    write(arxiv / "index" / "bm25.json", {"index_seconds": {"bm25_index": 12.5}})
    write(
        arxiv / "index" / "hybrid_rrf.json",
        {
            "index_seconds": {
                "bm25_index": None,
                "corpus_encode": 100.0,
                "qdrant_upload": 30.0,
            }
        },
    )
    write(arxiv / "test" / "hybrid_rrf.json", {"latency_ms": STAGES})
    write(arxiv / "test" / "bm25.json", {"latency_ms": STAGES})
    return tmp_path


def test_missing_arxiv_folder_gives_no_section(tmp_path):
    assert report.arxiv_section(tmp_path) == []


def test_section_tables(tmp_path):
    text = "\n".join(report.arxiv_section(fake_results(tmp_path)))
    assert "# M2 — arXiv demo corpus" in text
    assert "| Papers kept | 1000 |" in text
    assert "| Date range (v1) | 2020-01-01 to 2024-05-06 |" in text
    assert "| bm25 | 12.5 | – | – |" in text
    assert "| bm25 | 4.0 / 6.0 | – | – | – | – | 5.5 / 9.0 |" in text


def test_null_stage_is_cached(tmp_path):
    text = "\n".join(report.arxiv_section(fake_results(tmp_path)))
    assert "| hybrid_rrf | cached | 100.0 | 30.0 |" in text


def test_configs_follow_config_order(tmp_path):
    root = fake_results(tmp_path)
    for name in ("hybrid_rrf", "bm25"):  # written out of order on purpose
        write(root / "arxiv" / "index" / f"{name}.json", {"index_seconds": {}})
    index_rows = [
        line.split(" |")[0]
        for line in report.arxiv_section(root)
        if line.startswith(("| bm25 | ", "| hybrid_rrf | ")) and " / " not in line
    ]
    assert index_rows == ["| bm25", "| hybrid_rrf"]


def test_missing_ingest_skips_corpus_table(tmp_path):
    write(tmp_path / "arxiv" / "test" / "bm25.json", {"latency_ms": STAGES})
    text = "\n".join(report.arxiv_section(tmp_path))
    assert "Papers kept" not in text and "| bm25 | 4.0 / 6.0" in text


def test_cold_pass_table_only_when_present(tmp_path):
    root = fake_results(tmp_path)
    assert "cold" not in "\n".join(report.arxiv_section(root))
    cold = {"latency_ms": {"total": {"p50": 7.0, "p95": 8.0}}}
    write(root / "arxiv" / "cold" / "bm25.json", cold)
    text = "\n".join(report.arxiv_section(root))
    assert "cold Qdrant/OS cache" in text and "| bm25 | – | – | – | – | – | 7.0 / 8.0 |" in text


# --- M3 rewrite ablation section ---

ALL_CONFIGS = [
    "bm25",
    "dense_bge-small",
    "dense_e5-base",
    "dense_bge-base",
    "hybrid_rrf",
    "hybrid_weighted",
    "hybrid_rrf_rerank_minilm-l6",
    "hybrid_rrf_rerank_bge-reranker-base",
]
PRIMARY_CONFIGS = ["bm25", "dense_bge-base", "hybrid_weighted"]
MODES = ["rewrite", "multi_query", "hyde"]


def run_file(scores: dict[str, float], rewrite: dict | None = None) -> dict:
    data = {
        "per_query": {"nDCG@10": scores},
        "latency_ms": {"total": {"p50": 5.0, "p95": 9.0}},
    }
    if rewrite:
        data["latency_ms"]["rewrite"] = {"p50": 120.0, "p95": 300.0}
        data["rewrite"] = {"mode": rewrite["mode"], "n_fallback": 2}
    return data


def rewrite_tree(tmp_path: Path, configs: list[str]) -> Path:
    folder = tmp_path / "scifact" / "test"
    qids = [f"q{i}" for i in range(30)]
    for i, cfg in enumerate(configs):
        base = {q: 0.3 + 0.01 * ((j * 7 + i) % 9) for j, q in enumerate(qids)}
        write(folder / f"{cfg}.json", run_file(base))
        for k, mode in enumerate(MODES):
            shift = 0.02 * (k + 1) * (i % 3)  # a different effect per run, so p-values differ
            better = {
                q: min(1.0, v + shift + 0.01 * (j % 4)) for j, (q, v) in enumerate(base.items())
            }
            write(folder / f"{cfg}__{mode}.json", run_file(better, {"mode": mode}))
    return tmp_path


def test_primary_holm_over_nine(tmp_path):
    root = rewrite_tree(tmp_path, ALL_CONFIGS)
    text = "\n".join(report.rewrite_section("scifact", root))
    primary = text.split("Exploratory")[0]
    assert "Holm over 9 comparisons" in primary
    rows = [
        line
        for line in primary.splitlines()
        if line.split("|")[1:2] and line.split("|")[1].strip() in PRIMARY_CONFIGS
    ]
    assert len(rows) == 9
    ps = [report.fmt_p(p) for p in report.holm(raw_p(root, PRIMARY_CONFIGS))]
    assert [line.split("|")[-2].strip() for line in rows] == ps


def raw_p(root: Path, configs: list[str]) -> list[float]:
    folder = root / "scifact" / "test"
    out = []
    for cfg in ALL_CONFIGS:
        if cfg not in configs:
            continue
        base = json.loads((folder / f"{cfg}.json").read_text())["per_query"]["nDCG@10"]
        for mode in MODES:
            run = json.loads((folder / f"{cfg}__{mode}.json").read_text())["per_query"]["nDCG@10"]
            qids = sorted(base)
            out.append(
                report.paired_randomization_test(
                    [run[q] for q in qids], [base[q] for q in qids], report.N_RESAMPLES, report.SEED
                )
            )
    return out


def test_exploratory_holm_over_twenty_four(tmp_path):
    root = rewrite_tree(tmp_path, ALL_CONFIGS)
    text = "\n".join(report.rewrite_section("scifact", root))
    assert "Holm over all 24 comparisons" in text
    explo = text.split("Exploratory")[1].split("`*`")[0]
    rows = [line for line in explo.splitlines() if line.startswith("| ") and "__" not in line]
    rows = [r for r in rows if r.split("|")[1].strip() in ALL_CONFIGS]
    assert len(rows) == 15
    adjusted = report.holm(raw_p(root, ALL_CONFIGS))  # config-major order, 3 modes each
    expected = [
        report.fmt_p(p)
        for cfg_i, cfg in enumerate(ALL_CONFIGS)
        if cfg not in PRIMARY_CONFIGS
        for p in adjusted[cfg_i * 3 : cfg_i * 3 + 3]
    ]
    assert [r.split("|")[-2].strip() for r in rows] == expected


def test_rewrite_latency_marked_as_generated_concurrently(tmp_path):
    text = "\n".join(report.rewrite_section("scifact", rewrite_tree(tmp_path, ALL_CONFIGS)))
    assert "Rewrite p50 / p95 (ms, as generated)" in text
    assert "concurrency-8 latencies" in text and "cache-read" not in text


def test_no_rewrite_results_no_section(tmp_path):
    folder = tmp_path / "scifact" / "test"
    write(folder / "bm25.json", run_file({"q1": 0.5}))
    assert report.rewrite_section("scifact", tmp_path) == []
    assert report.rewrite_section("fiqa", tmp_path) == []


def test_m1_sections_unchanged(tmp_path, monkeypatch):
    plain = rewrite_tree(tmp_path / "a", ["bm25", "hybrid_rrf"])
    for p in (plain / "scifact" / "test").glob("*__*.json"):
        p.unlink()
    with_rewrite = rewrite_tree(tmp_path / "b", ["bm25", "hybrid_rrf"])
    monkeypatch.setattr(report, "RESULTS", plain)
    before = report.load("scifact", "test")
    monkeypatch.setattr(report, "RESULTS", with_rewrite)
    after = report.load("scifact", "test")
    assert list(after) == list(before) == ["bm25", "hybrid_rrf"]
    assert report.compare(after) == report.compare(before)


# --- M3 answer evaluation & LLM benchmarks section ---


def fake_answers_tree(tmp_path: Path, *, with_cross_check: bool = True) -> Path:
    arxiv = tmp_path / "arxiv"
    write(
        arxiv / "answer_set_stats.json",
        {
            "n_items": 300,
            "by_type": {"answerable": 240, "trap": 20, "unindexed": 40},
            "by_split": {"dev": 50, "test": 250},
            "jaccard": {"min": 0.05, "p25": 0.14, "median": 0.21, "p75": 0.29, "max": 0.52},
            "flagged": 3,
            "fallbacks": 1,
            "prompt_version": "m3-v1",
            "question_model": "gemma-4-31b-it",
            "judge_model": "gemma-4-31b-it",
        },
    )
    for name, backend, model, hit, prec, rec, p50 in (
        ("local", "ollama", "qwen3.5:4b", 0.85, 0.82, 0.76, 410.0),
        ("gemini", "gemini", "gemini-3.5-flash-lite", 0.85, 0.90, 0.83, 620.0),
    ):
        write(
            arxiv / "answers" / f"{name}__test.json",
            {
                "generator": {"name": name, "backend": backend, "model": model},
                "prompt_version": "m3-v1",
                "split": "test",
                "max_jaccard": 0.45,
                "k_context": 5,
                "n_excluded_fallback": 1,
                "metrics": {
                    "hit_rate": hit,
                    "citation_precision": prec,
                    "citation_recall": rec,
                    "abstention_rate": {
                        "answerable": 0.05,
                        "trap": 0.55,
                        "unindexed": 0.80,
                        "unindexed_flagged": 0.30,
                    },
                    "uncited_rate": 0.02,
                    "latency_ms": {
                        "generation": {"p50": p50, "p95": p50 * 2},
                        "total": {"p50": p50 + 25.0, "p95": p50 * 2 + 40.0},
                    },
                },
                "per_question": [],
            },
        )
    local_scores = [1.0, 0.5, 0.5, 1.0, 0.0, 0.5]
    gemini_scores = [1.0, 1.0, 0.5, 1.0, 0.5, 1.0]
    for name, backend, model, scores, nli_kappa in (
        ("local", "ollama", "qwen3.5:4b", local_scores, 0.58),
        ("gemini", "gemini", "gemini-3.5-flash-lite", gemini_scores, 0.64),
    ):
        mean, lo, hi = report.paired_bootstrap_ci(
            scores, [0.0] * len(scores), report.N_RESAMPLES, report.SEED
        )
        write(
            arxiv / "answers" / f"{name}__test__faithfulness.json",
            {
                "generator": {"name": name, "backend": backend, "model": model},
                "judge": {"backend": "gemini", "model": "gemma-4-31b-it"},
                "prompt_version": "m3-v1",
                "split": "test",
                "nli_model": "cross-encoder/nli-deberta-v3-small",
                "nli_threshold": 0.5,
                "n_answers": len(scores),
                "n_excluded": 2,
                "n_claims": 14,
                "n_fallback_answers": 1,
                "n_unparseable": 0,
                "faithfulness": {
                    "all": {"mean": mean, "ci_low": lo, "ci_high": hi, "n": len(scores)}
                },
                "judge_nli_agreement": {
                    "kappa": nli_kappa,
                    "ci_low": nli_kappa - 0.10,
                    "ci_high": nli_kappa + 0.10,
                    "n": 14,
                    "prevalence": {"judge": 0.79, "nli": 0.71},
                },
                "per_answer": [
                    {
                        "qid": f"answerable-{i}",
                        "type": "answerable",
                        "fallback": False,
                        "n_claims": 2,
                        "n_unparseable": 0,
                        "faithfulness": s,
                    }
                    for i, s in enumerate(scores)
                ],
                "claims": [],
            },
        )
    if with_cross_check:
        write(
            arxiv / "cross_check.json",
            {
                "judge_model": "gemma-4-31b-it",
                "cross_check_model": "gemini-3.8-flash",
                "prompt_version": "m3-v1",
                "n_sampled": 100,
                "n_judged": 100,
                "n_unparseable": 0,
                "stopped_at_budget": False,
                "tokens_spent_this_run": 41200,
                "tokens_used_total": 41200,
                "budget_tokens": 200000,
                "agreement": {
                    "n": 100,
                    "strata": {
                        "hard": {
                            "population": 20,
                            "n": 20,
                            "disagree": 6,
                            "ci_low": 0.119,
                            "ci_high": 0.543,
                        },
                        "easy": {
                            "population": 900,
                            "n": 80,
                            "disagree": 0,
                            "ci_low": 0.0,
                            "ci_high": 0.1,
                        },
                    },
                    "agreement": 0.9935,
                    "kappa": 0.79,
                    "b_no_when_a_yes": 0.0,
                    "b_yes_when_a_no": 0.3,
                },
                "items": [],
            },
        )
    write(
        tmp_path / "llm" / "bakeoff.json",
        {
            "seed": 42,
            "candidates": [
                {
                    "config": "configs/llm/candidates/qwen3.5-4b.yaml",
                    "backend": "ollama",
                    "model": "qwen3.5:4b",
                    "compliance": {"rewrite": 1.0, "multi_query": 0.9667, "hyde": 1.0},
                    "answers": {
                        "n": 30,
                        "valid_citation_rate": 0.92,
                        "abstention_rate": {"answerable": 0.04, "trap": 0.50, "unindexed": 0.75},
                        "faithfulness": 0.89,
                        "n_scored": 24,
                    },
                    "tokens_per_s": 48.5,
                    "n_cached": 0,
                    "peak_vram_mib": 5120,
                }
            ],
        },
    )
    write(
        tmp_path / "llm" / "serving_bench.json",
        {
            "n_prompts": 50,
            "concurrency": [1, 8],
            "backends": [
                {
                    "config": "configs/llm/ollama.yaml",
                    "backend": "ollama",
                    "model": "qwen3.5:4b",
                    "by_concurrency": {
                        "1": {
                            "n": 50,
                            "wall_seconds": 42.0,
                            "output_tokens": 2100,
                            "throughput_tok_s": 50.0,
                            "latency_ms": {"p50": 810.0, "p95": 1090.0},
                            "peak_vram_mib": 4900,
                        },
                        "8": {
                            "n": 50,
                            "wall_seconds": 35.0,
                            "output_tokens": 2100,
                            "throughput_tok_s": 60.0,
                            "latency_ms": {"p50": 3900.0, "p95": 5200.0},
                            "peak_vram_mib": 5300,
                        },
                    },
                },
                {
                    "config": "configs/llm/vllm.yaml",
                    "backend": "vllm",
                    "model": "Qwen/Qwen3.5-4B-AWQ",
                    "by_concurrency": {
                        "1": {
                            "n": 50,
                            "wall_seconds": 30.0,
                            "output_tokens": 2100,
                            "throughput_tok_s": 70.0,
                            "latency_ms": {"p50": 580.0, "p95": 760.0},
                            "peak_vram_mib": 6100,
                        },
                        "8": {
                            "n": 50,
                            "wall_seconds": 9.5,
                            "output_tokens": 2100,
                            "throughput_tok_s": 221.05,
                            "latency_ms": {"p50": 1450.0, "p95": 1890.0},
                            "peak_vram_mib": 6400,
                        },
                    },
                },
            ],
            "exact_agreement": 0.94,
        },
    )
    return tmp_path


def test_empty_tree_gives_no_answers_section(tmp_path):
    assert report.answers_section(tmp_path) == []


def test_faithfulness_hidden_without_kappa(tmp_path):
    root = fake_answers_tree(tmp_path, with_cross_check=False)
    text = "\n".join(report.answers_section(root))
    assert "qwen3.5:4b" in text and "gemini-3.5-flash-lite" in text
    assert "0.8200" in text and "0.9000" in text  # citation precision still reported
    assert "faithfulness" not in text.lower()


def test_answers_section_full_tables(tmp_path):
    root = fake_answers_tree(tmp_path, with_cross_check=True)
    text = "\n".join(report.answers_section(root))
    # Answer set stats
    assert "| Total items | 300 |" in text
    assert "0.0500 / 0.1400 / 0.2100 / 0.2900 / 0.5200" in text
    # Cited answers table (local vs Gemini)
    assert "| local | ollama:qwen3.5:4b | 0.8500 | 0.8200 | 0.7600 |" in text
    assert "| 0.0500 / 0.8000 / 0.5500 / 0.3000 |" in text
    assert "| gemini | gemini:gemini-3.5-flash-lite | 0.8500 | 0.9000 | 0.8300 |" in text
    assert "limit of 15 requests per minute" in text
    # Faithfulness + paired bootstrap CI (local vs gemini)
    delta, lo, hi = report.paired_bootstrap_ci(
        [1.0, 0.5, 0.5, 1.0, 0.0, 0.5],
        [1.0, 1.0, 0.5, 1.0, 0.5, 1.0],
        report.N_RESAMPLES,
        report.SEED,
    )
    assert f"{delta:+.4f}" in text and f"[{lo:+.4f}, {hi:+.4f}]" in text
    # Judge agreement (NLI agreement, weighted cross-check agreement)
    assert "| judge vs NLI (local) | 0.5800 |" in text
    assert "| judge vs gemini-3.8-flash | 0.9935 | 0.0000 | 0.3000 | 0.7900 |" in text
    # Bake-off & serving benchmark tables
    assert (
        "| qwen3.5:4b | ollama | 1.0000 | 0.9667 | 1.0000 | 0.9200 | 0.8900 | 48.5 | 5120 |" in text
    )
    assert "| vllm | Qwen/Qwen3.5-4B-AWQ | 8 | 221.05 | 1450.0 / 1890.0 | 6400 |" in text
    assert "the same text on 94% of the" in text


# --- M4 evidence gate and variance section ---


def gate_tree(tmp_path: Path, *, target_met: bool = True) -> Path:
    gate_dir = tmp_path / "arxiv" / "gate"
    cand = {
        "aurc": 0.1234,
        "aurc_kind": "in_sample",
        "threshold": 0.5,
        "target_met": target_met,
        "coverage": 0.6,
        "risk": 0.0987,
    }
    write(
        gate_dir / "calibration.json",
        {
            "candidates": {
                "margin": cand,
                "logistic": {**cand, "aurc": 0.2222, "aurc_kind": "cv", "threshold": 0.7},
            },
            "chosen": "margin",
            "target_risk": 0.1,
            "calib_sha256": "abc123deadbeef",
            "n_by_type": {"answerable": 80, "unindexed": 30, "trap": 20},
            "n_fit": 130,
            "n_flagged_excluded": 4,
        },
    )
    curve = {"aurc": 0.3333, "coverage": [0.5, 1.0], "risk": [0.1, 0.4]}
    sysrow = {
        "n": 50,
        "n_answered": 30,
        "coverage": 0.6,
        "risk": 0.0987,
        "correct_abstention_rate": {"unindexed": 0.71, "trap": 0.62, "unindexed_flagged": 0.5},
        "false_abstention_rate": 0.15,
        "faithfulness": 0.8765,
        "n_faith": 21,
        "citation_precision": 0.7654,
        "n_cited": 27,
    }
    write(
        gate_dir / "test__local.json",
        {
            "n_scored": 50,
            "n_flagged": 3,
            "gate": {"signal": "margin", "threshold": 0.5},
            "chosen": "margin",
            "curves": {"margin": curve, "logistic": {**curve, "aurc": 0.4444}},
            "systems": {
                "model_only": {**sysrow, "coverage": 0.9, "risk": 0.3},
                "gate_only": sysrow,
                "gate_then_model": {**sysrow, "risk": 0.0555},
            },
            "paired_error_diff_vs_model_only": {
                "n_resamples": 10000,
                "seed": 42,
                "gate_only": {"mean_diff": -0.1111, "ci_low": -0.2222, "ci_high": -0.0333},
                "gate_then_model": {"mean_diff": -0.1500, "ci_low": -0.2500, "ci_high": -0.0500},
            },
        },
    )
    write(
        tmp_path / "arxiv" / "variance" / "local__c1.json",
        {
            "generator": "local",
            "workers": 1,
            "n_questions": 50,
            "n_runs": 3,
            "text_changed": 0.1234,
            "abstain_flipped": 0.0456,
            "citations_changed": 0.0789,
            "pairs": {},
        },
    )
    write(
        tmp_path / "arxiv" / "variance" / "local__c1_vs_c8.json",
        {
            "generator": "local",
            "workers": [1, 8],
            "repeats": [1, 2, 3],
            "n_pairs": 3,
            "n_questions": 50,
            "text_changed": 0.2222,
            "abstain_flipped": 0.0333,
            "citations_changed": 0.0444,
            "pairs": {},
        },
    )
    return tmp_path


def test_gate_section_absent_without_files(tmp_path):
    assert report.gate_section(tmp_path) == []
    (tmp_path / "arxiv" / "gate").mkdir(parents=True)
    assert report.gate_section(tmp_path) == []
    assert report.risk_coverage_figure(tmp_path, tmp_path / "rc.png") is None
    assert not (tmp_path / "rc.png").exists()


def test_gate_section_tables(tmp_path):
    root = gate_tree(tmp_path / "r")
    text = "\n".join(report.gate_section(root))
    assert "calib_sha256: abc123deadbeef" in text
    assert "answerable 80, unindexed 30, trap 20" in text
    assert "130" in text and "chosen signal: margin" in text.lower()
    assert "| margin | 0.1234 | in_sample | 0.5000 | 0.6000 | 0.0987 | yes |" in text
    assert "| logistic | 0.2222 | cv |" in text
    assert "| model_only | 0.9000 | 0.3000 |" in text
    assert "| gate_only | 0.6000 | 0.0987 | -0.1111 [-0.2222, -0.0333] |" in text
    assert "| gate_then_model | 0.6000 | 0.0555 | -0.1500 [-0.2500, -0.0500] |" in text
    assert "| 0.8765 | 21 | 0.7654 | 27 |" in text  # metrics with their denominators
    assert "Δ error rate (errors / all questions)" in text and "Δ risk" not in text
    assert "| margin (chosen) | 0.3333 |" in text and "| logistic | 0.4444 |" in text
    assert "| gate |" not in text
    assert "| local | c1 vs c8 | 50 | 3 | 0.2222 | 0.0333 | 0.0444 |" in text
    assert "| gate_only | 0.7100 | 0.6200 | 0.5000 |" in text  # abstention by type
    assert "only cover items the generator actually answered" in text
    assert "risk_coverage.png" in text
    assert "| local | 1 | 50 | 3 | 0.1234 | 0.0456 | 0.0789 |" in text
    assert "not met" not in text


def test_gate_section_says_target_not_met(tmp_path):
    root = gate_tree(tmp_path / "r", target_met=False)
    text = "\n".join(report.gate_section(root))
    assert "target risk 0.1000 was not met" in text.lower()


def test_gate_section_calib_sha_absent(tmp_path):
    root = gate_tree(tmp_path / "r")
    cal_path = root / "arxiv" / "gate" / "calibration.json"
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    del cal["calib_sha256"]
    write(cal_path, cal)
    text = "\n".join(report.gate_section(root))
    assert "calib_sha256: not recorded" in text


def test_risk_coverage_figure_drawn(tmp_path):
    root = gate_tree(tmp_path / "r")
    out = tmp_path / "figs" / "rc.png"
    assert report.risk_coverage_figure(root, out) == out
    assert out.stat().st_size > 0


def test_risk_coverage_figure_skips_marker_without_operating_point(tmp_path, monkeypatch):
    root = gate_tree(tmp_path / "r")
    path = root / "arxiv" / "gate" / "test__local.json"
    r = json.loads(path.read_text(encoding="utf-8"))
    r["systems"]["gate_only"].update(coverage=0.0, risk=None)  # the gate answered nothing
    write(path, r)
    scatters = []
    monkeypatch.setattr(report.plt.Axes, "scatter", lambda self, *a, **k: scatters.append(a))
    out = tmp_path / "rc.png"
    assert report.risk_coverage_figure(root, out) == out and scatters == []


def test_web_measurements_match_the_results():
    """The page's numbers are generated; rerun scripts/make_report.py when results change."""
    committed = json.loads(report.WEB_JSON.read_text(encoding="utf-8"))
    assert committed == report.web_measurements()
    best = next(r for r in committed["runs"] if r["name"] == "hybrid_weighted")
    assert best["ndcg"]["scifact"] == 0.7611 and best["settings"]["dense_weight"] == 0.7
    assert len(committed["runs"]) == 32 and [a["generator"] for a in committed["answers"]] == [
        "local",
        "gemini",
    ]


def test_planted_error_table(tmp_path):
    rate = {"n": 50, "caught": 49, "rate": 0.98, "ci_low": 0.8935, "ci_high": 0.9995}
    kinds = {"wrong_source": {"judge": rate, "nli": rate | {"rate": 0.9}, "n_unparseable": 0}}
    (tmp_path / "judge_probe.json").write_text(json.dumps({"kinds": kinds}), encoding="utf-8")
    text = "\n".join(report._agreement_block(tmp_path, {}))
    assert "| wrong source | 50 | 0.98 [0.89, 1.00] | 0.90 [0.89, 1.00] |" in text


def test_confirmation_tests_are_corrected_together(tmp_path):
    assert report.confirmation_section(tmp_path) == []  # nothing before all three have run
    text = "\n".join(report.confirmation_section())
    assert "| Dense weight 0.5 vs 0.7 | right paper in the top 5: 0.891 vs 0.816" in text
    assert "12 of the 43 answers it removes are wrong, 4.8 expected" in text
    assert text.count("| <0.001 | <0.001 |") == 2 and "| 0.621 | 0.621 |" in text


def test_help_writes_nothing(tmp_path, monkeypatch):
    for name in ("WEB_JSON", "DOCS", "RESULTS"):
        monkeypatch.setattr(report, name, tmp_path / name)
    monkeypatch.setattr("sys.argv", ["make_report.py", "--help"])
    with pytest.raises(SystemExit):
        report.main()
    assert not list(tmp_path.iterdir())


def test_final_tests_section(tmp_path):
    assert report.final_section(tmp_path) == []  # nothing before both have run
    text = "\n".join(report.final_section())
    row = "| Citation prompt: faithfulness of `cite-check` vs `m3-v1` | 232 | 0.955 vs 0.758 |"
    assert row in text and "+0.197 [+0.161, +0.235]" in text
    assert "| 997 | 0.942 vs 0.929 | +0.013 [+0.004, +0.023] | 0.010 | 0.010 |" in text
    assert "| `m3-v1` | 28 | 6 | 5 |" in text and "| `cite-check` | 15 | 18 | 6 |" in text
    assert "| SPECTER3 | 0.815 | +0.090 [+0.043, +0.137] | <0.001 |" in text
    assert "| Demo search first planned" in text
    assert "| Local model, with the papers | 194 | 40 | 6 | 80.8% |" in text
    assert "| Local model, without | 16 | 153 | 71 | 6.7% |" in text
    assert "| Default + bge-reranker-base | 378 | 0.937 | 0.910 | +0.026 [+0.005, +0.048]" in text
    assert "| `bge-base` + bge-reranker-base | 0.725 | +0.000 [-0.057, +0.057] | 1.000 |" in text
    assert "0.725 with weight 0.5 and 0.706 with 0.7: +0.019 [-0.014, +0.052]" in text


def test_hybrid_against_dense_is_marked_as_post_hoc():
    text = "\n".join(report.hybrid_vs_dense_section())
    assert "post hoc" in text
    assert text.count("| +0.0") == 3


def test_the_order_of_files_on_disk_does_not_matter(monkeypatch):
    before = report.dev_section("scifact")
    glob = Path.glob
    monkeypatch.setattr(Path, "glob", lambda self, pattern: reversed(sorted(glob(self, pattern))))
    assert report.dev_section("scifact") == before


def test_model_comparison_section_absent_and_present(tmp_path):
    assert report.model_comparison_section(tmp_path) == []

    def arm_summary(other_rate: float, only_gold: int, p50: float, server: str) -> dict:
        return {
            "gold_in_sources": {
                "n": 222,
                "other_paper_rate": other_rate,
                "gold_plus_other": round(other_rate * 222),
                "only_wrong": 0,
                "only_gold": only_gold,
                "only_gold_rate": only_gold / 222,
                "abstained": 0,
                "unnecessary_abstention_rate": 0.0,
            },
            "answerable": {
                "n": 240,
                "citation_recall": 0.925,
                "gold_cited_given_hit": 1.0,
            },
            "gold_missing": {"n": 18, "abstained": 6, "abstention_rate": 6 / 18},
            "uncited_sentences": {"macro": 0.027, "micro": 0.036, "invalid_citations": 0},
            "unindexed": {"n": 31, "abstained": 24, "abstention_rate": 24 / 31},
            "unindexed_flagged": {"n": 8, "abstained": 1, "abstention_rate": 1 / 8},
            "trap": {"n": 39, "abstained": 15, "exact_refusal_rate": 15 / 39},
            "latency_ms": {"p50": p50, "p95": p50 * 2, "server_label": server},
        }

    broad = [
        {
            "qid": f"broad-{i:02d}",
            "category": "cs.LG",
            "question": f"Broad question {i}?",
            "sources": [{"doc_id": f"p{i}-{j}", "title": f"Paper {j}"} for j in range(1, 6)],
            "answers": {
                "arm1": {"text": "Ans1 [1] [2].", "cited": [f"p{i}-1", f"p{i}-2"]},
                "arm2": {"text": "Ans2 [1].", "cited": [f"p{i}-1"]},
            },
        }
        for i in range(1, 13)
    ]
    data = {
        "arms": {
            "arm1": {"label": "qwen3.5-4b-awq (cite-check)", "status": "completed"},
            "arm2": {"label": "qwen3.5-4b-awq (cite-check-scope)", "status": "completed"},
            "arm3": {
                "label": "qwen3.5:9b (cite-check)",
                "status": "skipped",
                "skipped_reason": "did not fit in 8 GB VRAM",
            },
            "arm4": {"label": "gemini-3.5-flash-lite (m3-v1)", "status": "completed"},
        },
        "broad": broad,
        "summary": {
            "active_candidates": ["arm2", "arm4"],
            "holm_family_size": 2,
            "per_arm": {
                "arm1": arm_summary(30 / 222, 192, 1836.0, "vLLM WSL2"),
                "arm2": arm_summary(15 / 222, 207, 1900.0, "vLLM WSL2"),
                "arm4": arm_summary(6 / 222, 216, 1050.0, "Gemini free API"),
            },
            "vs_arm1": {
                "arm2": {
                    "primary": {
                        "difference": {"mean": -0.068, "ci_low": -0.11, "ci_high": -0.03},
                        "p": 0.002,
                        "p_holm": 0.002,
                    },
                    "citation_recall_222": {"difference": {"mean": 0.0}},
                    "citation_recall_240": {"difference": {"mean": 0.0}},
                    "eligible": True,
                    "eligibility_reasons": [],
                },
                "arm3": {
                    "eligible": False,
                    "eligibility_reasons": ["skipped: did not fit in 8 GB VRAM"],
                },
                "arm4": {
                    "primary": {
                        "difference": {"mean": -0.108, "ci_low": -0.16, "ci_high": -0.06},
                        "p": 0.0002,
                        "p_holm": 0.0004,
                    },
                    "citation_recall_222": {"difference": {"mean": 0.0}},
                    "citation_recall_240": {"difference": {"mean": 0.0}},
                    "eligible": True,
                    "eligibility_reasons": [],
                },
            },
        },
    }
    write(tmp_path / "arxiv" / "model_comparison.json", data)
    text = "\n".join(report.model_comparison_section(tmp_path))
    assert "exploratory" in text.lower()
    assert "model + prompt" in text.lower()
    assert "not comparable across prompts" in text.lower()
    assert "vLLM WSL2" in text and "Gemini free API" in text
    assert "did not fit in 8 GB VRAM" in text
    assert "broad-01" in text and "broad-12" in text
    assert "Holm" in text


def test_model_comparison_section_with_post_hoc(tmp_path):
    def arm_summary(other_rate: float, only_gold: int, p50: float, server: str) -> dict:
        return {
            "gold_in_sources": {
                "n": 222,
                "other_paper_rate": other_rate,
                "gold_plus_other": round(other_rate * 222),
                "only_wrong": 0,
                "only_gold": only_gold,
                "only_gold_rate": only_gold / 222,
                "abstained": 0,
                "unnecessary_abstention_rate": 0.0,
            },
            "answerable": {"n": 240, "citation_recall": 0.925, "gold_cited_given_hit": 1.0},
            "gold_missing": {"n": 18, "abstained": 12, "abstention_rate": 12 / 18},
            "uncited_sentences": {"macro": 0.005, "micro": 0.008, "invalid_citations": 0},
            "unindexed": {"n": 31, "abstained": 29, "abstention_rate": 29 / 31},
            "unindexed_flagged": {"n": 8, "abstained": 3, "abstention_rate": 3 / 8},
            "trap": {"n": 39, "abstained": 34, "exact_refusal_rate": 34 / 39},
            "latency_ms": {"p50": p50, "p95": p50 * 2, "server_label": server},
        }

    data = {
        "arms": {
            "arm1": {"label": "qwen3.5-4b-awq (cite-check)", "status": "completed"},
            "arm4b": {"label": "gemini-3.5-flash-lite (cite-rule)", "status": "completed"},
        },
        "broad": [],
        "summary": {
            "active_candidates": [],
            "holm_family_size": 0,
            "per_arm": {
                "arm1": arm_summary(30 / 222, 192, 1831.0, "vLLM WSL2"),
                "arm4b": arm_summary(11 / 222, 211, 2500.0, "Gemini free API"),
            },
            "vs_arm1": {},
            "post_hoc": {
                "arm4b": {
                    "primary": {
                        "difference": {"mean": -0.086, "ci_low": -0.126, "ci_high": -0.050},
                        "p": 0.0001,
                    },
                    "citation_recall_222": {"difference": {"mean": 0.0}},
                    "citation_recall_240": {"difference": {"mean": 0.0}},
                    "passes_guardrails": True,
                    "guardrail_reasons": [],
                }
            },
        },
    }
    write(tmp_path / "arxiv" / "model_comparison.json", data)
    text = "\n".join(report.model_comparison_section(tmp_path))
    assert "Post-hoc follow-up" in text
    assert "outside Round 1 Holm" in text
    assert "arm4b" in text
    assert "<0.001" in text
    assert "passed all guardrails" in text


def test_round2_comparison_section_absent_and_present(tmp_path):
    assert report.round2_comparison_section(tmp_path) == []

    data = {
        "arms": {
            "arm1": {"label": "qwen3.5-4b-awq (cite-check)", "server_label": "vLLM WSL2"},
            "arm4b": {"label": "gemini-3.5-flash-lite (cite-rule)", "server_label": "Gemini paid"},
        },
        "check": {
            "judge_model": "gemma-4-31b-it",
            "passes": True,
            "planted_rejected": 132,
            "planted_total": 140,
            "right_accepted": 76,
            "right_total": 80,
            "strata": {
                "altered": {"ok": 49, "n": 50},
                "other_question": {"ok": 49, "n": 50},
                "cross_paper_splice": {"ok": 34, "n": 40},
                "right_single": {"ok": 49, "n": 50},
                "right_attributed_contrast": {"ok": 27, "n": 30},
            },
        },
        "cross_check": {
            "judge_model": "gemini-3.8-flash",
            "n_items": 60,
            "n_llm_judged": 53,
            "agreement_with_gemma": 0.90,
            "agreement_llm_judged": 0.887,
            "matched_disagreements": {
                "n_qids": 18,
                "arm1_correct": 4,
                "arm4b_correct": 15,
                "agreement_all": 0.833,
                "n_llm_judged": 30,
                "agreement_llm_judged": 0.800,
            },
            "arm1_correct": 20,
            "arm4b_correct": 26,
            "n_per_arm": 30,
        },
        "summary": {
            "primary": {
                "old": 0.80,
                "new": 0.90,
                "difference": {"mean": 0.10, "ci_low": 0.05, "ci_high": 0.15},
                "n": 240,
                "p": 0.0002,
            },
            "guardrails": {
                "citation_recall_222_diff": -0.009,
                "citation_recall_222_ok": True,
                "gold_cited_given_hit_diff": -0.009,
                "gold_cited_given_hit_ok": True,
                "uncited_macro_diff": -0.012,
                "uncited_macro_ok": True,
            },
            "per_arm": {
                "arm1": {
                    "verdicts": {"correct": 192, "wrong": 40, "none": 8, "unreadable": 0},
                    "gold_plus_other": 30,
                    "only_wrong": 0,
                    "other_paper_rate": 0.133,
                    "only_gold": 195,
                    "n_gold_in": 225,
                    "citation_recall_240": 0.925,
                    "gold_cited_given_hit": 1.0,
                    "uncited_macro": 0.027,
                    "gold_missing_abs": 6,
                    "n_gold_missing": 15,
                    "unnecessary_abs": 0,
                    "p50_ms": 1800.0,
                    "p95_ms": 3600.0,
                    "server_label": "vLLM WSL2",
                },
                "arm4b": {
                    "verdicts": {"correct": 216, "wrong": 10, "none": 14, "unreadable": 0},
                    "gold_plus_other": 10,
                    "only_wrong": 0,
                    "other_paper_rate": 0.044,
                    "only_gold": 215,
                    "n_gold_in": 225,
                    "citation_recall_240": 0.917,
                    "gold_cited_given_hit": 0.991,
                    "uncited_macro": 0.015,
                    "gold_missing_abs": 12,
                    "n_gold_missing": 15,
                    "unnecessary_abs": 1,
                    "p50_ms": 800.0,
                    "p95_ms": 1200.0,
                    "server_label": "Gemini paid",
                },
            },
            "confirmed_high_quality_option": True,
        },
    }
    write(tmp_path / "arxiv" / "model_comparison_round2.json", data)
    text = "\n".join(report.round2_comparison_section(tmp_path))
    assert "# M6 — Round 2" in text
    assert "Recall (240 / 225)" in text
    assert "222" not in text
    assert "1800 / 3600" in text
    assert "800 / 1200" in text
    assert "30 / 0" in text
    assert "n = 53" in text
    assert "Matched disagreements (`n = 18`" in text
    assert "cross_paper_splice" in text
    assert "right_attributed_contrast" in text
    assert "ranking only" in text.lower()
    assert "same family" in text.lower()
    assert "confirmed" in text.lower()

    data["check"]["passes"] = False
    write(tmp_path / "arxiv" / "model_comparison_round2.json", data)
    assert report.round2_comparison_section(tmp_path) == []
