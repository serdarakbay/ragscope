"""Build docs/RESULTS.md, docs/figures/*.png and the README headline table from results/*.json.

    uv run python scripts/make_report.py

Primary metric: nDCG@10. Each dataset's comparisons (every config vs BM25, and each reranker vs
the hybrid RRF run it reranks) get a paired bootstrap 95% CI on the mean per-query difference,
a paired randomization-test p-value, and Holm correction across that dataset's comparisons.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ragscope.eval import CONFIG_ORDER  # noqa: E402
from ragscope.eval.stats import holm, paired_bootstrap_ci, paired_randomization_test  # noqa: E402
from ragscope.rewrite.rewrite import REWRITE_MODES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, DOCS = ROOT / "results", ROOT / "docs"
DATASETS = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "fiqa": "FiQA-2018"}
PRIMARY, N_RESAMPLES, SEED = "nDCG@10", 10_000, 42
# Pre-registered primary rewrite analysis: these configs x the three rewrite modes (9 comparisons).
PRIMARY_REWRITE_CONFIGS = ("bm25", "dense_bge-base", "hybrid_weighted")
GENERATOR_ORDER = ("local", "gemini")
WEB_JSON = ROOT / "src" / "ragscope" / "api" / "static" / "measurements.json"
FIGURE_NAME = "risk_coverage.png"


def load(dataset: str, split: str) -> dict[str, dict]:
    folder = RESULTS / dataset / split
    # `<cfg>__<mode>.json` are rewrite runs; they get their own section, not a baseline row.
    runs = {
        p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(folder.glob("*.json"))
        if "__" not in p.stem
    }
    return {name: runs[name] for name in CONFIG_ORDER if name in runs} | {
        n: r for n, r in runs.items() if n not in CONFIG_ORDER
    }


def compare(runs: dict[str, dict]) -> list[dict]:
    pairs = [(name, "bm25") for name in runs if name != "bm25"]
    pairs += [(n, "hybrid_rrf") for n in runs if n.startswith("hybrid_rrf_rerank")]
    rows = []
    for system, baseline in pairs:
        a_scores = runs[system]["per_query"][PRIMARY]
        b_scores = runs[baseline]["per_query"][PRIMARY]
        qids = sorted(b_scores)
        a = [a_scores[q] for q in qids]
        b = [b_scores[q] for q in qids]
        mean, lo, hi = paired_bootstrap_ci(a, b, N_RESAMPLES, SEED)
        p = paired_randomization_test(a, b, N_RESAMPLES, SEED)
        rows.append(
            {
                "system": system,
                "baseline": baseline,
                "delta": mean,
                "ci_low": lo,
                "ci_high": hi,
                "p": p,
            }
        )
    for row, p_holm in zip(rows, holm([r["p"] for r in rows]), strict=True):
        row["p_holm"] = p_holm
    return rows


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def dataset_section(dataset: str, runs: dict[str, dict], comparisons: list[dict]) -> list[str]:
    info = next(iter(runs.values()))["dataset"]
    lines = [
        f"## {DATASETS[dataset]}",
        "",
        f"Test split: {info['n_queries']} queries, {info['n_docs']} docs.",
        "",
        "| Config | nDCG@10 | R@10 | R@100 | MRR@10 | Latency p50 / p95 (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in runs.items():
        m, lat = r["metrics"], r["latency_ms"]["total"]
        lines.append(
            f"| {name} | {m['nDCG@10']:.4f} | {m['R@10']:.4f} | {m['R@100']:.4f} | "
            f"{m['MRR@10']:.4f} | {lat['p50']:.1f} / {lat['p95']:.1f} |"
        )
    lines += [
        "",
        f"Comparisons on {PRIMARY} (paired bootstrap 95% CI, randomization test, "
        f"{N_RESAMPLES} resamples, Holm over {len(comparisons)} comparisons):",
        "",
        "| System | Baseline | Δ nDCG@10 | 95% CI | p | p (Holm) |",
        "|---|---|---|---|---|---|",
    ]
    for c in comparisons:
        sig = " *" if c["p_holm"] < 0.05 else ""
        lines.append(
            f"| {c['system']} | {c['baseline']} | {c['delta']:+.4f}{sig} | "
            f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] | {fmt_p(c['p'])} | {fmt_p(c['p_holm'])} |"
        )
    lines += ["", "`*` = significant at 0.05 after Holm correction.", ""]
    lines += ["Per-stage latency p50 (ms):", ""]
    stages = ["bm25", "dense_encode", "dense_search", "fusion", "rerank", "total"]
    lines += ["| Config | " + " | ".join(stages) + " |", "|---|" + "---|" * len(stages)]
    for name, r in runs.items():
        cells = [
            f"{r['latency_ms'][s]['p50']:.1f}" if s in r["latency_ms"] else "–" for s in stages
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines + [""]


def dev_section(dataset: str) -> list[str]:
    runs = load(dataset, "dev")
    if not runs:
        return []
    split = "train" if dataset == "scifact" else "dev"
    n_queries = next(iter(runs.values()))["dataset"]["n_queries"]
    lines = [
        f"**{DATASETS[dataset]}** ({split} split, {n_queries} queries):",
        "",
    ]
    lines += ["| Config | nDCG@10 |", "|---|---|"]
    lines += [f"| {n} | {r['metrics']['nDCG@10']:.4f} |" for n, r in runs.items()]
    return lines + [""]


def seconds(index_seconds: dict, prefix: str) -> str:
    """Seconds spent in a stage (summed over models). `cached` = reused, never timed."""
    values = [v for key, v in index_seconds.items() if key.split("[")[0] == prefix]
    if not values:
        return "–"
    return "cached" if None in values else f"{sum(values):.1f}"


def runs_in_order(folder: Path) -> dict[str, dict]:
    """Result files in a folder, in CONFIG_ORDER."""
    runs = {
        p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))
    }
    return {name: runs[name] for name in CONFIG_ORDER if name in runs}


def latency_table(runs: dict[str, dict]) -> list[str]:
    stages = ["bm25", "dense_encode", "dense_search", "fusion", "rerank", "total"]
    lines = ["| Config | " + " | ".join(stages) + " |", "|---|" + "---|" * len(stages)]
    for name, r in runs.items():
        lat = r["latency_ms"]
        cells = [f"{lat[s]['p50']:.1f} / {lat[s]['p95']:.1f}" if s in lat else "–" for s in stages]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines + [""]


def arxiv_section(root: Path = RESULTS) -> list[str]:
    """M2 tables from results/arxiv: corpus, indexing time, per-stage latency. [] if missing."""
    folder = root / "arxiv"
    if not folder.is_dir():
        return []
    lines = ["# M2 — arXiv demo corpus", ""]
    if (folder / "ingest.json").exists():
        ingest = json.loads((folder / "ingest.json").read_text(encoding="utf-8"))
        lines += [
            "| | |",
            "|---|---|",
            f"| Records scanned | {ingest['n_scanned']} |",
            f"| Matching papers (cs.CL, cs.LG, cs.AI, cs.IR) | {ingest['n_matched']} |",
            f"| Papers kept | {ingest['n_kept']} |",
            f"| Date range (v1) | {ingest['date_min']} to {ingest['date_max']} |",
            f"| Latency queries | {ingest['n_queries']} |",
            "",
        ]
    lines += [
        "## Indexing time (seconds)",
        "",
        "`cached` = the stage was reused, so no time was measured.",
        "",
        "| Config | BM25 build | Encode corpus | Upload + HNSW |",
        "|---|---|---|---|",
    ]
    for name, r in runs_in_order(folder / "index").items():
        t = r["index_seconds"]
        cells = [seconds(t, s) for s in ("bm25_index", "corpus_encode", "qdrant_upload")]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Query latency, p50 / p95 (ms)", ""]
    lines += latency_table(runs_in_order(folder / "test"))
    cold = runs_in_order(folder / "cold")
    if cold:
        lines += [
            "Same table for the first pass right after indexing (cold Qdrant/OS cache). "
            "The table above is the second, warm pass:",
            "",
            *latency_table(cold),
        ]
    return lines


def rewrite_comparisons(folder: Path) -> list[dict]:
    """Each present `<cfg>__<mode>.json` against `<cfg>.json` on nDCG@10, with its raw p-value."""
    rows = []
    for cfg in CONFIG_ORDER:
        base_path = folder / f"{cfg}.json"
        if not base_path.exists():
            continue
        base = json.loads(base_path.read_text(encoding="utf-8"))
        for mode in REWRITE_MODES[1:]:  # "none" is the baseline itself
            path = folder / f"{cfg}__{mode}.json"
            if not path.exists():
                continue
            run = json.loads(path.read_text(encoding="utf-8"))
            b_scores = base["per_query"][PRIMARY]
            qids = sorted(b_scores)
            a = [run["per_query"][PRIMARY][q] for q in qids]
            b = [b_scores[q] for q in qids]
            mean, lo, hi = paired_bootstrap_ci(a, b, N_RESAMPLES, SEED)
            rows.append(
                {
                    "config": cfg,
                    "mode": mode,
                    "primary": cfg in PRIMARY_REWRITE_CONFIGS,
                    "delta": mean,
                    "ci_low": lo,
                    "ci_high": hi,
                    "p": paired_randomization_test(a, b, N_RESAMPLES, SEED),
                    "latency": run["latency_ms"]["rewrite"],
                    "n_fallback": run["rewrite"]["n_fallback"],
                    "n_queries": len(qids),
                }
            )
    return rows


def rewrite_table(rows: list[dict]) -> list[str]:
    lines = [
        "| Config | Mode | Δ nDCG@10 | 95% CI | p | p (Holm) |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        sig = " *" if r["p_holm"] < 0.05 else ""
        lines.append(
            f"| {r['config']} | {r['mode']} | {r['delta']:+.4f}{sig} | "
            f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {fmt_p(r['p'])} | {fmt_p(r['p_holm'])} |"
        )
    return lines + [""]


def rewrite_section(dataset: str, root: Path = RESULTS) -> list[str]:
    """M3 rewrite-ablation tables for one dataset's test split. [] if no rewrite results."""
    rows = rewrite_comparisons(root / dataset / "test")
    if not rows:
        return []
    primary = [r for r in rows if r["primary"]]
    # Holm families are fixed by the pre-registration (9 primary, 24 in all); with missing runs
    # we correct over the comparisons that exist and say so in the caption.
    for r, p_holm in zip(primary, holm([r["p"] for r in primary]), strict=True):
        r["p_holm"] = p_holm
    for r, p_holm in zip(rows, holm([r["p"] for r in rows]), strict=True):
        if not r["primary"]:
            r["p_holm"] = p_holm
    exploratory = [r for r in rows if not r["primary"]]
    lines = [
        f"## {DATASETS[dataset]}: query rewriting",
        "",
        f"Primary (pre-registered): {', '.join(PRIMARY_REWRITE_CONFIGS)} x "
        f"{', '.join(REWRITE_MODES[1:])}, paired against the same config without rewriting on "
        f"{PRIMARY} (bootstrap 95% CI, randomization test, {N_RESAMPLES} resamples, "
        f"Holm over {len(primary)} comparisons):",
        "",
        *rewrite_table(primary),
    ]
    if exploratory:
        lines += [
            f"Exploratory (other configs; Holm over all {len(rows)} comparisons, "
            "primary and exploratory together):",
            "",
            *rewrite_table(exploratory),
        ]
    lines += [
        "`*` = significant at 0.05 after Holm correction.",
        "",
        "Rewrite latency and fallbacks:",
        "",
        "| Config | Mode | Rewrite p50 / p95 (ms, as generated) | Fallbacks |",
        "|---|---|---|---|",
    ]
    for r in rows:
        lat = r["latency"]
        lines.append(
            f"| {r['config']} | {r['mode']} | {lat['p50']:.1f} / {lat['p95']:.1f} | "
            f"{r['n_fallback']} / {r['n_queries']} |"
        )
    lines += [
        "",
        "Rewrite latency is the time stored when each rewrite was generated; a cache hit "
        "returns it unchanged. The ablation rewrites were generated 8 at a time on vLLM "
        "(`scripts/prefill_rewrites.py`), so these are concurrency-8 latencies; the "
        "concurrency-1 rewrite latency is in docs/DECISIONS.md (M3).",
        "",
    ]
    return lines


def _num(v: float | None, digits: int = 4) -> str:
    return "–" if v is None else f"{v:.{digits}f}"


def _cell(v) -> str:
    return "–" if v is None else str(v)


def _ordered_generators(folder: Path, suffix: str) -> dict[str, dict]:
    if not folder.is_dir():
        return {}
    found = {
        p.stem[: -len(suffix)]: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(folder.glob(f"*{suffix}.json"))
        if "__" not in p.stem[: -len(suffix)]
    }
    ordered = {k: found[k] for k in GENERATOR_ORDER if k in found}
    return ordered | {k: found[k] for k in sorted(found) if k not in ordered}


def _kappa_row(label: str, summary: dict) -> str:
    prev = " / ".join(f"{k}={v:.2f}" for k, v in summary["prevalence"].items())
    return (
        f"| {label} | {summary['kappa']:.4f} | "
        f"[{summary['ci_low']:.4f}, {summary['ci_high']:.4f}] | {summary['n']} | {prev} |"
    )


def _sampled_row(label: str, r: dict) -> str:
    def stratum(name: str) -> str:
        s = r["strata"][name]
        ci = f" [{s['ci_low']:.3f}, {s['ci_high']:.3f}]" if s["n"] else ""
        return f"{s['disagree']} / {s['n']} / {s['population']}{ci}"

    cells = [_num(r[k]) for k in ("agreement", "b_no_when_a_yes", "b_yes_when_a_no", "kappa")]
    return f"| {label} | {' | '.join(cells)} | {stratum('hard')} | {stratum('easy')} |"


def _faithfulness_block(faith_runs: dict[str, dict]) -> list[str]:
    lines = [
        "## Claim-level faithfulness (test split)",
        "",
        "| Generator | Scored answers | Claims | Faithfulness | 95% CI | "
        "Split fallbacks | Unparseable verdicts |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in faith_runs.items():
        all_f = r["faithfulness"]["all"]
        ci = f"[{all_f['ci_low']:.4f}, {all_f['ci_high']:.4f}]" if all_f else "–"
        lines.append(
            f"| {name} | {all_f['n'] if all_f else 0} | {r['n_claims']} | "
            f"{_num(all_f['mean'] if all_f else None)} | {ci} | "
            f"{r['n_fallback_answers']} | {r['n_unparseable']} |"
        )
    lines.append("")
    names = list(faith_runs)
    if len(names) < 2:
        return lines
    base_name = "gemini" if "gemini" in faith_runs else names[-1]
    base_scores = {
        a["qid"]: a["faithfulness"]
        for a in faith_runs[base_name]["per_answer"]
        if a["faithfulness"] is not None
    }
    pairs = []
    for sys_name in names:
        if sys_name == base_name:
            continue
        sys_scores = {
            a["qid"]: a["faithfulness"]
            for a in faith_runs[sys_name]["per_answer"]
            if a["faithfulness"] is not None
        }
        shared = sorted(set(sys_scores) & set(base_scores))
        if not shared:
            continue
        a_vec = [sys_scores[q] for q in shared]
        b_vec = [base_scores[q] for q in shared]
        delta, lo, hi = paired_bootstrap_ci(a_vec, b_vec, N_RESAMPLES, SEED)
        p = paired_randomization_test(a_vec, b_vec, N_RESAMPLES, SEED)
        pairs.append(
            f"| {sys_name} | {base_name} | {len(shared)} | {delta:+.4f} | "
            f"[{lo:+.4f}, {hi:+.4f}] | {fmt_p(p)} |"
        )
    if pairs:
        lines += [
            f"Paired comparison on questions answered by both generators "
            f"(paired bootstrap 95% CI, randomization test, {N_RESAMPLES} resamples):",
            "",
            "| System | Baseline | Shared answers | Δ Faithfulness | 95% CI | p |",
            "|---|---|---|---|---|---|",
            *pairs,
            "",
        ]
    return lines


def _agreement_block(arxiv: Path, faith_runs: dict[str, dict]) -> list[str]:
    cc_path = arxiv / "cross_check.json"
    cc = json.loads(cc_path.read_text(encoding="utf-8")) if cc_path.is_file() else None

    probe_path = arxiv / "judge_probe.json"
    probe = json.loads(probe_path.read_text(encoding="utf-8")) if probe_path.is_file() else None

    rows, sampled = [], []
    for name, r in faith_runs.items():
        if r.get("judge_nli_agreement"):
            rows.append(_kappa_row(f"judge vs NLI ({name})", r["judge_nli_agreement"]))
    if cc and cc.get("agreement"):
        sampled.append(_sampled_row(f"judge vs {cc['cross_check_model']}", cc["agreement"]))

    if not rows and not sampled and not probe and not cc:
        return []
    lines = ["## Judge agreement", ""]
    if sampled:
        lines += [
            "Claims checked by a second rater. Hard claims (the judge said no, or the NLI "
            "model disagreed) were sampled first; the weighted columns undo that. Disagreements "
            "per stratum carry an exact 95% CI.",
            "",
            "| Pair (a vs b) | Agreement | b says no when a says yes | b says yes when a says no | "
            "κ (weighted) | Hard: disagree / checked / all | Easy: disagree / checked / all |",
            "|---|---|---|---|---|---|---|",
            *sampled,
            "",
        ]
    if rows:
        lines += [
            "| Pair | Cohen's κ | 95% CI | n | Prevalence (yes rate) |",
            "|---|---|---|---|---|",
            *rows,
            "",
        ]
    if probe:
        lines += [
            "Planted errors: accepted claims broken on purpose, share rejected (95% CI). Easier "
            "than real errors, so this shows the rater can say no, not how often it is right.",
            "",
            "| Error | Claims | Judge rejects | NLI rejects |",
            "|---|---|---|---|",
        ]
        for kind, r in probe["kinds"].items():
            cells = [
                f"{r[k]['rate']:.2f} [{r[k]['ci_low']:.2f}, {r[k]['ci_high']:.2f}]"
                for k in ("judge", "nli")
            ]
            lines.append(f"| {kind.replace('_', ' ')} | {r['nli']['n']} | {' | '.join(cells)} |")
        lines.append("")
    if cc:
        stop = ", stopped at budget" if cc.get("stopped_at_budget") else ""
        lines += [
            f"Cross-check ({cc['judge_model']} vs {cc['cross_check_model']}): "
            f"{cc['n_judged']} / {cc['n_sampled']} claims judged, tokens spent this run = "
            f"{_cell(cc.get('tokens_spent_this_run'))} "
            f"(budget {_cell(cc.get('budget_tokens'))}{stop}).",
            "",
        ]
    return lines


def answers_section(root: Path = RESULTS) -> list[str]:
    """M3 answer-eval, judge-agreement, bake-off and serving-benchmark tables. [] if none exist."""
    arxiv = root / "arxiv"
    answers_dir = arxiv / "answers"
    answer_runs = _ordered_generators(answers_dir, "__test")
    faith_runs = _ordered_generators(answers_dir, "__test__faithfulness")
    blocks: list[str] = []

    stats_path = arxiv / "answer_set_stats.json"
    if stats_path.is_file():
        s = json.loads(stats_path.read_text(encoding="utf-8"))
        j, bt, bs = s["jaccard"], s["by_type"], s["by_split"]
        jaccard_str = " / ".join(_num(j[k]) for k in ("min", "p25", "median", "p75", "max"))
        blocks += [
            "## Answer evaluation set",
            "",
            "| | |",
            "|---|---|",
            f"| Total items | {s['n_items']} |",
            f"| By type (answerable / unindexed / trap) | "
            f"{bt.get('answerable', 0)} / {bt.get('unindexed', 0)} / {bt.get('trap', 0)} |",
            f"| By split (dev / test) | {bs.get('dev', 0)} / {bs.get('test', 0)} |",
            f"| Token Jaccard (min / p25 / median / p75 / max) | {jaccard_str} |",
            f"| Flagged unindexed | {s['flagged']} |",
            f"| Question fallbacks | {s['fallbacks']} |",
            f"| Question / judge model | {s['question_model']} / {s['judge_model']} "
            f"({s['prompt_version']}) |",
            "",
        ]

    if answer_runs:
        blocks += [
            "## Cited answer generation (test split)",
            "",
            "| Generator | Model | Hit rate | Citation P | Citation R | Uncited | "
            "Abstain (ans / unidx / trap / unidx flagged) | Gen p50 / p95 (ms) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for name, r in answer_runs.items():
            g, m = r["generator"], r["metrics"]
            ab = m["abstention_rate"]
            ab_str = " / ".join(
                _num(ab.get(t)) for t in ("answerable", "unindexed", "trap", "unindexed_flagged")
            )
            gen_lat = m.get("latency_ms", {}).get("generation")
            lat_str = f"{gen_lat['p50']:.1f} / {gen_lat['p95']:.1f}" if gen_lat else "–"
            blocks.append(
                f"| {name} | {g['backend']}:{g['model']} | {_num(m['hit_rate'])} | "
                f"{_num(m['citation_precision'])} | {_num(m['citation_recall'])} | "
                f"{_num(m['uncited_rate'])} | {ab_str} | {lat_str} |"
            )
        blocks += [
            "",
            "Note: M3 `Citation P` above includes answerable refusals that still cited a source "
            "(`12` for `local`, `0.8498`); the M4 gate table below evaluates answered-only items "
            "(`0.9098`).",
            "",
            "Generation latency is the time stored when each answer was generated; a cache hit "
            "returns it unchanged. The local model's includes about 2 s of connection delay per "
            "call (docs/DECISIONS.md, serving benchmark corrected). Gemini's includes the client's "
            "waiting for the free tier's limit of 15 requests per minute. Unindexed questions that "
            "screening flagged (an indexed paper may answer them) are kept apart: "
            "abstaining is not clearly right there.",
            "",
        ]

    # The judge's scores are printed only together with a second model's check of them.
    if (arxiv / "cross_check.json").is_file() and faith_runs:
        blocks += _faithfulness_block(faith_runs)

    blocks += _agreement_block(arxiv, faith_runs)

    bakeoff_path = root / "llm" / "bakeoff.json"
    if bakeoff_path.is_file():
        bo = json.loads(bakeoff_path.read_text(encoding="utf-8"))
        blocks += [
            "## Local LLM bake-off (dev splits)",
            "",
            "| Model | Backend | Rewrite | Multi-query | HyDE | Valid citation | "
            "Dev claim support | Tokens/s | Peak VRAM (MiB) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for c in bo["candidates"]:
            comp, ans = c["compliance"], c["answers"]
            blocks.append(
                f"| {c['model']} | {c['backend']} | {_num(comp.get('rewrite'))} | "
                f"{_num(comp.get('multi_query'))} | {_num(comp.get('hyde'))} | "
                f"{_num(ans['valid_citation_rate'])} | {_num(ans['faithfulness'])} | "
                f"{_cell(c['tokens_per_s'])} | {_cell(c['peak_vram_mib'])} |"
            )
        blocks.append("")

    bench_path = root / "llm" / "serving_bench.json"
    if bench_path.is_file():
        sb = json.loads(bench_path.read_text(encoding="utf-8"))
        blocks += [
            "## LLM serving benchmark",
            "",
            "| Backend | Model | Concurrency | Throughput (tok/s) | Latency p50 / p95 (ms) | "
            "Peak VRAM (MiB) |",
            "|---|---|---|---|---|---|",
        ]
        slots = root / "llm" / "serving_bench_ollama_slots8.json"
        extra = [json.loads(slots.read_text(encoding="utf-8"))] if slots.is_file() else []
        for b in sb["backends"] + extra:
            for conc, m in b["by_concurrency"].items():
                lat = m["latency_ms"]
                blocks.append(
                    f"| {b['backend']} | {b['model']} | {conc} | "
                    f"{_cell(m['throughput_tok_s'])} | {lat['p50']:.1f} / {lat['p95']:.1f} | "
                    f"{_cell(m['peak_vram_mib'])} |"
                )
        blocks += [
            "",
            f"Ollama and vLLM gave the same text on {sb['exact_agreement']:.0%} of the "
            f"{sb['n_prompts']} prompts (concurrency 1, temperature 0). They run different 4-bit "
            "builds of the model, so this compares the builds, not two runs of one server.",
            "",
            *(
                [
                    "Ollama's default answers one request at a time; `8 slots` is "
                    "`OLLAMA_NUM_PARALLEL=8` with a 2048-token context per slot.",
                    "",
                ]
                if extra
                else []
            ),
        ]

    if not blocks:
        return []
    return ["# M3 — Cited answer evaluation and LLM benchmarks", "", *blocks]


SYSTEMS = ("model_only", "gate_only", "gate_then_model")
ABSTENTION_GROUPS = ("unindexed", "trap", "unindexed_flagged")


def _gate_tests(root: Path) -> dict[str, dict]:
    folder = root / "arxiv" / "gate"
    if not folder.is_dir():
        return {}
    found = {
        p.stem.removeprefix("test__"): json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(folder.glob("test__*.json"))
    }
    ordered = {k: found[k] for k in GENERATOR_ORDER if k in found}
    return ordered | {k: found[k] for k in sorted(found) if k not in ordered}


def _calibration_block(cal: dict) -> list[str]:
    chosen = cal["chosen"]
    best = cal["candidates"][chosen]
    by_type = ", ".join(f"{t} {n}" for t, n in cal["n_by_type"].items())
    lines = [
        "## Evidence gate calibration (calibration set)",
        "",
        f"Calibration set: {cal['n_fit']} items ({by_type}); {cal['n_flagged_excluded']} flagged "
        f"unindexed items left out. calib_sha256: {cal.get('calib_sha256') or 'not recorded'}. "
        f"Chosen signal: {chosen}, threshold {_num(best['threshold'])}, "
        f"target_met: {str(best['target_met']).lower()}.",
        "",
    ]
    if not best["target_met"]:
        lines += [
            f"The target risk {_num(cal['target_risk'])} was not met on the calibration set: "
            "no threshold reaches it, so the gate takes the lowest-risk threshold.",
            "",
        ]
    lines += [
        f"| Candidate | AURC | AURC kind | Threshold | Coverage | Risk "
        f"(target {_num(cal['target_risk'])}) | Target met |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, c in cal["candidates"].items():
        lines.append(
            f"| {name} | {_num(c['aurc'])} | {c['aurc_kind']} | {_num(c['threshold'])} | "
            f"{_num(c['coverage'])} | {_num(c['risk'])} | {'yes' if c['target_met'] else 'no'} |"
        )
    lines.append("")
    return lines


def _gate_test_block(name: str, r: dict, multi: bool) -> list[str]:
    diffs = r["paired_error_diff_vs_model_only"]
    suffix = f" ({name})" if multi else ""
    lines = [
        f"## Evidence gate on the test split{suffix}",
        "",
        f"{r['n_scored']} scored items, {r['n_flagged']} flagged unindexed items reported apart. "
        f"Gate: {r['gate']['signal']}, threshold {_num(r['gate']['threshold'])}. "
        f"Δ error rate (errors / all questions) vs model_only: paired difference of the "
        f"per-question error indicators over all {r['n_scored']} scored questions, paired "
        f"bootstrap 95% CI, {diffs['n_resamples']} resamples.",
        "",
        "| System | Coverage | Risk | Δ error rate (errors / all questions) vs model_only "
        "(95% CI) | False abstention | Refused with gold in sources | Faithfulness | Judged | "
        "Citation P | Cited |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in SYSTEMS:
        m = r["systems"][s]
        d = diffs.get(s)
        delta = f"{d['mean_diff']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]" if d else "–"
        lines.append(
            f"| {s} | {_num(m['coverage'])} | {_num(m['risk'])} | {delta} | "
            f"{_num(m['false_abstention_rate'])} | {_num(m.get('abstained_with_gold_rate'))} | "
            f"{_num(m['faithfulness'])} | "
            f"{m['n_faith']} | {_num(m['citation_precision'])} | {m['n_cited']} |"
        )
    lines += [
        "",
        "Faithfulness and citation precision for gate_only and gate_then_model only cover "
        "items the generator actually answered (the gate cannot score answers the model never "
        "wrote).",
        "",
        "Correct abstention rate by item type:",
        "",
        "| System | Unindexed | Trap | Unindexed flagged |",
        "|---|---|---|---|",
    ]
    for s in SYSTEMS:
        ab = r["systems"][s]["correct_abstention_rate"]
        lines.append(f"| {s} | " + " | ".join(_num(ab.get(g)) for g in ABSTENTION_GROUPS) + " |")
    lines += ["", "AURC per signal (lower is better):", "", "| Signal | AURC |", "|---|---|"]
    for sig, c in r["curves"].items():
        mark = " (chosen)" if sig == r["chosen"] else ""
        lines.append(f"| {sig}{mark} | {_num(c['aurc'])} |")
    lines.append("")
    return lines


def _variance_block(root: Path) -> list[str]:
    folder = root / "arxiv" / "variance"
    files = sorted(folder.glob("*__c*.json")) if folder.is_dir() else []
    if not files:
        return []
    found = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    order = {g: i for i, g in enumerate(GENERATOR_ORDER)}

    def key(v: dict):
        return order.get(v["generator"], len(order)), v["generator"], v["workers"]

    rows = sorted((v for v in found if isinstance(v["workers"], int)), key=key)
    compared = sorted((v for v in found if isinstance(v["workers"], list)), key=key)
    lines = [
        "## Run-to-run variance (test split)",
        "",
        "Share of questions whose answer text, abstain decision or cited documents change "
        "across repeated runs.",
        "",
        "| Generator | Workers | Questions | Runs | Text changed | Abstain flipped | "
        "Citations changed |",
        "|---|---|---|---|---|---|---|",
    ]
    for v in rows:
        lines.append(
            f"| {v['generator']} | {v['workers']} | {v['n_questions']} | {v['n_runs']} | "
            f"{_num(v['text_changed'])} | {_num(v['abstain_flipped'])} | "
            f"{_num(v['citations_changed'])} |"
        )
    lines.append("")
    if compared:
        lines += [
            "Worker counts compared: each repeat number at one concurrency against the same "
            "repeat number at the other (does batching change outputs?); shares are the mean "
            "over the matched pairs.",
            "",
            "| Generator | Compared | Questions | Matched repeats | Text changed | "
            "Abstain flipped | Citations changed |",
            "|---|---|---|---|---|---|---|",
        ]
        for v in compared:
            a, b = v["workers"]
            lines.append(
                f"| {v['generator']} | c{a} vs c{b} | {v['n_questions']} | {v['n_pairs']} | "
                f"{_num(v['text_changed'])} | {_num(v['abstain_flipped'])} | "
                f"{_num(v['citations_changed'])} |"
            )
        lines.append("")
    return lines


def gate_section(root: Path = RESULTS) -> list[str]:
    """M4 evidence-gate calibration and test tables plus variance. [] if no M4 files exist."""
    cal_path = root / "arxiv" / "gate" / "calibration.json"
    tests = _gate_tests(root)
    blocks: list[str] = []
    if cal_path.is_file():
        blocks += _calibration_block(json.loads(cal_path.read_text(encoding="utf-8")))
    if tests:
        first = next(iter(tests))
        note = (
            f"Risk-coverage curves on the test split for {first}"
            + ("" if len(tests) == 1 else " (the first generator only)")
            + "; the bold curve is the chosen signal and the marked point is the gate's "
            "coverage and risk."
        )
        blocks += [f"![risk-coverage curves](figures/{FIGURE_NAME})", "", note, ""]
        for name, r in tests.items():
            blocks += _gate_test_block(name, r, len(tests) > 1)
    blocks += _variance_block(root)
    if not blocks:
        return []
    return ["# M4 — Evidence gate and run-to-run variance", "", *blocks]


def risk_coverage_figure(root: Path = RESULTS, out: Path | None = None) -> Path | None:
    """Risk-coverage curve per signal for the first generator's test file; None without one."""
    tests = _gate_tests(root)
    if not tests:
        return None
    r = next(iter(tests.values()))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for sig, c in r["curves"].items():
        chosen = sig == r["chosen"]
        label = f"{sig}{' (chosen)' if chosen else ''} (AURC {c['aurc']:.4f})"
        ax.plot(c["coverage"], c["risk"], label=label, linewidth=2.5 if chosen else 1.2)
    gate_only = r["systems"]["gate_only"]
    if gate_only["coverage"] is not None and gate_only["risk"] is not None:
        ax.scatter(
            [gate_only["coverage"]],
            [gate_only["risk"]],
            color="black",
            zorder=5,
            label="operating point",
        )
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Risk")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = out or DOCS / "figures" / FIGURE_NAME
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def figure(all_comparisons: dict[str, list[dict]]) -> Path:
    fig, axes = plt.subplots(1, len(all_comparisons), figsize=(5 * len(all_comparisons), 4.5))
    for ax, (dataset, comps) in zip(axes, all_comparisons.items(), strict=True):
        comps = [c for c in comps if c["baseline"] == "bm25"]
        names = [c["system"].replace("hybrid_rrf_rerank_", "rerank ") for c in comps]
        deltas = [c["delta"] for c in comps]
        errs = [
            [c["delta"] - c["ci_low"] for c in comps],
            [c["ci_high"] - c["delta"] for c in comps],
        ]
        colors = [
            "#3a7d44" if c["ci_low"] > 0 else "#b23a48" if c["ci_high"] < 0 else "#888888"
            for c in comps
        ]
        ax.barh(names, deltas, xerr=errs, color=colors, capsize=3)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.invert_yaxis()
        ax.set_title(DATASETS[dataset])
        ax.set_xlabel("Δ nDCG@10 vs BM25 (95% CI)")
    fig.tight_layout()
    path = DOCS / "figures" / "ndcg_delta_vs_bm25.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


def update_readme(headline: list[str]) -> None:
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    before, rest = text.split(start)
    _, after = rest.split(end)
    readme.write_text(
        before + start + "\n" + "\n".join(headline) + "\n" + end + after,
        encoding="utf-8",
        newline="\n",
    )


def confirmation_section(root: Path = RESULTS) -> list[str]:
    """The three tests on the confirmation set (docs/EVAL_PROTOCOL.md, section 7), Holm-corrected
    together; [] until all three have run."""
    arxiv = root / "arxiv"
    paths = [
        arxiv / "confirm_fusion.json",
        arxiv / "gate" / "confirm_reweight.json",
        arxiv / "agent__confirm.json",
    ]
    if not all(p.is_file() for p in paths):
        return []
    fusion, gate, agent = (json.loads(p.read_text(encoding="utf-8")) for p in paths)
    test, diff = gate["test"], agent["agent_minus_pooled_citation_recall"]
    p_raw = [fusion["p_raw"], test["p_raw"], diff["p_raw"]]
    d, hits = fusion["difference"], fusion["hit@5"]
    recall = {s: m["citation_recall"] for s, m in agent["systems"].items()}
    found = [
        f"right paper in the top 5: {hits['weighted_0.5']:.3f} vs {hits['weighted_0.7']:.3f}, "
        f"{d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]",
        f"{test['wrong_removed']} of the {test['removed']} answers it removes are wrong, "
        f"{test['expected_at_random']:.1f} expected at random",
        f"right paper cited: {recall['agent']:.3f} vs {recall['pooled']:.3f}, "
        f"{diff['mean']:+.3f} [{diff['ci_low']:+.3f}, {diff['ci_high']:+.3f}]",
    ]
    names = [
        "Dense weight 0.5 vs 0.7",
        "Reweighted gate vs random removal",
        "Agent vs the same searches without an LLM",
    ]
    lines = [
        "# Confirmation tests on new questions",
        "",
        "Three choices made on earlier questions, each tested once on 297 new ones. "
        "p is Holm-corrected over the three.",
        "",
        "| Test | Result | p (raw) | p (Holm) |",
        "|---|---|---|---|",
    ]
    for name, result, raw, adjusted in zip(names, found, p_raw, holm(p_raw), strict=True):
        lines.append(f"| {name} | {result} | {fmt_p(raw)} | {fmt_p(adjusted)} |")
    lines += [
        "",
        "## Agent (local model, dense weight 0.5)",
        "",
        "`pooled` and `agent` search again only when the model abstains on the first search.",
        "",
        "| System | Right paper in the 5 sources | Right paper cited | Citation P | "
        "Abstains: answerable / unindexed / trap |",
        "|---|---|---|---|---|",
    ]
    for s, m in agent["systems"].items():
        ab = m["abstention"]
        lines.append(
            f"| {s} | {m['hit@5']:.3f} | {m['citation_recall']:.3f} | "
            f"{m['citation_precision']:.3f} | {ab['answerable']:.2f} / {ab['unindexed']:.2f} / "
            f"{ab['trap']:.2f} |"
        )
    runs = agent["agent_runs"]
    lines += [
        "",
        f"The agent ran on {runs['n']} questions: {runs['searches']:.1f} searches and "
        f"{runs['tool_calls']:.1f} steps on average, {runs['bad_calls']} bad tool call, "
        f"median {runs['seconds_p50']:.1f} s of model time.",
        "",
    ]
    return lines


def hybrid_vs_dense_section() -> list[str]:
    """Weighted hybrid against the best dense model alone, from the stored scores per query."""
    pairs = []
    for dataset, title in DATASETS.items():
        runs = load(dataset, "test")
        dense = max(
            (n for n in runs if n.startswith("dense")), key=lambda n: runs[n]["metrics"][PRIMARY]
        )
        a, b = (runs[n]["per_query"][PRIMARY] for n in ("hybrid_weighted", dense))
        x, y = [a[q] for q in sorted(b)], [b[q] for q in sorted(b)]
        ci = paired_bootstrap_ci(x, y, N_RESAMPLES, SEED)
        pairs.append((title, dense, ci, paired_randomization_test(x, y, N_RESAMPLES, SEED)))
    lines = [
        "## Weighted hybrid against the best dense model",
        "",
        "A post hoc test: done on 2026-12-27 from the stored scores, not planned before the runs. "
        "p is Holm-corrected over the three datasets.",
        "",
        "| Dataset | Best dense model | Δ nDCG@10 | 95% CI | p (raw) | p (Holm) |",
        "|---|---|---|---|---|---|",
    ]
    adjusted = holm([p for *_, p in pairs])
    for (title, dense, (mean, low, high), p), q in zip(pairs, adjusted, strict=True):
        lines.append(
            f"| {title} | {dense} | {mean:+.3f} | [{low:+.3f}, {high:+.3f}] | "
            f"{fmt_p(p)} | {fmt_p(q)} |"
        )
    return [*lines, ""]


def final_section(root: Path = RESULTS) -> list[str]:
    """The two tests on the final set (docs/EVAL_PROTOCOL.md, section 8) and the searches measured
    next to them; [] until all of these results exist."""
    arxiv = root / "arxiv"
    names = (
        "prompt_final",
        "retriever_final",
        "retriever_litsearch",
        "models_confirm",
        "models_guard",
        "demo_search_arxiv",
        "explore_rerank",
        "explore_weight",
        "explore_rerank_litsearch",
        "no_retrieval",
    )
    paths = [arxiv / f"{n}.json" for n in names]
    if not all(p.is_file() for p in paths):
        return []
    prompt, tuned, litsearch, specter, guard, demo, rerank, weight, rerank2, without = (
        json.loads(p.read_text(encoding="utf-8")) for p in paths
    )

    def diff(d: dict) -> str:
        return f"{d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"

    s = prompt["summary"]
    faith, hits = s["faithfulness"], tuned["hybrid_hit@5"]
    p_prompt, p_tuned = holm([faith["p"], hits["p"]])
    new, old = (tuned["systems"][f"hybrid_{n}"]["hit@5"] for n in ("tuned", "untuned"))
    lines = [
        "# Final tests on new questions",
        "",
        "Each run once, by rules written before (`docs/EVAL_PROTOCOL.md`, section 8). An LLM wrote "
        "the questions and the same LLM judged the claims. p is Holm-corrected over the two.",
        "",
        "| Test | Questions | New vs old | Difference | p (raw) | p (Holm) |",
        "|---|---|---|---|---|---|",
        f"| Citation prompt: faithfulness of `cite-check` vs `m3-v1` | {faith['n']} | "
        f"{faith['new']:.3f} vs {faith['old']:.3f} | {diff(faith['difference'])} | "
        f"{fmt_p(faith['p'])} | {fmt_p(p_prompt)} |",
        f"| Tuned search model: right paper in the top 5 | {tuned['n']} | {new:.3f} vs {old:.3f} | "
        f"{diff(hits['difference'])} | {fmt_p(hits['p'])} | {fmt_p(p_tuned)} |",
        "",
        "Decisions of 2026-12-27 (`docs/DECISIONS.md`): the prompt is used; the tuned model is "
        "not, because no gain was shown on questions written by researchers (below).",
        "",
        "Trap questions (a detail of the paper was changed), as the judge counts them:",
        "",
        "| Prompt | Refused | Noticed | Fell for it |",
        "|---|---|---|---|",
        *(
            f"| `{name}` | {t['refused']} | {t['noticed']} | {t['fell']} |"
            for name, t in s["traps"].items()
        ),
        "",
        "## With and without the papers",
        "",
        f"Is the answer right? {len(without['rows'])} used questions, graded by the LLM judge "
        "against the abstract each question was written from (`docs/EVAL_PROTOCOL.md`, "
        "section 11). Exploratory, and the questions favour retrieval.",
        "",
        "| Answers | Right | Wrong | No answer | Share right |",
        "|---|---|---|---|---|",
    ]
    labels = {
        "rag": "Local model, with the papers",
        "no_retrieval": "Local model, without",
        "strong_no_retrieval": "Gemini Flash Lite, without",
    }
    for arm, label in labels.items():
        c = without["summary"]["arms"][arm]
        share = c["correct"] / sum(c.values())
        lines.append(
            f"| {label} | {c['correct']} | {c['wrong']} | {c['none']} | {100 * share:.1f}% |"
        )
    helps = without["summary"]["primary"]
    lines += [
        "",
        f"Same model, with against without: {diff(helps['difference'])}, p {fmt_p(helps['p'])}.",
        "",
        "## Search models on questions written by researchers",
        "",
    ]
    base = litsearch["groups"]["author_specific"]
    other = specter["systems"]["specter3"]["author_specific"]
    w, rr = (x["groups"]["author_specific"] for x in (weight, rerank2))
    shown_none = w["difference"]["ci_low"] <= 0 <= w["difference"]["ci_high"]
    lines += [
        f"LitSearch, {base['n']} questions for a specific paper, recall@5 of the hybrid, each "
        "against the default `bge-base`. Another corpus than arXiv, and these questions had been "
        "used for other models before.",
        "",
        "| Search model | Recall@5 | Against `bge-base` | p |",
        "|---|---|---|---|",
        f"| `bge-base` (default) | {base['hybrid']['untuned']:.3f} | | |",
        f"| `bge-base`, tuned | {base['hybrid']['tuned']:.3f} | "
        f"{diff(base['hybrid']['difference'])} | {fmt_p(base['hybrid']['p'])} |",
        f"| SPECTER3 | {other['tuned']:.3f} | {diff(other['difference'])} | {fmt_p(other['p'])} |",
        f"| `bge-base` + bge-reranker-base | {rr['new']:.3f} | {diff(rr['difference'])} | "
        f"{fmt_p(rr['p'])} |",
        "",
        f"Dense weight on the same questions: {w['new']:.3f} with weight 0.5 and {w['old']:.3f} "
        f"with 0.7: {diff(w['difference'])}, p = {fmt_p(w['p'])}. "
        + ("No difference is shown." if shown_none else "The interval excludes 0."),
        "",
        "## Other searches on used arXiv questions",
        "",
        "Exploratory; p is raw unless marked.",
        "",
        "| Search | Questions | Right paper in the top 5 | Default search | Difference | p |",
        "|---|---|---|---|---|---|",
    ]
    a, d = guard["arxiv"], demo["hit@5"]
    lines += [
        f"| SPECTER3 hybrid | {a['n']} | {a['tuned']:.3f} | {a['untuned']:.3f} | "
        f"{diff(a['difference'])} | {fmt_p(a['p'])} |",
        f"| Demo search first planned (`bge-small`, RRF; not used) | {d['n']} | {d['demo']:.3f} | "
        f"{d['today']:.3f} | {diff(d['difference'])} | {fmt_p(d['p'])} |",
    ]
    for name, r in rerank["systems"].items():
        h = r["hit@5"]
        lines.append(
            f"| Default + {name.split('/')[-1]} | {h['n']} | {h['new']:.3f} | {h['old']:.3f} | "
            f"{diff(h['difference'])} | {fmt_p(h['p'])} (Holm {fmt_p(h['p_holm'])}) |"
        )
    lines.append("")
    return lines


def model_comparison_section(root: Path = RESULTS) -> list[str]:
    """M6 round 1 exploratory model and prompt comparison. [] if absent."""
    path = root / "arxiv" / "model_comparison.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    summary = data.get("summary")
    if not summary:
        return []
    arms = data["arms"]
    per_arm = summary["per_arm"]
    vs = summary["vs_arm1"]
    m_size = summary["holm_family_size"]

    lines = [
        "",
        "# M6 — Round 1 model and prompt comparison (exploratory)",
        "",
        "Exploratory comparison on the 318 questions and frozen 5 sources of "
        "`results/arxiv/prompt_final.json` (no judge in round 1; no default changes). "
        "Arm 4 changes both model and prompt (`m3-v1`), so this is a **model + prompt** "
        "comparison, not a pure model ablation. Exact-phrase trap refusal is **not comparable "
        "across prompts** because `cite-check` often corrects traps with citations instead of "
        "using the fixed refusal phrase.",
        "",
        "Latencies (p50 / p95 ms) include each backend's serving setup and are not a same-server "
        "speed comparison. Abstentions count as non-citing in other-paper citation rate; "
        "`only_gold` and citation recall guard against that.",
        "",
        "| Arm | Label | Status | Other-paper (222) | g+o / only wrong | Only gold (222) | "
        "Recall (240 / 222) | Gold-missing abs (18) | Uncited sent (macro / micro) | "
        "Unidx abs (31 / 8 flag) | Trap exact ref (39)* | p50 / p95 ms (server) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm_id in ("arm1", "arm2", "arm3", "arm4"):
        meta = arms.get(arm_id)
        if not meta:
            continue
        if meta.get("status") == "skipped":
            reason = meta.get("skipped_reason") or "skipped"
            lines.append(
                f"| {arm_id} | {meta.get('label', arm_id)} | skipped ({reason}) | "
                "– | – | – | – | – | – | – | – | – |"
            )
            continue
        if arm_id not in per_arm:
            continue
        m = per_arm[arm_id]
        gi = m["gold_in_sources"]
        ans = m["answerable"]
        gm = m["gold_missing"]
        us = m["uncited_sentences"]
        uni = m["unindexed"]
        uf = m["unindexed_flagged"]
        tr = m["trap"]
        lat = m["latency_ms"]
        p50 = f"{lat['p50']:.0f}" if lat.get("p50") is not None else "–"
        p95 = f"{lat['p95']:.0f}" if lat.get("p95") is not None else "–"
        lines.append(
            f"| {arm_id} | {meta.get('label', arm_id)} | completed | "
            f"{gi['other_paper_rate']:.3f} | {gi['gold_plus_other']} / {gi['only_wrong']} | "
            f"{gi['only_gold']}/{gi['n']} ({gi['only_gold_rate']:.3f}) | "
            f"{ans['citation_recall']:.3f} / {ans['gold_cited_given_hit']:.3f} | "
            f"{gm['abstained']}/{gm['n']} ({gm['abstention_rate']:.3f}) | "
            f"{_num(us['macro'])} / {_num(us['micro'])} | "
            f"{uni['abstained']}/{uni['n']} / {uf['abstained']}/{uf['n']} | "
            f"{tr['abstained']}/{tr['n']} | {p50} / {p95} ({lat.get('server_label', '')}) |"
        )

    lines += [
        "",
        f"Paired differences vs Arm 1 (`arm_x - arm_1`), 95% bootstrap CI (10,000 resamples), "
        f"Holm-corrected across {m_size} active candidate arm(s):",
        "",
        "| Arm | Other-paper diff [95% CI] | p | Holm p | Recall diff (222 / 240) | "
        "Eligible for round 2 | Notes |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm_id in ("arm2", "arm3", "arm4"):
        entry = vs.get(arm_id)
        if not entry:
            continue
        notes = "; ".join(entry.get("eligibility_reasons") or []) or "passed all rules"
        elig = "yes" if entry.get("eligible") else "no"
        if "primary" not in entry:
            lines.append(f"| {arm_id} | – | – | – | – | {elig} | {notes} |")
            continue
        pr = entry["primary"]
        d = pr["difference"]
        r222 = entry["citation_recall_222"]["difference"]["mean"]
        r240 = entry["citation_recall_240"]["difference"]["mean"]
        p_raw = "<0.001" if pr["p"] < 0.001 else f"{pr['p']:.4f}"
        p_holm = "<0.001" if pr["p_holm"] < 0.001 else f"{pr['p_holm']:.4f}"
        lines.append(
            f"| {arm_id} | {d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] | "
            f"{p_raw} | {p_holm} | {r222:+.3f} / {r240:+.3f} | {elig} | {notes} |"
        )

    post_hoc = summary.get("post_hoc") or {}
    if post_hoc:
        lines += [
            "",
            "## Post-hoc follow-up (outside Round 1 Holm family)",
            "",
            "Added after inspecting Round 1 results; reported separately with raw paired "
            "randomization `p` so Round 1's Holm family remains unchanged.",
            "",
            "| Arm | Label | Other-paper (222) | Only gold (222) | Recall (240 / 222) | "
            "Gold-missing abs (18) | Uncited sent (macro / micro) | Unidx abs (31 / 8 flag) | "
            "Trap exact ref (39)* | p50 / p95 ms (server) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for arm_id in post_hoc:
            meta = arms.get(arm_id) or {}
            m = per_arm[arm_id]
            gi = m["gold_in_sources"]
            ans = m["answerable"]
            gm = m["gold_missing"]
            us = m["uncited_sentences"]
            uni = m["unindexed"]
            uf = m["unindexed_flagged"]
            tr = m["trap"]
            lat = m["latency_ms"]
            p50 = f"{lat['p50']:.0f}" if lat.get("p50") is not None else "–"
            p95 = f"{lat['p95']:.0f}" if lat.get("p95") is not None else "–"
            lines.append(
                f"| {arm_id} | {meta.get('label', arm_id)} | "
                f"{gi['other_paper_rate']:.3f} ({gi['gold_plus_other']}/{gi['only_wrong']}) | "
                f"{gi['only_gold']}/{gi['n']} ({gi['only_gold_rate']:.3f}) | "
                f"{ans['citation_recall']:.3f} / {ans['gold_cited_given_hit']:.3f} | "
                f"{gm['abstained']}/{gm['n']} ({gm['abstention_rate']:.3f}) | "
                f"{_num(us['macro'])} / {_num(us['micro'])} | "
                f"{uni['abstained']}/{uni['n']} / {uf['abstained']}/{uf['n']} | "
                f"{tr['abstained']}/{tr['n']} | {p50} / {p95} ({lat.get('server_label', '')}) |"
            )
        lines += [
            "",
            "| Arm | Other-paper diff vs Arm 1 [95% CI] | Raw p | Recall diff (222 / 240) | "
            "Guardrails | Notes |",
            "|---|---|---|---|---|---|",
        ]
        for arm_id, ph in post_hoc.items():
            pr = ph["primary"]
            d = pr["difference"]
            r222 = ph["citation_recall_222"]["difference"]["mean"]
            r240 = ph["citation_recall_240"]["difference"]["mean"]
            p_raw = "<0.001" if pr["p"] < 0.001 else f"{pr['p']:.4f}"
            passed = "yes" if ph.get("passes_guardrails") else "no"
            notes = "; ".join(ph.get("guardrail_reasons") or []) or "passed all guardrails"
            lines.append(
                f"| {arm_id} | {d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] | "
                f"{p_raw} | {r222:+.3f} / {r240:+.3f} | {passed} | {notes} |"
            )

    broad = data.get("broad") or []
    if broad:
        lines += [
            "",
            "## 12 pre-committed broad questions (qualitative check, not a metric)",
            "",
            "Same 5 retrieved sources (`final_frozen.yaml`, `k_context = 5`), Arm 1 (`cite-check`) "
            "vs Arm 2 (`cite-check-scope`), all 12 shown in full.",
            "",
            "| ID | Category | Question | Arm 1 cited (#) | Arm 2 cited (#) "
            "| Arm 1 answer | Arm 2 answer |",
            "|---|---|---|---|---|---|---|",
        ]

        def _cell_text(s: str) -> str:
            return s.replace("|", "\\|").replace("\n", " ").strip()

        for item in broad:
            a1 = (item.get("answers") or {}).get("arm1") or {}
            a2 = (item.get("answers") or {}).get("arm2") or {}
            c1 = len(a1.get("cited") or [])
            c2 = len(a2.get("cited") or [])
            lines.append(
                f"| {item['qid']} | {item.get('category', '')} | "
                f"{_cell_text(item['question'])} | {c1} | {c2} | "
                f"{_cell_text(a1.get('text') or '–')} | {_cell_text(a2.get('text') or '–')} |"
            )

    return lines + [""]


def round2_comparison_section(root: Path = RESULTS) -> list[str]:
    """M6 round 2 confirmatory comparison on 240 unseen questions. [] if absent."""
    path = root / "arxiv" / "model_comparison_round2.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    summary = data.get("summary")
    if not summary:
        return []
    check = data.get("check") or {}
    if check and not check.get("passes"):
        return []
    cc = data.get("cross_check")
    pr = summary["primary"]
    d = pr["difference"]
    gr = summary["guardrails"]
    n_gi = summary["per_arm"]["arm1"]["n_gold_in"]
    p_str = "<0.001" if pr["p"] < 0.001 else f"{pr['p']:.4f}"
    status = "confirmed" if summary.get("confirmed_high_quality_option") else "not confirmed"
    rec_diff = gr.get("gold_cited_given_hit_diff", gr["citation_recall_222_diff"])
    rec_ok = gr.get("gold_cited_given_hit_ok", gr["citation_recall_222_ok"])

    lines = [
        "",
        "# M6 — Round 2 confirmatory comparison on 240 unseen questions (`m = 1`)",
        "",
        "Unseen slice `usable[240:480]` from `final_set.jsonl` (0 overlap with round 1 or earlier "
        "sets). Disclosure: section 8's retriever test evaluated these questions for **ranking "
        "only**, never answers, prompts, or judging. Local `qwen3.5-4b-awq` (`cite-check`) stays "
        "the local default; `gemini-3.5-flash-lite` (`cite-rule`) status: "
        f"**{status}** as the high-quality remote option.",
        "",
        f"**Primary (correctness, `n = {pr['n']}`):** Arm 4b `{pr['new']:.3f}` vs Arm 1 "
        f"`{pr['old']:.3f}`, diff `{d['mean']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]`, "
        f"`p = {p_str}`.",
        "",
        f"**Guardrails:** `gold_cited_given_hit` diff `{rec_diff:+.3f}` "
        f"(`{'ok' if rec_ok else 'fail'}`), macro uncited sentence diff "
        f"`{gr['uncited_macro_diff']:+.3f}` (`{'ok' if gr['uncited_macro_ok'] else 'fail'}`).",
        "",
        "| Arm | Label | Correct / Wrong / None / Unread | Other-paper (g+o / wrong) | Only gold | "
        f"Recall ({pr['n']} / {n_gi}) | Uncited macro | Gold-missing abs | Unnec. abs | "
        "p50 / p95 ms (server) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm_id in ("arm1", "arm4b"):
        meta = (data.get("arms") or {}).get(arm_id) or {}
        m = summary["per_arm"][arm_id]
        v = m["verdicts"]
        if m.get("gold_plus_other") is not None and m.get("only_wrong") is not None:
            other_cell = (
                f"{_num(m.get('other_paper_rate'))} ({m['gold_plus_other']} / {m['only_wrong']})"
            )
        else:
            other_cell = _num(m.get("other_paper_rate"))
        p50 = f"{m['p50_ms']:.0f}" if m.get("p50_ms") is not None else "–"
        p95 = f"{m['p95_ms']:.0f}" if m.get("p95_ms") is not None else None
        lat = f"{p50} / {p95}" if p95 is not None else p50
        lines.append(
            f"| {arm_id} | {meta.get('label', arm_id)} | "
            f"{v['correct']} / {v['wrong']} / {v['none']} / {v['unreadable']} | "
            f"{other_cell} | {m['only_gold']}/{m['n_gold_in']} | "
            f"{_num(m.get('citation_recall_240'))} / {_num(m.get('gold_cited_given_hit'))} | "
            f"{_num(m.get('uncited_macro'))} | {m['gold_missing_abs']}/{m['n_gold_missing']} | "
            f"{m['unnecessary_abs']} | {lat} ({m.get('server_label', '')}) |"
        )

    if check:
        lines += [
            "",
            f"Judge calibration (`{check.get('judge_model', '')}`, "
            f"passes={check.get('passes')}): planted errors rejected "
            f"`{check.get('planted_rejected')}/{check.get('planted_total')}`, right answers "
            f"accepted `{check.get('right_accepted')}/{check.get('right_total')}`.",
            "",
            "| Exam stratum | Passed / N |",
            "|---|---|",
        ]
        for st, val in (check.get("strata") or {}).items():
            lines.append(f"| `{st}` | {val['ok']} / {val['n']} |")

    if cc:
        parts = [
            f"Second-judge cross-check (`{cc.get('judge_model', '')}`, non-deciding audit, "
            f"**same family** as Arm 4b): `n = {cc.get('n_items')}`, agreement with Gemma "
            f"`{_num(cc.get('agreement_with_gemma'))}`"
        ]
        if cc.get("n_llm_judged") is not None:
            parts.append(
                f" (LLM-judged only, excluding local abstention short-circuits: "
                f"`n = {cc.get('n_llm_judged')}`, agreement "
                f"`{_num(cc.get('agreement_llm_judged'))}`)"
            )
        mq = cc.get("matched_disagreements")
        if mq:
            parts.append(
                f". Matched disagreements (`n = {mq.get('n_qids')}` questions): "
                f"Arm 4b `{mq.get('arm4b_correct')}/{mq.get('n_qids')}` vs Arm 1 "
                f"`{mq.get('arm1_correct')}/{mq.get('n_qids')}` correct "
                f"(agreement `{_num(mq.get('agreement_all'))}` overall, "
                f"`{_num(mq.get('agreement_llm_judged'))}` on `n = {mq.get('n_llm_judged')}` "
                "LLM-judged)"
            )
        parts.append(
            f". Per-arm sample counts (non-disagreement strata are sampled per arm, not paired): "
            f"Arm 4b `{cc.get('arm4b_correct')}/{cc.get('n_per_arm')}` vs Arm 1 "
            f"`{cc.get('arm1_correct')}/{cc.get('n_per_arm')}` correct."
        )
        lines += ["", "".join(parts)]

    return lines + [""]


def web_measurements(root: Path = RESULTS) -> dict:
    """What the web page shows next to its toggles: nDCG@10 of every measured setting on the BEIR
    test splits, and the answer metrics."""
    runs: dict[str, dict] = {}
    for dataset in DATASETS:
        for path in sorted((root / dataset / "test").glob("*.json")):
            r = json.loads(path.read_text(encoding="utf-8"))
            c = r["config"]
            settings = {
                "retriever": c["retrieval"]["method"],
                "dense_model": c["retrieval"]["dense_model"],
                "fusion": c["retrieval"]["fusion"],
                "dense_weight": c["retrieval"]["dense_weight"],
                "rerank_model": c["rerank"]["model"],
                "rewrite": (c.get("rewrite") or {}).get("mode", "none"),
            }
            run = runs.setdefault(path.stem, {"name": path.stem, "settings": settings, "ndcg": {}})
            run["ndcg"][dataset] = round(r["metrics"][PRIMARY], 4)
    answers = []
    faith = _ordered_generators(root / "arxiv" / "answers", "__test__faithfulness")
    for name, r in _ordered_generators(root / "arxiv" / "answers", "__test").items():
        m = r["metrics"]
        answers.append(
            {
                "generator": name,
                "model": r["generator"]["model"],
                "n": len(r["per_question"]),
                **{k: round(m[k], 4) for k in ("hit_rate", "citation_precision")},
                "faithfulness": round(faith[name]["faithfulness"]["answerable"]["mean"], 4),
            }
        )
    order = {n: i for i, n in enumerate(CONFIG_ORDER)}
    ordered = sorted(runs.values(), key=lambda r: (order.get(r["name"], len(order)), r["name"]))
    ingest = json.loads((root / "arxiv" / "ingest.json").read_text(encoding="utf-8"))
    return {
        "n_docs": ingest["n_kept"],  # of the corpus the answers were measured on
        "datasets": DATASETS,
        "runs": ordered,
        "answers": answers,
    }


def main() -> None:
    argparse.ArgumentParser(
        description=__doc__.splitlines()[0]
    ).parse_args()  # --help writes nothing
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1254
    sections, all_comps, headline = (
        [],
        {},
        [
            "| Dataset | BM25 nDCG@10 | Best config | Best nDCG@10 | Δ vs BM25 (95% CI) |",
            "|---|---|---|---|---|",
        ],
    )
    for dataset in DATASETS:
        runs = load(dataset, "test")
        if not runs:
            continue
        comps = compare(runs)
        all_comps[dataset] = comps
        sections += dataset_section(dataset, runs, comps)
        best = max(runs, key=lambda n: runs[n]["metrics"][PRIMARY])
        c = next(c for c in comps if c["system"] == best and c["baseline"] == "bm25")
        headline.append(
            f"| {DATASETS[dataset]} | {runs['bm25']['metrics'][PRIMARY]:.3f} | {best} | "
            f"{runs[best]['metrics'][PRIMARY]:.3f} | {c['delta']:+.3f} "
            f"[{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] |"
        )

    (RESULTS / "comparisons.json").write_text(
        json.dumps(all_comps, indent=1), encoding="utf-8", newline="\n"
    )
    fig = figure(all_comps)
    dev = [line for ds in DATASETS for line in dev_section(ds)]
    notes_path = DOCS / "RESULTS_NOTES.md"  # hand-written interpretation, included verbatim
    notes = (
        notes_path.read_text(encoding="utf-8").splitlines() + [""] if notes_path.exists() else []
    )
    out = [
        "# Results",
        "",
        "Generated by `scripts/make_report.py` from `results/*.json`. Do not edit by hand.",
        "",
        "# M1 — Retrieval ablations on BEIR (test splits)",
        "",
        f"![nDCG@10 deltas]({fig.relative_to(DOCS).as_posix()})",
        "",
        "Bars: green = 95% CI excludes 0, grey = includes 0. Colors are not Holm-corrected; "
        "the `*` in the tables is.",
        "",
        *notes,
        *sections,
        *hybrid_vs_dense_section(),
        "## Tuning on dev splits (used to pick the hybrid dense model and fusion weight)",
        "",
        *dev,
        *arxiv_section(),
    ]
    rewrite = [line for ds in DATASETS for line in rewrite_section(ds)]
    if rewrite:
        notes_m3 = DOCS / "RESULTS_NOTES_M3.md"  # hand-written, included verbatim
        lines = notes_m3.read_text(encoding="utf-8").splitlines() if notes_m3.exists() else []
        out += ["# M3 — Query rewriting ablation (test splits)", "", *lines, "", *rewrite]
    out += answers_section()
    out += gate_section()
    out += confirmation_section()
    out += final_section()
    out += model_comparison_section()
    out += round2_comparison_section()
    risk_coverage_figure()
    WEB_JSON.write_text(json.dumps(web_measurements(), indent=1), encoding="utf-8", newline="\n")
    (DOCS / "RESULTS.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    update_readme(headline)
    print("\n".join(headline))


if __name__ == "__main__":
    main()
