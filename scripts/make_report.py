"""Build docs/RESULTS.md, docs/figures/*.png and the README headline table from results/*.json.

    uv run python scripts/make_report.py

Primary metric: nDCG@10. Each dataset's comparisons (every config vs BM25, and each reranker vs
the hybrid RRF run it reranks) get a paired bootstrap 95% CI on the mean per-query difference,
a paired randomization-test p-value, and Holm correction across that dataset's comparisons.
"""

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


def load(dataset: str, split: str) -> dict[str, dict]:
    folder = RESULTS / dataset / split
    # `<cfg>__<mode>.json` are rewrite runs; they get their own section, not a baseline row.
    runs = {
        p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in folder.glob("*.json")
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
    runs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")}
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
        "| Config | Mode | Rewrite p50 / p95 (ms) | Fallbacks |",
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
        "These latencies are cache-read time when the run was served from the LLM disk cache; "
        "only a cold run measures LLM latency.",
        "",
    ]
    return lines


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


def main() -> None:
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

    (RESULTS / "comparisons.json").write_text(json.dumps(all_comps, indent=1), encoding="utf-8")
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
        "## Tuning on dev splits (used to pick the hybrid dense model and fusion weight)",
        "",
        *dev,
        *arxiv_section(),
    ]
    rewrite = [line for ds in DATASETS for line in rewrite_section(ds)]
    if rewrite:
        out += ["# M3 — Query rewriting ablation (test splits)", "", *rewrite]
    (DOCS / "RESULTS.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    update_readme(headline)
    print("\n".join(headline))


if __name__ == "__main__":
    main()
