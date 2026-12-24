"""Retrieval quality check for CI: rerun one config and compare it with the committed result.

Exits 1 when a metric drops by more than the tolerance (or is missing). BM25 on SciFact is the
default because it needs no GPU, no model download and no Qdrant, and it is deterministic.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from ragscope.config import load_config
from ragscope.eval.runner import run_config

TOLERANCE = 0.005


def regressions(baseline: dict, fresh: dict, tolerance: float) -> list[str]:
    """Metrics of `baseline` that are missing from `fresh` or lower by more than `tolerance`."""
    return [m for m, v in baseline.items() if m not in fresh or fresh[m] < v - tolerance]


def table(title: str, baseline: dict, fresh: dict, failed: list[str]) -> str:
    lines = [
        f"### Retrieval check: {title}",
        "",
        "| Metric | Committed | This run | Status |",
        "|---|---|---|---|",
    ]
    for metric, value in baseline.items():
        now = f"{fresh[metric]:.4f}" if metric in fresh else "missing"
        status = "DROPPED" if metric in failed else "ok"
        lines.append(f"| {metric} | {value:.4f} | {now} | {status} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ablations/scifact/test/bm25.yaml")
    parser.add_argument("--baseline", default="results/scifact/test/bm25.json")
    parser.add_argument("--out", default="ci_results", help="where the fresh result is written")
    args = parser.parse_args(argv)

    cfg = load_config(Path(args.config))
    cfg.results_dir = Path(args.out)  # never overwrite the committed result
    fresh = json.loads(run_config(cfg).read_text(encoding="utf-8"))["metrics"]
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))["metrics"]
    failed = regressions(baseline, fresh, TOLERANCE)
    report = table(f"{cfg.dataset} {cfg.split}, {cfg.name}", baseline, fresh, failed)
    print(report)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as f:
            f.write(report)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
