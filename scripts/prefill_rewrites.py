"""Fill the LLM disk cache with the ablation's query rewrites, several requests at a time.

`eval-retrieval --rewrite` asks for the rewrites one query at a time (concurrency 1), which
leaves vLLM's batching unused. This script makes the same calls (same client, prompts and
cache keys) with `--workers` in flight, so the later `eval-retrieval` runs read every rewrite
from the cache. The cached `seconds` of each rewrite were then measured under concurrency, so
the rewrite-stage latency of those runs is not a concurrency-1 number (see DECISIONS, M3).

    uv run python scripts/prefill_rewrites.py --llm-config configs/llm/vllm.yaml
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ragscope.config import RewriteConfig, load_config, load_llm_config
from ragscope.data.beir import load_dataset
from ragscope.llm import LLMClient, make_client
from ragscope.rewrite import REWRITE_MODES, rewrite_query

DATASETS = ["scifact", "nfcorpus", "fiqa"]


def prefill(llm: LLMClient, texts: list[str], mode: str, n_variants: int, workers: int) -> int:
    """Rewrite every text with `workers` calls in flight; return the number of fallbacks."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda t: rewrite_query(llm, t, mode, n_variants), texts))
    return sum(r.fallback for r in results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--llm-config", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    args = parser.parse_args()

    n_variants = RewriteConfig().n_variants  # what eval-retrieval --rewrite uses
    for name in args.datasets:
        cfg = load_config(Path("configs/ablations") / name / "test" / "bm25.yaml")
        dataset = load_dataset(cfg.dataset, cfg.split)
        llm = make_client(load_llm_config(args.llm_config), cfg.cache_dir)
        texts = [dataset.queries[qid].text for qid in sorted(dataset.queries)]
        for mode in (m for m in REWRITE_MODES if m != "none"):
            start = time.perf_counter()
            fallbacks = prefill(llm, texts, mode, n_variants, args.workers)
            print(
                f"{name} {mode}: {len(texts)} queries, {fallbacks} fallbacks, "
                f"{time.perf_counter() - start:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
