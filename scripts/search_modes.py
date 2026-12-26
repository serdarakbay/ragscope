"""What does the server lose by searching the HNSW index? (docs/EVAL_PROTOCOL.md, section 10)

    python scripts/search_modes.py                                   # bge-base, all settings
    python scripts/search_modes.py --model allenai/specter3-base     # the same for SPECTER3

Needs Qdrant with the arXiv collection of the model. Quality on the 378 used questions, time on the
200 latency queries, one at a time.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ragscope.config import load_config
from ragscope.data.arxiv import ARXIV_DIR

MODES = {
    "default": {},
    "ef256": {"hnsw_ef": 256},
    "ef512": {"hnsw_ef": 512},
    "exact": {"exact": True},
}
MAX_LOSS, MIN_OVERLAP, MAX_P95_MS = 0.005, 0.98, 150


def overlap(ranked: list[list[str]], exact: list[list[str]]) -> float:
    """The mean share of the exact list that the other list has too."""
    return float(
        np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(ranked, exact, strict=True)])
    )


def choose(rows: dict[str, dict]) -> str:
    """`rows` in the order of preference; the last one is exact search."""
    fast = {m: r for m, r in rows.items() if r["p95_ms"] <= MAX_P95_MS}
    for mode, r in fast.items():
        lost = rows["exact"]["hybrid_hit@5"] - r["hybrid_hit@5"]
        if lost <= MAX_LOSS + 1e-9 and r["hybrid_overlap@5"] >= MIN_OVERLAP:
            return mode
    return max(fast or rows, key=lambda m: rows[m]["hybrid_overlap@5"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--config", type=Path, default=Path("configs/arxiv/final_frozen.yaml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    from try_models import used_questions

    from ragscope.data.beir import load_dataset
    from ragscope.pipeline import Pipeline

    cfg = load_config(args.config)
    r = cfg.retrieval.model_copy(update={"dense_model": args.model})
    cfg = cfg.model_copy(update={"retrieval": r})
    pipeline = Pipeline(cfg, load_dataset(cfg.dataset, cfg.split), read_only=True)
    index, items = pipeline.indexes[args.model], used_questions()
    lines = (ARXIV_DIR / "latency_queries.jsonl").read_text("utf-8").splitlines()
    slow = [json.loads(x)["text"] for x in lines]
    pipeline.warm_up()

    found, rows = {}, {}
    for mode, params in MODES.items():
        index.params = params
        for text in slow[:20]:  # the first searches read the disk
            pipeline.run(text, r, cfg.rerank, cfg.k)
        runs = [
            pipeline.run(i["question"], r, cfg.rerank, cfg.k, trace_depth=100).stages for i in items
        ]
        ms = []
        for text in slow:
            start = time.perf_counter()
            pipeline.run(text, r, cfg.rerank, cfg.k)
            ms.append((time.perf_counter() - start) * 1000)
        found[mode] = {s: [[d for d, _ in run[s]] for run in runs] for s in ("dense", "fused")}
        rows[mode] = {
            "p50_ms": round(float(np.percentile(ms, 50)), 1),
            "p95_ms": round(float(np.percentile(ms, 95)), 1),
        }
        print(mode, rows[mode], flush=True)
    for mode, row in rows.items():
        for name, stage in (("dense", "dense"), ("hybrid", "fused")):
            ranked = found[mode][stage]
            hits = [i["gold"] in run[:5] for i, run in zip(items, ranked, strict=True)]
            row[f"{name}_hit@5"] = sum(hits) / len(hits)
            for k in (5, 10):
                exact = [x[:k] for x in found["exact"][stage]]
                row[f"{name}_overlap@{k}"] = overlap([x[:k] for x in ranked], exact)
    result = {"model": args.model, "n": len(items), "settings": rows, "chosen": choose(rows)}
    print(json.dumps(result, indent=1))
    out = args.results_dir / "arxiv" / f"search_modes__{args.model.split('/')[-1]}.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
