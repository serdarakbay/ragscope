"""Confirmation test 1 (docs/EVAL_PROTOCOL.md, section 7): dense weight 0.5 against 0.7 on arXiv.

Run once, on the confirmation set. The Holm correction over the three tests is applied when all
three are done; this script reports the raw p-value.
"""

import argparse
import json
from pathlib import Path

from ragscope.config import load_answer_eval_config, load_config
from ragscope.data.beir import load_dataset
from ragscope.eval.answers import load_items
from ragscope.eval.stats import paired_bootstrap_ci, paired_randomization_test
from ragscope.pipeline import Pipeline

NEW, CURRENT = 0.5, 0.7
N_RESAMPLES = 10_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/arxiv/confirm_set.yaml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    cfg = load_answer_eval_config(args.config)
    pipe_cfg = load_config(cfg.pipeline_config)
    pipeline = Pipeline(pipe_cfg, load_dataset(pipe_cfg.dataset, pipe_cfg.split))
    usable = load_items(cfg, "confirm", "confirm_set.jsonl")[1]
    items = [i for i in usable if i["type"] == "answerable"]

    base = pipe_cfg.retrieval
    systems = {
        f"weighted_{w}": base.model_copy(update={"fusion": "weighted", "dense_weight": w})
        for w in (NEW, CURRENT)
    } | {"bm25": base.model_copy(update={"method": "bm25"})}  # for context, not tested
    hits: dict[str, list[float]] = {}
    for name, retrieval in systems.items():
        hits[name] = []
        for i in items:
            top = pipeline.run(i["question"], retrieval, pipe_cfg.rerank, cfg.k_context).ranking
            hits[name].append(float(i["gold"] in list(top)[: cfg.k_context]))
    a, b = hits[f"weighted_{NEW}"], hits[f"weighted_{CURRENT}"]
    diff, low, high = paired_bootstrap_ci(a, b, N_RESAMPLES, cfg.seed)
    result = {
        "n_questions": len(items),
        "hit@5": {n: sum(h) / len(h) for n, h in hits.items()},
        "only_new_finds": sum(x > y for x, y in zip(a, b, strict=True)),
        "only_current_finds": sum(x < y for x, y in zip(a, b, strict=True)),
        "difference": {"mean": diff, "ci_low": low, "ci_high": high},
        "p_raw": paired_randomization_test(a, b, N_RESAMPLES, cfg.seed),
        "hits": {i["qid"]: {n: h[k] for n, h in hits.items()} for k, i in enumerate(items)},
    }
    out = args.results_dir / "arxiv" / "confirm_fusion.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(out, json.dumps({k: v for k, v in result.items() if k != "hits"}, indent=1))


if __name__ == "__main__":
    main()
