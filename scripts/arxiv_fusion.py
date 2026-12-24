"""Which first-stage setting finds the right arXiv paper? Selection only, no test questions.

The server's fusion weight (dense 0.7) and dense model were tuned on BEIR and carried over. A look
at the M3 test questions on 2026-12-24 showed BM25 alone with hit@5 0.92 against 0.82 for that
setting. This script chooses a setting on questions that no test uses.

Rule, written before the first run:
- questions: the answerable ones of the calibration set and of the M3 dev slice;
- settings: BM25, dense, RRF, and weighted fusion with dense weight 0.1 to 0.9 in steps of 0.1;
- choose the highest hit@5 (the `/ask` context size); ties go to the higher MRR@10, then to the
  setting nearest the current one;
- the choice counts only if it beats the current setting on a new test set (paired test there).

The questions were written by an LLM from the abstract of the paper to be found, so they share its
words. That favours BM25; real questions may not.
"""

import argparse
import json
from pathlib import Path

from ragscope.config import RetrievalConfig, load_answer_eval_config, load_config
from ragscope.data.beir import load_dataset
from ragscope.eval.answers import load_calib_items, load_items
from ragscope.eval.stats import paired_bootstrap_ci
from ragscope.pipeline import Pipeline

WEIGHTS = [round(0.1 * i, 1) for i in range(1, 10)]
CURRENT = "weighted_0.7"


def settings(base: RetrievalConfig) -> dict[str, RetrievalConfig]:
    """Every setting in tie-break order: nearest to the current weight first."""
    weighted = sorted(WEIGHTS, key=lambda w: (abs(w - 0.7), w))
    out = {
        f"weighted_{w}": base.model_copy(update={"fusion": "weighted", "dense_weight": w})
        for w in weighted
    }
    out["rrf"] = base.model_copy(update={"fusion": "rrf"})
    out["dense"] = base.model_copy(update={"method": "dense"})
    out["bm25"] = base.model_copy(update={"method": "bm25"})
    return out


def summarize(ranks: dict[str, list[int | None]]) -> dict[str, dict]:
    """hit@5 and MRR@10 per setting from the rank of the right paper (None: not in the top 10)."""
    return {
        name: {
            "hit@5": sum(r is not None and r <= 5 for r in rs) / len(rs),
            "mrr@10": sum(1 / r for r in rs if r is not None) / len(rs),
        }
        for name, rs in ranks.items()
    }


def choose(summary: dict[str, dict]) -> str:
    return max(summary, key=lambda n: (summary[n]["hit@5"], summary[n]["mrr@10"]))  # first on ties


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/arxiv/answer_eval.yaml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--dense-model", help="default: the server's")
    args = parser.parse_args()
    cfg = load_answer_eval_config(args.config)
    pipe_cfg = load_config(cfg.pipeline_config)
    if args.dense_model:
        pipe_cfg.retrieval.dense_model = args.dense_model
    pipeline = Pipeline(pipe_cfg, load_dataset(pipe_cfg.dataset, pipe_cfg.split))

    items = [
        i for i in load_calib_items(cfg) + load_items(cfg, "dev")[1] if i["type"] == "answerable"
    ]
    ranks: dict[str, list[int | None]] = {}
    for name, retrieval in settings(pipe_cfg.retrieval).items():
        ranks[name] = []
        for item in items:
            top = list(pipeline.run(item["question"], retrieval, pipe_cfg.rerank, 10).ranking)
            ranks[name].append(top.index(item["gold"]) + 1 if item["gold"] in top else None)

    summary = summarize(ranks)
    chosen = choose(summary)
    hits = {n: [float(r is not None and r <= 5) for r in rs] for n, rs in ranks.items()}
    diff, low, high = paired_bootstrap_ci(hits[chosen], hits[CURRENT], 10_000, cfg.seed)
    result = {
        "n_questions": len(items),
        "dense_model": pipe_cfg.retrieval.dense_model,
        "settings": summary,
        "current": CURRENT,
        "chosen": chosen,
        # in-sample: the chosen setting was picked on these same questions
        "chosen_minus_current_hit@5": {"mean": diff, "ci_low": low, "ci_high": high},
        "ranks": {i["qid"]: {n: rs[k] for n, rs in ranks.items()} for k, i in enumerate(items)},
    }
    slug = pipe_cfg.retrieval.dense_model.split("/")[-1]
    out = args.results_dir / "arxiv" / f"fusion_selection__{slug}.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(out, len(items), "questions; chosen:", chosen, result["chosen_minus_current_hit@5"])
    for name, m in sorted(summary.items(), key=lambda kv: -kv[1]["hit@5"]):
        print(f"{name:14s} hit@5 {m['hit@5']:.3f}  mrr@10 {m['mrr@10']:.3f}")


if __name__ == "__main__":
    main()
