"""Two gaps in the search numbers, on used questions (docs/EVAL_PROTOCOL.md, section 12).

python scripts/explore_search.py rerank    # the two rerankers of the page on arXiv; Qdrant, GPU
python scripts/explore_search.py weight    # dense weight 0.5 against 0.7 on LitSearch; GPU
python scripts/explore_search.py rerank-litsearch    # the larger reranker there; GPU
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from check_litsearch import group, read, recall
from confirm_prompt import compare

from ragscope.eval.stats import holm, paired_randomization_test

TOP_N, NEW, OLD = 50, 0.5, 0.7


def ranks(golds: list[str], rankings: list[dict[str, float]]) -> list[int]:
    """The place of the right paper, 0 when it is missing."""
    return [
        list(run).index(gold) + 1 if gold in run else 0
        for gold, run in zip(golds, rankings, strict=True)
    ]


def paired(new: list[float], old: list[float]) -> dict:
    return compare(new, old) | {"p": paired_randomization_test(new, old)}


def rerank_result(places: dict[str, list[int]]) -> dict:
    """`places[system]`: the rank of the right paper per question; the baseline is `none`."""
    hit = {s: [float(0 < p <= 5) for p in v] for s, v in places.items()}
    mrr = {s: [1 / p if 0 < p <= 10 else 0.0 for p in v] for s, v in places.items()}
    out = {
        s: {"hit@5": paired(hit[s], hit["none"]), "mrr@10": paired(mrr[s], mrr["none"])}
        for s in places
        if s != "none"
    }
    for row, p in zip(out.values(), holm([r["hit@5"]["p"] for r in out.values()]), strict=True):
        row["hit@5"]["p_holm"] = p
    return out


def rerank(config: Path) -> dict:
    from try_models import used_questions

    from ragscope.config import load_config
    from ragscope.data.beir import load_dataset
    from ragscope.pipeline import Pipeline
    from ragscope.rerank.cross_encoder import RERANK_MODELS, CrossEncoderReranker

    cfg = load_config(config)
    pipeline = Pipeline(cfg, load_dataset(cfg.dataset, cfg.split), read_only=True)
    items = used_questions()
    golds = [i["gold"] for i in items]

    def fused(question: str) -> list:
        run = pipeline.run(question, cfg.retrieval, cfg.rerank, cfg.k, trace_depth=100)
        return run.stages["fused"]

    found = [dict(fused(i["question"])) for i in items]
    places, ms = {"none": ranks(golds, found)}, {}
    for name in RERANK_MODELS:
        model = CrossEncoderReranker(name)
        model.rerank(items[0]["question"], found[0], pipeline.docs, TOP_N)  # warm-up
        reranked, times = [], []
        for item, run in zip(items, found, strict=True):
            start = time.perf_counter()
            reranked.append(model.rerank(item["question"], run, pipeline.docs, TOP_N))
            times.append((time.perf_counter() - start) * 1000)
        places[name], ms[name] = ranks(golds, reranked), round(float(np.median(times)), 1)
        print(name, "done", flush=True)
    return {"n": len(items), "systems": rerank_result(places), "added_ms_p50": ms, "ranks": places}


def litsearch(data: Path):
    """Its searcher and its questions."""
    from try_models import Searcher

    from ragscope.data.dataset import Doc

    docs = {
        str(p["corpusid"]): Doc(str(p["corpusid"]), p["title"] or "", p["abstract"] or "")
        for p in read(data / "corpus.jsonl")
    }
    return Searcher(docs, "litsearch"), read(data / "queries.jsonl")


def by_group(rows: list[dict], new: list[dict], old: list[dict]) -> dict:
    """Recall@5 (one paper wanted) or @20 (broad) of two lists of rankings, per question group."""

    def values(runs: list[dict]) -> list[float]:
        return [
            recall([str(g) for g in r["corpusids"]], run, 5 if r["specificity"] else 20)
            for r, run in zip(rows, runs, strict=True)
        ]

    a, b, groups = values(new), values(old), {}
    for name in ("author_specific", "author_broad", "llm_specific", "llm_broad"):
        at = [n for n, r in enumerate(rows) if group(r) == name]
        new_values, old_values = [a[n] for n in at], [b[n] for n in at]
        groups[name] = paired(new_values, old_values) | {
            "values": {"new": new_values, "old": old_values}
        }
    return groups


def weight(data: Path) -> dict:
    search, rows = litsearch(data)
    new, old = (search.first_stage("today", [r["query"] for r in rows], w) for w in (NEW, OLD))
    return {"new_weight": NEW, "old_weight": OLD, "groups": by_group(rows, new, old)}


def rerank_litsearch(data: Path) -> dict:
    from ragscope.rerank.cross_encoder import CrossEncoderReranker

    search, rows = litsearch(data)
    runs = search.first_stage("today", [r["query"] for r in rows])
    model = CrossEncoderReranker("BAAI/bge-reranker-base")
    new = [
        model.rerank(r["query"], run, search.docs, TOP_N) for r, run in zip(rows, runs, strict=True)
    ]
    return {"reranker": model.name, "top_n": TOP_N, "groups": by_group(rows, new, runs)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("rerank", "weight", "rerank-litsearch"))
    parser.add_argument("--config", type=Path, default=Path("configs/arxiv/final_frozen.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data/raw/litsearch"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.step == "rerank":
        result = rerank(args.config)
    else:
        result = {"weight": weight, "rerank-litsearch": rerank_litsearch}[args.step](args.data)
    for name, g in result.get("groups", result.get("systems")).items():
        print(name, json.dumps({k: v for k, v in g.items() if k != "values"}))
    out = args.results_dir / "arxiv" / f"explore_{args.step.replace('-', '_')}.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
