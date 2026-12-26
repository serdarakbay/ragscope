"""Tuned against untuned dense model on questions used before (pilot rule in the design doc).

    python scripts/compare_retrievers.py --model cache/models/bge-base-lora-pilot

Encodes the whole corpus with the tuned model once (kept as <model>/corpus.npy), searches both
models exactly, chooses a fusion weight for each on the calibration and dev questions and compares
the two hybrids on the confirmation questions.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ragscope.config import load_answer_eval_config, load_config
from ragscope.data.beir import dataset_name, load_dataset
from ragscope.eval.answers import load_calib_items, load_items
from ragscope.eval.stats import paired_bootstrap_ci
from ragscope.retrieve.bm25 import load_or_build_bm25
from ragscope.retrieve.dense import PREFIXES, model_slug
from ragscope.retrieve.hybrid import weighted

BASE = "BAAI/bge-base-en-v1.5"
WEIGHTS = [round(0.1 * i, 1) for i in range(1, 10)]


def rank_of(gold: str, ranking: dict[str, float]) -> int | None:
    top = list(ranking)[:10]
    return top.index(gold) + 1 if gold in top else None


def scores(ranks: list[int | None]) -> dict[str, float]:
    return {
        "hit@5": sum(r is not None and r <= 5 for r in ranks) / len(ranks),
        "mrr@10": sum(1 / r for r in ranks if r) / len(ranks),
    }


def choose_weight(by_weight: dict[float, dict[str, float]]) -> float:
    """Highest hit@5, then MRR@10, then the weight nearest to 0.5."""
    return max(by_weight, key=lambda w: (*by_weight[w].values(), -abs(w - 0.5)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--configs", type=Path, default=Path("configs/arxiv"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--name", default="retriever_pilot", help="of the result file")
    args = parser.parse_args()
    import torch
    from sentence_transformers import SentenceTransformer

    cfg = load_answer_eval_config(args.configs / "answer_eval.yaml")
    confirm_cfg = load_answer_eval_config(args.configs / "confirm_set.yaml")
    pipe_cfg = load_config(cfg.pipeline_config)
    data = load_dataset(pipe_cfg.dataset, pipe_cfg.split)
    ids, name, cache = list(data.docs), dataset_name(pipe_cfg.dataset), Path(pipe_cfg.cache_dir)
    groups = {
        "choice": load_calib_items(cfg) + load_items(cfg, "dev")[1],
        "check": load_items(confirm_cfg, "confirm", "confirm_set.jsonl")[1],
    }
    groups = {g: [i for i in items if i["type"] == "answerable"] for g, items in groups.items()}
    questions = [i["question"] for items in groups.values() for i in items]
    depth = pipe_cfg.retrieval.candidates
    prefix = PREFIXES[BASE][0]

    corpus_files = {
        "untuned": cache / "embeddings" / name / f"{model_slug(BASE)}.npy",
        "tuned": args.model / "corpus.npy",
    }
    dense: dict[str, list[dict[str, float]]] = {}
    for label, source in (("untuned", BASE), ("tuned", str(args.model))):
        model = SentenceTransformer(source, local_files_only=True)
        if torch.cuda.is_available():
            model.half()
        if not corpus_files[label].is_file():
            texts = [d.full_text for d in data.docs.values()]
            emb = model.encode(
                texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True
            )
            np.save(corpus_files[label], emb.astype(np.float32))
        q = model.encode([prefix + t for t in questions], normalize_embeddings=True)
        emb = np.load(corpus_files[label], mmap_mode="r")
        assert len(emb) == len(ids)
        sims = np.vstack(
            [np.asarray(emb[n : n + 20_000]) @ q.T for n in range(0, len(ids), 20_000)]
        )
        dense[label] = []
        for column in sims.T.astype(np.float32):
            top = np.argpartition(-column, depth)[:depth]
            top = top[np.argsort(-column[top])]
            dense[label].append({ids[n]: float(column[n]) for n in top})
        del model
    bm25, _ = load_or_build_bm25(data.docs, cache / "bm25" / name)
    sparse = [bm25.search(t, depth) for t in questions]

    result: dict = {"n": {g: len(i) for g, i in groups.items()}, "systems": {}}
    hits, start = {}, 0
    ranks: dict[str, dict[str, dict]] = {}
    for g, items in groups.items():
        span = range(start, start + len(items))
        start += len(items)
        gold = [i["gold"] for i in items]
        ranks[g] = {}
        for label in dense:
            ranks[g][label] = {
                "dense": [rank_of(x, dense[label][n]) for x, n in zip(gold, span, strict=True)]
            } | {
                w: [
                    rank_of(x, weighted([sparse[n], dense[label][n]], [1 - w, w]))
                    for x, n in zip(gold, span, strict=True)
                ]
                for w in WEIGHTS
            }
        ranks[g]["bm25"] = {
            "bm25": [rank_of(x, sparse[n]) for x, n in zip(gold, span, strict=True)]
        }
        result["systems"][g] = {
            label: {str(k): scores(r) for k, r in by.items()} for label, by in ranks[g].items()
        }
    chosen = {
        label: choose_weight({w: scores(ranks["choice"][label][w]) for w in WEIGHTS})
        for label in dense
    }
    for label, w in chosen.items():
        hits[label] = [float(r is not None and r <= 5) for r in ranks["check"][label][w]]
    a, b = hits["tuned"], hits["untuned"]
    diff, low, high = paired_bootstrap_ci(a, b, 10_000, cfg.seed)
    result |= {
        "chosen_weight": chosen,
        "difference_hit@5": {"mean": diff, "ci_low": low, "ci_high": high},
        "only_tuned_finds": sum(x > y for x, y in zip(a, b, strict=True)),
        "only_untuned_finds": sum(x < y for x, y in zip(a, b, strict=True)),
        "go": diff >= 0.02,
    }
    out = args.results_dir / "arxiv" / f"{args.name}.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    for g in groups:
        for label, w in chosen.items():
            print(g, label, "dense", result["systems"][g][label]["dense"],
                  f"hybrid {w}", result["systems"][g][label][str(w)])  # fmt: skip
        print(g, "bm25", result["systems"][g]["bm25"]["bm25"])
    print(json.dumps({k: v for k, v in result.items() if k != "systems"}, indent=1))


if __name__ == "__main__":
    main()
