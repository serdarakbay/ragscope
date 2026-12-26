"""Does the tuned dense model lose quality outside arXiv? BEIR dev splits, exact search.

    python scripts/check_beir.py --model cache/models/bge-base-lora-pilot

Merges the adapter into the base model first (<model>-merged), checks that the merged model gives
the same vectors, then compares nDCG@10 of dense search and of the hybrid at the server's weight.
Rule, written before the first run: stop if dense or hybrid loses more than 0.02 on any set. The
test splits stay unused until the final comparison.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ragscope.data.beir import BEIR_IDS, load_dataset
from ragscope.eval.metrics import evaluate
from ragscope.eval.stats import paired_bootstrap_ci
from ragscope.retrieve.bm25 import BM25Retriever
from ragscope.retrieve.dense import PREFIXES
from ragscope.retrieve.hybrid import weighted

BASE = "BAAI/bge-base-en-v1.5"
DEPTH, WEIGHT, LIMIT = 100, 0.5, -0.02


def merge(adapter: Path, out: Path) -> None:
    from peft import PeftModel
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(BASE, local_files_only=True)
    model[0].auto_model = PeftModel.from_pretrained(
        model[0].auto_model, str(adapter)
    ).merge_and_unload()
    model.save_pretrained(str(out))


def top(sims: np.ndarray, ids: list[str]) -> dict[str, float]:
    best = np.argsort(-sims)[:DEPTH]
    return {ids[n]: float(sims[n]) for n in best}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    from sentence_transformers import SentenceTransformer

    merged = args.model.with_name(args.model.name + "-merged")
    if not merged.is_dir():
        merge(args.model, merged)
    models = {
        "untuned": SentenceTransformer(BASE, local_files_only=True).half(),
        "tuned": SentenceTransformer(str(merged), local_files_only=True).half(),
    }
    probe = ["BM25 ranks documents by term frequency.", "A survey of graph neural networks."]
    with_adapter = SentenceTransformer(str(args.model), local_files_only=True).half()
    vectors = [
        m.encode(probe, normalize_embeddings=True)
        for m in (models["tuned"], with_adapter, models["untuned"])
    ]
    del with_adapter
    same, moved = ((vectors[0] * v).sum(axis=1).min() for v in vectors[1:])
    print(f"cosine merged/adapter {same:.4f}, merged/untuned {moved:.4f}", flush=True)
    assert same > 0.999 > moved, "the merged model is not the tuned one"

    prefix, result = PREFIXES[BASE][0], {}
    for name in BEIR_IDS:
        data = load_dataset(name, "dev")
        ids, qids = list(data.docs), list(data.queries)
        texts = [data.queries[q].text for q in qids]
        bm25 = BM25Retriever(data.docs)
        sparse = [bm25.search(t, DEPTH) for t in texts]
        ndcg: dict[str, dict[str, list[float]]] = {"dense": {}, "hybrid": {}}
        for label, model in models.items():
            docs = model.encode(
                [d.full_text for d in data.docs.values()],
                batch_size=64,
                normalize_embeddings=True,
                show_progress_bar=True,
            )
            queries = model.encode([prefix + t for t in texts], normalize_embeddings=True)
            runs = [top(row, ids) for row in queries.astype(np.float32) @ docs.astype(np.float32).T]
            fused = [
                weighted([s, d], [1 - WEIGHT, WEIGHT]) for s, d in zip(sparse, runs, strict=True)
            ]
            for system, ranking in (("dense", runs), ("hybrid", fused)):
                values = evaluate(data.qrels, dict(zip(qids, ranking, strict=True)))["nDCG@10"]
                ndcg[system][label] = [values[q] for q in qids]
        result[name] = {"n": len(qids)}
        for system, by in ndcg.items():
            diff, low, high = paired_bootstrap_ci(by["tuned"], by["untuned"])
            result[name][system] = {
                "untuned": float(np.mean(by["untuned"])),
                "tuned": float(np.mean(by["tuned"])),
                "difference": {"mean": diff, "ci_low": low, "ci_high": high},
            }
        print(name, json.dumps(result[name]), flush=True)
    ok = all(r[s]["difference"]["mean"] >= LIMIT for r in result.values() for s in ndcg)
    print("passes the rule:", ok)
    out = args.results_dir / "arxiv" / "retriever_pilot_beir.json"
    out.write_text(json.dumps({"passes": ok, "sets": result}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
