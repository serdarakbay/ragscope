"""The tuned retriever at less than full strength: the strongest one that BEIR allows.

    python scripts/scale_adapter.py --model cache/models/bge-base-lora-pilot-merged

Rule in docs/superpowers/specs/2026-12-25-m5-retriever-lora-design.md. Every weight is set between
the base model (strength 0) and the tuned one (1). Strengths are tried from the top on the BEIR dev
splits; the first that passes is saved to <model>-chosen. The others are not tried.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from check_beir import BASE, DEPTH, WEIGHT, top

from ragscope.data.beir import BEIR_IDS, load_dataset
from ragscope.eval.metrics import evaluate
from ragscope.eval.stats import paired_bootstrap_ci
from ragscope.retrieve.bm25 import BM25Retriever
from ragscope.retrieve.dense import PREFIXES
from ragscope.retrieve.hybrid import weighted

STRENGTHS, LIMIT = (0.7, 0.6, 0.5, 0.4, 0.3), -0.015


def between(base: dict, tuned: dict, strength: float) -> dict:
    """Weights at `strength` of the way from `base` to `tuned`; integer buffers stay as they are."""
    assert base.keys() == tuned.keys()
    return {
        k: b + strength * (tuned[k] - b) if b.is_floating_point() else b for k, b in base.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True, help="the merged tuned model")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    from sentence_transformers import SentenceTransformer

    base = SentenceTransformer(BASE, local_files_only=True, device="cpu").state_dict()
    tuned = SentenceTransformer(str(args.model), local_files_only=True, device="cpu").state_dict()
    sets = {}
    for name in BEIR_IDS:
        data = load_dataset(name, "dev")
        bm25 = BM25Retriever(data.docs)
        sets[name] = (data, [bm25.search(q.text, DEPTH) for q in data.queries.values()])

    def ndcg(strength: float, name: str) -> dict[str, list[float]]:
        data, sparse = sets[name]
        model = SentenceTransformer(BASE, local_files_only=True)
        model.load_state_dict(between(base, tuned, strength))
        model.half()
        ids, qids = list(data.docs), list(data.queries)
        docs = model.encode(
            [d.full_text for d in data.docs.values()], batch_size=64, normalize_embeddings=True
        )
        queries = model.encode(
            [PREFIXES[BASE][0] + q.text for q in data.queries.values()], normalize_embeddings=True
        )
        dense = [top(row, ids) for row in queries.astype(np.float32) @ docs.astype(np.float32).T]
        hybrid = [
            weighted([s, d], [1 - WEIGHT, WEIGHT]) for s, d in zip(sparse, dense, strict=True)
        ]
        out = {}
        for system, runs in (("dense", dense), ("hybrid", hybrid)):
            values = evaluate(data.qrels, dict(zip(qids, runs, strict=True)))["nDCG@10"]
            out[system] = [values[q] for q in qids]
        return out

    untuned = {name: ndcg(0.0, name) for name in sets}
    result: dict = {"limit": LIMIT, "chosen": None, "strengths": {}}
    for strength in STRENGTHS:
        rows = result["strengths"][str(strength)] = {}
        for name in sorted(sets, key=lambda n: len(sets[n][0].docs)):  # small sets first
            scores = ndcg(strength, name)
            rows[name] = {}
            for system, values in scores.items():
                mean, low, high = paired_bootstrap_ci(values, untuned[name][system])
                rows[name][system] = {
                    "untuned": float(np.mean(untuned[name][system])),
                    "scaled": float(np.mean(values)),
                    "difference": {"mean": mean, "ci_low": low, "ci_high": high},
                }
            losses = {s: round(r["difference"]["mean"], 4) for s, r in rows[name].items()}
            print(strength, name, losses, flush=True)
        if all(r["difference"]["mean"] >= LIMIT for row in rows.values() for r in row.values()):
            result["chosen"] = strength
            break
    print("chosen strength:", result["chosen"])
    out = args.results_dir / "arxiv" / "retriever_scaled_beir.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    if result["chosen"] is None:
        raise SystemExit(3)
    model = SentenceTransformer(BASE, local_files_only=True, device="cpu")
    model.load_state_dict(between(base, tuned, result["chosen"]))
    model.save_pretrained(str(args.model) + "-chosen")


if __name__ == "__main__":
    main()
