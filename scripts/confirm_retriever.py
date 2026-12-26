"""The tuned retriever on new questions (docs/EVAL_PROTOCOL.md, section 8, test 1). Run once.

    python scripts/confirm_retriever.py --model cache/models/bge-base-lora-pilot-merged-chosen

Exact search with the corpus vectors that scripts/compare_retrievers.py left in the model folder,
fusion weight 0.5 for both. Primary: hit@5 of the hybrid on all answerable questions. Then nDCG@10
on the BEIR test splits, where no set may lose more than 0.02. The arXiv part is saved before BEIR
starts. The decision after the Holm correction comes from scripts/final_decisions.py.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from check_beir import BASE, DEPTH, WEIGHT, top
from compare_retrievers import rank_of, scores

from ragscope.config import load_answer_eval_config, load_config
from ragscope.data.beir import BEIR_IDS, dataset_name, load_dataset
from ragscope.eval.answers import load_items
from ragscope.eval.metrics import evaluate
from ragscope.eval.stats import paired_bootstrap_ci, paired_randomization_test
from ragscope.retrieve.bm25 import BM25Retriever, load_or_build_bm25
from ragscope.retrieve.dense import PREFIXES, model_slug
from ragscope.retrieve.hybrid import weighted

LIMIT, SEED, BLOCK = -0.02, 42, 20_000


def difference(new: list[float], old: list[float]) -> dict:
    mean, low, high = paired_bootstrap_ci(new, old, seed=SEED)
    return {"mean": mean, "ci_low": low, "ci_high": high}


def verdict(hit: dict, beir: dict) -> bool:
    """Before Holm: the gain is clear (95% CI above 0) and no BEIR set suffers."""
    losses = [row[s]["difference"]["mean"] for row in beir.values() for s in ("dense", "hybrid")]
    return hit["difference"]["ci_low"] > 0 and min(losses) >= LIMIT


def hybrid(sparse: list[dict], dense: list[dict]) -> list[dict]:
    return [weighted([s, d], [1 - WEIGHT, WEIGHT]) for s, d in zip(sparse, dense, strict=True)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/arxiv/final_set.yaml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    out = args.results_dir / "arxiv" / "retriever_final.json"
    if out.is_file() and "new_default_before_holm" in out.read_text(encoding="utf-8"):
        raise SystemExit(f"the test is finished: {out}")
    from sentence_transformers import SentenceTransformer

    cfg = load_answer_eval_config(args.config)
    pipe_cfg = load_config(cfg.pipeline_config)
    cache, name = Path(pipe_cfg.cache_dir), dataset_name(pipe_cfg.dataset)
    models = {
        label: SentenceTransformer(source, local_files_only=True).half()
        for label, source in (("untuned", BASE), ("tuned", str(args.model)))
    }
    prefix = PREFIXES[BASE][0]

    data = load_dataset(pipe_cfg.dataset, pipe_cfg.split)
    ids = list(data.docs)
    items = [i for i in load_items(cfg, "final")[1] if i["type"] == "answerable"]
    questions, gold = [i["question"] for i in items], [i["gold"] for i in items]
    bm25, _ = load_or_build_bm25(data.docs, cache / "bm25" / name)
    sparse = [bm25.search(q, DEPTH) for q in questions]
    vectors = {
        "untuned": cache / "embeddings" / name / f"{model_slug(BASE)}.npy",
        "tuned": args.model / "corpus.npy",
    }
    ranks: dict[str, list[int | None]] = {
        "bm25": [rank_of(g, r) for g, r in zip(gold, sparse, strict=True)]
    }
    for label, model in models.items():
        q = model.encode([prefix + t for t in questions], normalize_embeddings=True)
        emb = np.load(vectors[label], mmap_mode="r")
        assert len(emb) == len(ids)
        sims = np.vstack([np.asarray(emb[n : n + BLOCK]) @ q.T for n in range(0, len(ids), BLOCK)])
        dense = [top(column, ids) for column in sims.T]
        for system, runs in (("dense", dense), ("hybrid", hybrid(sparse, dense))):
            ranks[f"{system}_{label}"] = [rank_of(g, r) for g, r in zip(gold, runs, strict=True)]
    hits = {k: [float(r is not None and r <= 5) for r in v] for k, v in ranks.items()}
    new, old = hits["hybrid_tuned"], hits["hybrid_untuned"]
    primary = {
        "difference": difference(new, old),
        "p": paired_randomization_test(new, old, seed=SEED),
        "only_tuned_finds": sum(a > b for a, b in zip(new, old, strict=True)),
        "only_untuned_finds": sum(a < b for a, b in zip(new, old, strict=True)),
    }
    systems = {k: scores(v) for k, v in ranks.items()}
    print(json.dumps({"n": len(items), "systems": systems, "hybrid_hit@5": primary}, indent=1))
    result = {
        "model": args.model.as_posix(),
        "n": len(items),
        "weight": WEIGHT,
        "systems": systems,
        "hybrid_hit@5": primary,
        "ranks": {i["qid"]: {k: v[n] for k, v in ranks.items()} for n, i in enumerate(items)},
    }
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")

    beir = {}
    for name in BEIR_IDS:
        data = load_dataset(name, "test")
        ids, qids = list(data.docs), list(data.queries)
        texts = [data.queries[q].text for q in qids]
        bm25 = BM25Retriever(data.docs)
        sparse = [bm25.search(t, DEPTH) for t in texts]
        values: dict[str, dict[str, list[float]]] = {"dense": {}, "hybrid": {}}
        for label, model in models.items():
            docs = model.encode(
                [d.full_text for d in data.docs.values()], batch_size=64, normalize_embeddings=True
            )
            q = model.encode([prefix + t for t in texts], normalize_embeddings=True)
            dense = [top(row, ids) for row in q.astype(np.float32) @ docs.astype(np.float32).T]
            for system, runs in (("dense", dense), ("hybrid", hybrid(sparse, dense))):
                ndcg = evaluate(data.qrels, dict(zip(qids, runs, strict=True)))["nDCG@10"]
                values[system][label] = [ndcg[i] for i in qids]
        beir[name] = {"n": len(qids)} | {
            s: {k: float(np.mean(x)) for k, x in v.items()}
            | {"difference": difference(v["tuned"], v["untuned"])}
            for s, v in values.items()
        }
        print(name, json.dumps(beir[name]), flush=True)

    result |= {"beir_test_ndcg@10": beir, "new_default_before_holm": verdict(primary, beir)}
    print("tuned model passes, before Holm:", result["new_default_before_holm"])
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
