"""The BEIR half of the safety check for SPECTER3, on CPU machines (rule: ready-made models design doc).

    python cloud/beir_guard.py part <n>     encode part n with both models -> parts/
    python cloud/beir_guard.py final        put the parts together, compare the two hybrids
"""
import json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from check_beir import BASE, DEPTH, WEIGHT, evaluate, top
from check_litsearch import compare
from try_models import MAX_LOSS, SPECTER, TASK, paper_text

from ragscope.data.beir import BEIR_IDS, load_dataset
from ragscope.retrieve.bm25 import BM25Retriever
from ragscope.retrieve.dense import PREFIXES
from ragscope.retrieve.hybrid import weighted

SIZE, SIZES = 2500, {"scifact": 5183, "nfcorpus": 3633, "fiqa": 57638}
PARTS = [(name, start) for name, n in SIZES.items() for start in range(0, n, SIZE)]
MODELS = ("today", "specter3")


def load(label):
    import torch
    from sentence_transformers import SentenceTransformer

    if label == "today":
        return SentenceTransformer(BASE, device="cpu")
    model = SentenceTransformer(SPECTER, device="cpu", model_kwargs={"dtype": torch.float32})
    model.max_seq_length = 1024
    return model


def part(n, limit=None):
    name, start = PARTS[n]
    docs = list(load_dataset(name, "dev").docs.values())
    assert len(docs) == SIZES[name], (name, len(docs))
    docs = docs[start : start + SIZE][:limit]
    Path("parts").mkdir(exist_ok=True)
    for label in MODELS:
        began = time.time()
        texts = [d.full_text if label == "today" else paper_text(d) for d in docs]
        emb = load(label).encode(texts, batch_size=8, normalize_embeddings=True)
        assert np.isfinite(emb).all() and len(emb) == len(docs)
        np.save(f"parts/{name}__{label}__{start}.npy", emb.astype(np.float16))
        print(name, start, label, len(docs), f"{len(docs) / (time.time() - began):.2f} docs/s", flush=True)


def final():
    out = {}
    models = {label: load(label) for label in MODELS}
    prompts = {"today": PREFIXES[BASE][0], "specter3": f"Instruct: {TASK}\nQuery: "}
    for name in BEIR_IDS:
        data = load_dataset(name, "dev")
        ids, qids = list(data.docs), list(data.queries)
        texts = [data.queries[q].text for q in qids]
        bm25 = BM25Retriever(data.docs)
        sparse = [bm25.search(t, DEPTH) for t in texts]
        ndcg = {}
        for label, model in models.items():
            emb = np.vstack([np.load(f"parts/{name}__{label}__{s}.npy") for d, s in PARTS if d == name]).astype(np.float32)
            assert len(emb) == len(ids)
            q = model.encode([prompts[label] + t for t in texts], normalize_embeddings=True).astype(np.float32)
            dense = [top(row, ids) for row in q @ emb.T]
            runs = [weighted([s, d], [1 - WEIGHT, WEIGHT]) for s, d in zip(sparse, dense, strict=True)]
            for kind, ranking in (("dense", dense), ("hybrid", runs)):
                values = evaluate(data.qrels, dict(zip(qids, ranking, strict=True)))["nDCG@10"]
                ndcg[kind, label] = [values[i] for i in qids]
        out[name] = {"n": len(qids)} | {
            kind: compare(ndcg[kind, "specter3"], ndcg[kind, "today"]) for kind in ("dense", "hybrid")
        }
        print(name, json.dumps(out[name]), flush=True)
    result = {"passes": all(g["hybrid"]["difference"]["mean"] >= -MAX_LOSS for g in out.values()), "sets": out}
    print("passes:", result["passes"])
    Path("models_guard_beir.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "parts":
        print(json.dumps(list(range(len(PARTS)))))
    elif sys.argv[1] == "part":
        part(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else None)
    else:
        final()
