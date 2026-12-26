"""Is the search of the public demo good enough? (docs/EVAL_PROTOCOL.md, section 9)

    python scripts/check_demo_search.py litsearch    # needs scripts/get_litsearch.py, runs anywhere

bge-small with RRF (configs/demo/serve.yaml) against the server's default, bge-base with weighted
fusion at 0.5. Exact search. Corpus vectors are kept in cache/demo_search, so a stopped run goes on.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from check_beir import BASE, DEPTH, WEIGHT, top
from check_litsearch import compare, group, read, recall

from ragscope.data.dataset import Doc
from ragscope.retrieve.bm25 import BM25Retriever
from ragscope.retrieve.dense import PREFIXES
from ragscope.retrieve.hybrid import rrf, weighted

SMALL = "BAAI/bge-small-en-v1.5"
GROUPS, MAX_LOSS, BLOCK = ("llm_specific", "llm_broad"), 0.03, 5_000


def dense_runs(name: str, docs: dict[str, Doc], questions: list[str], cache: Path) -> list[dict]:
    from sentence_transformers import SentenceTransformer

    model, ids = SentenceTransformer(name), list(docs)
    texts = [d.full_text for d in docs.values()]
    cache.mkdir(parents=True, exist_ok=True)
    blocks = []
    for start in range(0, len(texts), BLOCK):
        path = cache / f"{name.split('/')[-1]}__{start}.npy"
        if not path.is_file():
            batch = texts[start : start + BLOCK]
            np.save(path, model.encode(batch, batch_size=32, normalize_embeddings=True))
            print(f"{name}: {start + len(batch)} of {len(texts)}", flush=True)
        blocks.append(np.load(path))
    emb = np.vstack(blocks).astype(np.float32)
    q = model.encode([PREFIXES[name][0] + t for t in questions], normalize_embeddings=True)
    return [top(row, ids) for row in q.astype(np.float32) @ emb.T]


def good_enough(primary: dict) -> bool:
    return primary["difference"]["mean"] >= -MAX_LOSS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=("litsearch",))
    parser.add_argument("--data", type=Path, default=Path("data/raw/litsearch"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--cache", type=Path, default=Path("cache/demo_search"))
    args = parser.parse_args()
    docs = {
        str(p["corpusid"]): Doc(str(p["corpusid"]), p["title"] or "", p["abstract"] or "")
        for p in read(args.data / "corpus.jsonl")
    }
    rows = [r for r in read(args.data / "queries.jsonl") if group(r) in GROUPS]
    questions = [r["query"] for r in rows]
    bm25 = BM25Retriever(docs)
    sparse = [bm25.search(t, DEPTH) for t in questions]
    small = dense_runs(SMALL, docs, questions, args.cache / args.part)
    base = dense_runs(BASE, docs, questions, args.cache / args.part)
    runs = {
        "demo": [rrf([s, d]) for s, d in zip(sparse, small, strict=True)],
        "today": [
            weighted([s, d], [1 - WEIGHT, WEIGHT]) for s, d in zip(sparse, base, strict=True)
        ],
    }
    values = {
        system: [
            recall([str(g) for g in r["corpusids"]], run, 5 if r["specificity"] else 20)
            for r, run in zip(rows, ranked, strict=True)
        ]
        for system, ranked in runs.items()
    }
    result = {}
    for g in GROUPS:
        at = [n for n, r in enumerate(rows) if group(r) == g]
        c = compare([values["demo"][n] for n in at], [values["today"][n] for n in at])
        result[g] = {"n": len(at), "today": c["untuned"], "demo": c["tuned"]}
        result[g] |= {k: c[k] for k in ("difference", "p")}
    result["passes"] = good_enough(result["llm_specific"])
    print(json.dumps(result, indent=1))
    out = args.results_dir / "arxiv" / f"demo_search_{args.part}.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
