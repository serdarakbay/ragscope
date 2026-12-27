"""Is the search of the public demo good enough? (docs/EVAL_PROTOCOL.md, section 9)

    python scripts/check_demo_search.py litsearch    # needs scripts/get_litsearch.py, runs anywhere
    python scripts/check_demo_search.py arxiv        # needs the ingested and encoded arXiv corpus

bge-small with RRF (configs/demo/serve.yaml) against the server's default, bge-base with weighted
fusion at 0.5. Exact search. Corpus vectors are kept in cache/demo_search, so a stopped run goes on.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from check_beir import BASE, DEPTH, WEIGHT, top
from check_litsearch import compare, group, read, recall

from ragscope.data.arxiv import ARXIV_DIR, load_arxiv
from ragscope.data.dataset import Doc
from ragscope.retrieve.bm25 import BM25Retriever
from ragscope.retrieve.dense import PREFIXES, DenseEncoder, encode_corpus_cached
from ragscope.retrieve.hybrid import rrf, weighted

SMALL = "BAAI/bge-small-en-v1.5"
GROUPS, MAX_LOSS, BLOCK = ("llm_specific", "llm_broad"), 0.03, 5_000
MAX_JACCARD = 0.1799  # as in the evaluation configs: copied questions are left out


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


def fuse(sparse: list[dict], small: list[dict], base: list[dict]) -> dict[str, list[dict]]:
    return {
        "demo": [rrf([s, d]) for s, d in zip(sparse, small, strict=True)],
        "today": [
            weighted([s, d], [1 - WEIGHT, WEIGHT]) for s, d in zip(sparse, base, strict=True)
        ],
    }


def row(demo: list[float], today: list[float]) -> dict:
    c = compare(demo, today)
    out = {"n": len(demo), "today": c["untuned"], "demo": c["tuned"]}
    return out | {k: c[k] for k in ("difference", "p")}


def unseen(items: dict[str, list[dict]]) -> list[dict]:
    """The used answerable questions that did not choose RRF: calibration and dev did."""
    rows = items["confirm"] + [i for i in items["answer"] if i["split"] == "test"]
    return [
        i
        for i in rows
        if i["type"] == "answerable" and not i["fallback"] and i["jaccard"] <= MAX_JACCARD
    ]


def arxiv() -> dict:
    items = unseen({n: read(ARXIV_DIR / f"{n}_set.jsonl") for n in ("confirm", "answer")})
    questions = [i["question"] for i in items]
    docs = load_arxiv(ARXIV_DIR).docs
    bm25 = BM25Retriever(docs)
    runs = []
    for name in (SMALL, BASE):
        encoder = DenseEncoder(name)
        ids, emb, seconds = encode_corpus_cached(encoder, docs, Path("cache/embeddings/arxiv"))
        assert seconds is None, "the corpus vectors were not in the cache"
        emb = np.asarray(emb, np.float32)
        runs.append([top(emb @ q, ids) for q in encoder.encode_queries(questions)])
    ranked = fuse([bm25.search(t, DEPTH) for t in questions], *runs)
    hits = {
        s: [float(i["gold"] in list(run)[:5]) for i, run in zip(items, rs, strict=True)]
        for s, rs in ranked.items()
    }
    result = {"hit@5": row(hits["demo"], hits["today"])}
    return result | {"passes": good_enough(result["hit@5"])}


def good_enough(primary: dict) -> bool:
    return primary["difference"]["mean"] >= -MAX_LOSS


def litsearch(data: Path, cache: Path) -> dict:
    docs = {
        str(p["corpusid"]): Doc(str(p["corpusid"]), p["title"] or "", p["abstract"] or "")
        for p in read(data / "corpus.jsonl")
    }
    rows = [r for r in read(data / "queries.jsonl") if group(r) in GROUPS]
    questions = [r["query"] for r in rows]
    bm25 = BM25Retriever(docs)
    small, base = (dense_runs(m, docs, questions, cache) for m in (SMALL, BASE))
    values = {
        system: [
            recall([str(g) for g in r["corpusids"]], run, 5 if r["specificity"] else 20)
            for r, run in zip(rows, ranked, strict=True)
        ]
        for system, ranked in fuse([bm25.search(t, DEPTH) for t in questions], small, base).items()
    }
    result = {}
    for g in GROUPS:
        at = [n for n, r in enumerate(rows) if group(r) == g]
        result[g] = row(*([values[s][n] for n in at] for s in ("demo", "today")))
    return result | {"passes": good_enough(result["llm_specific"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=("litsearch", "arxiv"))
    parser.add_argument("--data", type=Path, default=Path("data/raw/litsearch"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--cache", type=Path, default=Path("cache/demo_search"))
    args = parser.parse_args()
    result = arxiv() if args.part == "arxiv" else litsearch(args.data, args.cache / args.part)
    print(json.dumps(result, indent=1))
    out = args.results_dir / "arxiv" / f"demo_search_{args.part}.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
