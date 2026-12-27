"""BM25 with and without `plain` (docs/EVAL_PROTOCOL.md, section 13). GPU for the questions only.

python scripts/check_names.py
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from check_beir import BASE, DEPTH, top
from check_litsearch import group, recall
from explore_search import litsearch, paired

from ragscope.data.arxiv import ARXIV_DIR, load_arxiv
from ragscope.data.beir import load_dataset
from ragscope.eval.metrics import evaluate
from ragscope.retrieve import bm25
from ragscope.retrieve.dense import PREFIXES
from ragscope.retrieve.hybrid import weighted

NAME = re.compile(r"^(\S*[$\\]\S*):\s")


def both(docs: dict, questions: list[str]) -> dict[str, list[dict]]:
    """BM25 rankings with the old text (as it is) and the new one."""
    new, out = bm25.plain, {}
    for label, text in (("old", lambda t: t), ("new", new)):
        bm25.plain = text
        index = bm25.BM25Retriever(docs)
        out[label] = [index.search(q, DEPTH) for q in questions]
    bm25.plain = new
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/raw/litsearch"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    from sentence_transformers import SentenceTransformer
    from try_models import used_questions

    model = SentenceTransformer(BASE, local_files_only=True).half()

    def hybrid(docs: dict, vectors: np.ndarray, questions: list[str]) -> dict[str, list[dict]]:
        q = model.encode([PREFIXES[BASE][0] + t for t in questions], normalize_embeddings=True)
        dense = [top(vectors @ row, list(docs)) for row in q.astype(np.float32)]
        return {
            label: [weighted([s, d], [0.5, 0.5]) for s, d in zip(runs, dense, strict=True)]
            for label, runs in both(docs, questions).items()
        }

    def hit(runs: list[dict], golds: list[str]) -> list[float]:
        return [float(g in list(r)[:5]) for r, g in zip(runs, golds, strict=True)]

    docs = load_arxiv(ARXIV_DIR).docs
    vectors = np.load("cache/embeddings/arxiv/BAAI__bge-base-en-v1.5.npy").astype(np.float32)
    items = used_questions()
    named = [(d, m[1]) for d, doc in docs.items() if (m := NAME.match(doc.title))]
    questions = [i["question"] for i in items] + [f"What is {bm25.plain(n)}?" for _, n in named]
    runs, n = hybrid(docs, vectors, questions), len(items)
    golds = [i["gold"] for i in items]
    result = {
        "arxiv_hit@5": paired(hit(runs["new"][:n], golds), hit(runs["old"][:n], golds)),
        "names_hit@5": paired(*(hit(runs[x][n:], [d for d, _ in named]) for x in ("new", "old"))),
    }
    search, rows = litsearch(args.data)
    rows = [r for r in rows if group(r) == "author_specific"]
    blocks = sorted(
        search.cache.glob("litsearch__bge__*.npy"), key=lambda p: int(p.stem.split("__")[-1])
    )
    emb = np.vstack([np.load(p) for p in blocks]).astype(np.float32)
    lit = hybrid(search.docs, emb, [r["query"] for r in rows])

    def recalls(runs: list[dict]) -> list[float]:
        golds = [[str(g) for g in r["corpusids"]] for r in rows]
        return [recall(g, x, 5) for g, x in zip(golds, runs, strict=True)]

    result["litsearch_recall@5"] = paired(recalls(lit["new"]), recalls(lit["old"]))
    for name in ("scifact", "nfcorpus", "fiqa"):
        data = load_dataset(name, "test")
        ids = list(data.queries)
        found = both(data.docs, [data.queries[q].text for q in ids])
        score = {
            k: evaluate(data.qrels, dict(zip(ids, v, strict=True)))["nDCG@10"]
            for k, v in found.items()
        }
        result[f"bm25_{name}_ndcg@10"] = {
            k: float(np.mean(list(v.values()))) for k, v in score.items()
        }  # noqa: E501
    limits = {"arxiv_hit@5": -0.005, "litsearch_recall@5": -0.02}
    result["kept"] = all(result[k]["difference"]["mean"] >= x for k, x in limits.items()) and all(
        v["new"] - v["old"] >= -0.005 for k, v in result.items() if k.startswith("bm25_")
    )
    print(json.dumps(result, indent=1))
    out = args.results_dir / "arxiv" / "check_names.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
