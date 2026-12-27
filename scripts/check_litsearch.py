"""The tuned retriever on questions by other writers: LitSearch (rule in the retriever design doc).

    python scripts/check_litsearch.py --model cache/models/bge-base-lora-pilot-merged-chosen

Needs data/raw/litsearch (scripts/get_litsearch.py). Exact search over titles and abstracts, fusion
weight 0.5, nothing tuned here.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from check_beir import BASE, DEPTH, WEIGHT, top

from ragscope.data.arxiv import ARXIV_DIR
from ragscope.data.dataset import Doc
from ragscope.eval.stats import paired_bootstrap_ci, paired_randomization_test
from ragscope.retrieve.bm25 import BM25Retriever
from ragscope.retrieve.dense import PREFIXES
from ragscope.retrieve.hybrid import weighted

SEED, LIMIT, PRIMARY = 42, -0.02, "author_specific"


def group(row: dict) -> str:
    """Who wrote the question, and how many papers it asks for."""
    writer = "author" if row["query_set"].startswith("manual") else "llm"
    return f"{writer}_{'specific' if row['specificity'] else 'broad'}"


def recall(gold: list[str], ranking: dict[str, float], k: int) -> float:
    return len(set(gold) & set(list(ranking)[:k])) / len(gold)


def normal(title: str) -> str:
    return " ".join("".join(c if c.isalnum() else " " for c in title.lower()).split())


def compare(new: list[float], old: list[float]) -> dict:
    mean, low, high = paired_bootstrap_ci(new, old, seed=SEED)
    return {
        "untuned": float(np.mean(old)),
        "tuned": float(np.mean(new)),
        "difference": {"mean": mean, "ci_low": low, "ci_high": high},
        "p": paired_randomization_test(new, old, seed=SEED),
    }


def read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/raw/litsearch"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    from sentence_transformers import SentenceTransformer

    corpus = read(args.data / "corpus.jsonl")
    docs = {
        str(p["corpusid"]): Doc(str(p["corpusid"]), p["title"] or "", p["abstract"] or "")
        for p in corpus
    }
    train = {i["source_id"] for i in read(ARXIV_DIR / "train_set.jsonl")}
    seen = {normal(p["title"]) for p in read(ARXIV_DIR / "corpus.jsonl") if p["id"] in train}
    rows = [
        r | {"gold": [str(g) for g in r["corpusids"]]} for r in read(args.data / "queries.jsonl")
    ]
    kept = [r for r in rows if not any(normal(docs[g].title) in seen for g in r["gold"])]
    print(
        f"{len(docs)} papers, {len(rows)} questions, {len(rows) - len(kept)} left out", flush=True
    )

    ids, questions = list(docs), [r["query"] for r in kept]
    bm25 = BM25Retriever(docs)
    sparse = [bm25.search(q, DEPTH) for q in questions]
    runs = {"bm25": sparse}
    for label, source in (("untuned", BASE), ("tuned", str(args.model))):
        model = SentenceTransformer(source, local_files_only=True).half()
        emb = model.encode(
            [d.full_text for d in docs.values()],
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype(np.float32)
        q = model.encode([PREFIXES[BASE][0] + t for t in questions], normalize_embeddings=True)
        dense = [top(row, ids) for row in q.astype(np.float32) @ emb.T]
        runs[f"dense_{label}"] = dense
        runs[f"hybrid_{label}"] = [
            weighted([s, d], [1 - WEIGHT, WEIGHT]) for s, d in zip(sparse, dense, strict=True)
        ]

    values = {
        system: [
            recall(r["gold"], ranking, 5 if r["specificity"] else 20)
            for r, ranking in zip(kept, rankings, strict=True)
        ]
        for system, rankings in runs.items()
    }
    groups: dict[str, dict] = {}
    for name in ("author_specific", "author_broad", "llm_specific", "llm_broad"):
        at = [n for n, r in enumerate(kept) if group(r) == name]
        groups[name] = {"n": len(at), "bm25": float(np.mean([values["bm25"][n] for n in at]))} | {
            s: compare(
                [values[f"{s}_tuned"][n] for n in at], [values[f"{s}_untuned"][n] for n in at]
            )
            for s in ("dense", "hybrid")
        }
        print(name, json.dumps(groups[name]), flush=True)
    result = {
        "left_out": len(rows) - len(kept),
        "primary": PRIMARY,
        "passes": groups[PRIMARY]["hybrid"]["difference"]["mean"] >= LIMIT,
        "groups": groups,
    }
    print("passes the limit:", result["passes"])
    out = args.results_dir / "arxiv" / "retriever_litsearch.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
