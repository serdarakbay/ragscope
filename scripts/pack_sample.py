"""A small part of the arXiv corpus with its vectors, to try ragscope without the 200k papers.

    python scripts/pack_sample.py    # writes sample/, used by `docker compose up sample`

The papers of the stored examples, and a seeded draw among those whose first category is language
or information retrieval. The vectors are taken from the encoded corpus, nothing is encoded again.
"""

import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np

from ragscope.config import load_config
from ragscope.data.arxiv import ARXIV_DIR, load_arxiv
from ragscope.data.dataset import corpus_fingerprint
from ragscope.retrieve.dense import model_slug

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "src" / "ragscope" / "api" / "static" / "examples.json"
N, SEED, TOPICS = 5000, 42, ("cs.CL", "cs.IR")


def pack(corpus: Path, vectors: np.ndarray, slug: str, need: set[str], n: int, out: Path) -> None:
    """`vectors`: one row per line of `corpus`."""
    lines = corpus.read_text(encoding="utf-8").splitlines()
    papers = [json.loads(line) for line in lines]
    wanted = [i for i, p in enumerate(papers) if p["id"] in need]
    pool = [i for i, p in enumerate(papers) if p["categories"][0] in TOPICS and p["id"] not in need]
    rows = sorted(wanted + random.Random(SEED).sample(pool, n - len(wanted)))
    shutil.rmtree(out, ignore_errors=True)
    for name in ("corpus", "vectors"):
        (out / name).mkdir(parents=True)
    text = "".join(lines[i] + "\n" for i in rows)
    (out / "corpus" / "corpus.jsonl").write_text(text, encoding="utf-8", newline="\n")
    (out / "corpus" / "latency_queries.jsonl").touch()  # the loader wants the file
    np.save(out / "vectors" / f"{slug}.npy", np.asarray(vectors)[rows].astype(np.float16))
    fingerprint = corpus_fingerprint(load_arxiv(out / "corpus").docs)
    (out / "vectors" / f"{slug}.fingerprint").write_text(fingerprint, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/demo/serve.yaml"))
    cfg = load_config(parser.parse_args().config)
    slug = model_slug(cfg.retrieval.dense_model)
    vectors = np.load(cfg.cache_dir / "embeddings" / cfg.dataset / f"{slug}.npy", mmap_mode="r")
    examples = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    need = {p["doc_id"] for e in examples for p in e["reply"]["results"]}
    pack(ARXIV_DIR / "corpus.jsonl", vectors, slug, need, N, ROOT / "sample")
    print(N, "papers ->", ROOT / "sample")


if __name__ == "__main__":
    main()
