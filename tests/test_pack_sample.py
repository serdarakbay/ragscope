"""scripts/pack_sample.py: a small corpus with its vectors, without encoding anything again."""

import json
import sys
from pathlib import Path

import numpy as np

from ragscope.data.arxiv import load_arxiv
from ragscope.retrieve.dense import encode_corpus_cached

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pack_sample  # noqa: E402


def test_the_sample_keeps_wanted_papers_and_their_vectors(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    papers = [
        {"id": f"p{i:02d}", "title": f"t{i}", "abstract": "a", "authors": "x", "date": "2026-01-01"}
        | {"categories": ["cs.CL" if i % 2 else "cs.CV"], "url": "https://arxiv.org/abs/x"}
        for i in range(40)
    ]
    corpus.write_text("".join(json.dumps(p) + "\n" for p in papers), encoding="utf-8")
    vectors = np.arange(80, dtype=np.float32).reshape(40, 2)
    out = tmp_path / "sample"
    pack_sample.pack(corpus, vectors, "a__b", need={"p04"}, n=6, out=out)

    data = load_arxiv(out / "corpus")
    assert len(data.docs) == 6 and "p04" in data.docs
    assert all(int(d[1:]) % 2 for d in data.docs if d != "p04")  # the rest: language papers

    class Encoder:
        name = "a/b"

    ids, packed, _ = encode_corpus_cached(Encoder(), data.docs, out / "vectors", cached_only=True)
    assert [list(v) for v in packed] == [list(vectors[int(i[1:])]) for i in ids]


def test_the_committed_sample_has_the_papers_of_the_examples():
    data = load_arxiv(ROOT / "sample" / "corpus")
    static = ROOT / "src" / "ragscope" / "api" / "static"
    examples = json.loads((static / "examples.json").read_text(encoding="utf-8"))
    assert {p["doc_id"] for e in examples for p in e["reply"]["results"]} <= data.docs.keys()
    vectors = np.load(ROOT / "sample" / "vectors" / "BAAI__bge-base-en-v1.5.npy", mmap_mode="r")
    assert len(vectors) == len(data.docs) == 5000
