from pathlib import Path

import numpy as np
import pytest

from ragscope.data.dataset import Doc, load_beir_dir
from ragscope.rerank.cross_encoder import merge_reranked
from ragscope.retrieve.bm25 import BM25Retriever, load_or_build_bm25
from ragscope.retrieve.dense import DenseEncoder, encode_corpus_cached

FIXTURE = Path(__file__).parent / "fixtures" / "tiny"


@pytest.fixture(scope="module")
def bm25():
    return BM25Retriever(load_beir_dir(FIXTURE, name="tiny").docs)


def test_bm25_finds_obvious_doc(bm25):
    ranking = bm25.search("what is reciprocal rank fusion", k=5)
    assert next(iter(ranking)) == "d07"
    assert list(ranking.values()) == sorted(ranking.values(), reverse=True)


def test_bm25_no_matching_terms_returns_empty(bm25):
    assert bm25.search("xyzzy", k=5) == {}
    assert bm25.search("the", k=5) == {}  # stopword only


def test_merge_reranked_head_then_tail():
    ranking = {"a": 9.0, "b": 8.0, "c": 7.0, "d": 6.0}
    merged = merge_reranked(ranking, ["a", "b"], [0.1, 0.9])
    assert list(merged) == ["b", "a", "c", "d"]
    assert merged["c"] < merged["a"]  # tail strictly below the reranked head


def test_unknown_dense_model_rejected():
    with pytest.raises(ValueError, match="prefixes"):
        DenseEncoder("some/unknown-model")


class _FakeEncoder:
    name = "fake/model"

    def __init__(self):
        self.calls = 0

    def encode_passages(self, texts):
        self.calls += 1
        return np.arange(len(texts) * 2, dtype=np.float32).reshape(len(texts), 2)


def test_corpus_embeddings_cached(tmp_path):
    docs = {"a": Doc("a", "", "x"), "b": Doc("b", "", "y")}
    enc = _FakeEncoder()
    ids1, emb1, secs1 = encode_corpus_cached(enc, docs, tmp_path)
    ids2, emb2, secs2 = encode_corpus_cached(enc, docs, tmp_path)
    assert enc.calls == 1
    assert secs1 is not None and secs2 is None
    assert ids1 == ids2 == ["a", "b"]
    assert np.array_equal(emb1, emb2)


def test_cache_ignored_when_corpus_changes(tmp_path):
    enc = _FakeEncoder()
    encode_corpus_cached(enc, {"a": Doc("a", "", "x")}, tmp_path)
    ids, emb, _ = encode_corpus_cached(
        enc, {"a": Doc("a", "", "x"), "b": Doc("b", "", "y")}, tmp_path
    )
    assert enc.calls == 2
    assert ids == ["a", "b"] and emb.shape == (2, 2)


def test_bm25_cache_roundtrip(tmp_path):
    docs = load_beir_dir(FIXTURE, name="tiny").docs
    r1, s1 = load_or_build_bm25(docs, tmp_path)
    r2, s2 = load_or_build_bm25(docs, tmp_path)
    assert s1 is not None and s2 is None
    hits = r1.search("reciprocal rank fusion", 5)
    assert hits and hits == r2.search("reciprocal rank fusion", 5)


def test_bm25_cache_rebuilt_when_corpus_changes(tmp_path):
    docs = load_beir_dir(FIXTURE, name="tiny").docs
    load_or_build_bm25(docs, tmp_path)
    fewer = dict(list(docs.items())[:5])
    r, s = load_or_build_bm25(fewer, tmp_path)
    assert s is not None and set(r.search("fusion", 30)) <= set(fewer)


def test_bm25_no_cache_dir_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    docs = load_beir_dir(FIXTURE, name="tiny").docs
    r, s = load_or_build_bm25(docs, None)
    assert s is not None and r.search("fusion", 3)
    assert list(tmp_path.iterdir()) == []


def test_bm25_cache_rebuilt_when_text_changes(tmp_path):
    docs = load_beir_dir(FIXTURE, name="tiny").docs
    load_or_build_bm25(docs, tmp_path)
    edited = dict(docs)
    edited["d01"] = Doc("d01", "zebra", "zebra zebra")  # same ids, different text
    r, s = load_or_build_bm25(edited, tmp_path)
    assert s is not None and next(iter(r.search("zebra", 3))) == "d01"


def test_bm25_damaged_cache_rebuilt(tmp_path):
    docs = load_beir_dir(FIXTURE, name="tiny").docs
    load_or_build_bm25(docs, tmp_path)
    for f in tmp_path.glob("*.npy"):
        f.write_bytes(b"garbage")
    r, s = load_or_build_bm25(docs, tmp_path)
    assert s is not None and r.search("reciprocal rank fusion", 3)
    _, s2 = load_or_build_bm25(docs, tmp_path)  # the rebuilt cache is valid again
    assert s2 is None


def test_embedding_cache_ignored_when_text_changes(tmp_path):
    enc = _FakeEncoder()
    encode_corpus_cached(enc, {"a": Doc("a", "", "x")}, tmp_path)
    _, _, secs = encode_corpus_cached(enc, {"a": Doc("a", "", "changed")}, tmp_path)
    assert enc.calls == 2 and secs is not None


def test_embedding_cache_accepts_m1_ids_only_cache(tmp_path):
    """M1 caches have .ids.json and no fingerprint; a matching id list is trusted once."""
    docs = {"a": Doc("a", "", "x"), "b": Doc("b", "", "y")}
    np.save(tmp_path / "fake__model.npy", np.zeros((2, 2), dtype=np.float32))
    (tmp_path / "fake__model.ids.json").write_text('["a", "b"]', encoding="utf-8")
    enc = _FakeEncoder()
    _, _, secs = encode_corpus_cached(enc, docs, tmp_path)
    assert enc.calls == 0 and secs is None
    assert (tmp_path / "fake__model.fingerprint").exists()
