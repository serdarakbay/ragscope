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


def test_embedding_cache_damaged_file_reencoded(tmp_path):
    enc = _FakeEncoder()
    docs = {"a": Doc("a", "", "x")}
    encode_corpus_cached(enc, docs, tmp_path)
    (tmp_path / "fake__model.npy").write_bytes(b"garbage")
    _, emb, secs = encode_corpus_cached(enc, docs, tmp_path)
    assert enc.calls == 2 and secs is not None and emb.shape == (1, 2)


class _StatusClient:
    """Stands in for QdrantClient: returns the given statuses one per get_collection call."""

    def __init__(self, statuses):
        self.statuses, self.optimizer_kicks = list(statuses), 0

    def get_collection(self, name):
        from types import SimpleNamespace

        return SimpleNamespace(status=self.statuses.pop(0))

    def update_collection(self, name, optimizers_config):
        self.optimizer_kicks += 1


def _index_with(statuses):
    from ragscope.retrieve.dense import QdrantIndex

    index = QdrantIndex.__new__(QdrantIndex)
    index.collection, index.client = "c", _StatusClient(statuses)
    return index


def test_wait_until_indexed_needs_three_greens_in_a_row():
    from qdrant_client.models import CollectionStatus as S

    index = _index_with([S.YELLOW, S.GREEN, S.GREY, S.GREEN, S.GREEN, S.GREEN])
    index.wait_until_indexed(poll=0)
    assert index.client.statuses == []  # every status consumed: the streak restarted twice
    assert index.client.optimizer_kicks == 1  # grey (pending) triggers the optimizer


def test_wait_until_indexed_one_green_for_reuse():
    from qdrant_client.models import CollectionStatus as S

    index = _index_with([S.GREEN, S.YELLOW])
    index.wait_until_indexed(confirmations=1, poll=0)
    assert index.client.statuses == [S.YELLOW]


def test_wait_until_indexed_red_raises():
    from qdrant_client.models import CollectionStatus as S

    with pytest.raises(RuntimeError, match="red"):
        _index_with([S.YELLOW, S.RED]).wait_until_indexed(poll=0)


def test_wait_until_indexed_times_out():
    from qdrant_client.models import CollectionStatus as S

    with pytest.raises(TimeoutError, match="not indexed"):
        _index_with([S.YELLOW] * 5).wait_until_indexed(timeout=-1, poll=0)


def test_load_local_first_falls_back_only_when_not_cached():
    from ragscope.hf import load_local_first

    calls = []

    class Model:
        def __init__(self, name, local_files_only=False, fail_with=None):
            calls.append(local_files_only)
            if local_files_only and fail_with:
                raise fail_with

    load_local_first(Model, "m", fail_with=OSError("not cached"))
    assert calls == [True, False]  # local attempt, then a normal load
    calls.clear()
    with pytest.raises(RuntimeError):  # a real error is not retried
        load_local_first(Model, "m", fail_with=RuntimeError("CUDA out of memory"))
    assert calls == [True]


def test_qdrant_api_key_comes_from_the_environment(monkeypatch):
    import qdrant_client

    from ragscope.retrieve.dense import QdrantIndex

    seen = {}
    monkeypatch.setattr(qdrant_client, "QdrantClient", lambda **kw: seen.update(kw))
    monkeypatch.setenv("QDRANT_API_KEY", "cloud-key")
    QdrantIndex("https://cloud", "c")
    assert seen["api_key"] == "cloud-key" and seen["url"] == "https://cloud"


def test_read_only_accepts_grey_without_writing(caplog):
    from qdrant_client.models import CollectionStatus as S

    index = _index_with([S.YELLOW, S.GREY])
    index.wait_until_indexed(confirmations=1, poll=0, read_only=True)
    assert index.client.optimizer_kicks == 0
    assert "not optimised" in caplog.text


@pytest.mark.parametrize("read_only", [True, False])
def test_a_server_waits_briefly_and_only_a_writer_adds_payload_indexes(monkeypatch, read_only):
    from types import SimpleNamespace

    import ragscope.pipeline as pipeline_mod
    from ragscope.config import PipelineConfig, RetrievalConfig
    from ragscope.data.dataset import Dataset

    waits, timeouts, indexed = [], [], []

    def made(timeout):
        timeouts.append(timeout)
        return SimpleNamespace(
            matches=lambda fingerprint, n: True,
            wait_until_indexed=lambda **kw: waits.append(kw),
            index_payloads=lambda: indexed.append(1),
        )

    monkeypatch.setattr(pipeline_mod, "DenseEncoder", lambda name: name)
    monkeypatch.setattr(pipeline_mod, "QdrantIndex", lambda url, name, timeout: made(timeout))
    retrieval = RetrievalConfig(method="dense", dense_model="stub")
    cfg = PipelineConfig(name="x", dataset="x", retrieval=retrieval)
    data = Dataset(name="x", docs={"a": Doc("a", "t", "x")}, queries={}, qrels={})
    data.meta = {"a": {"date": "2026-01-01", "categories": ["cs.CL"]}}
    pipeline_mod.Pipeline(cfg, data, read_only=read_only)
    assert waits == [{"confirmations": 1, "read_only": read_only}]
    assert timeouts == [5 if read_only else 60]
    assert indexed == ([] if read_only else [1])


def test_env_file_with_bom_or_wrong_encoding(monkeypatch, tmp_path):
    from ragscope.env import read_env_key

    monkeypatch.delenv("TEST_ENV_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("TEST_ENV_KEY=abc\n", encoding="utf-8-sig")
    assert read_env_key("TEST_ENV_KEY", env_file) == "abc"
    env_file.write_text("TEST_ENV_KEY=abc\n", encoding="utf-16")
    with pytest.raises(ValueError, match="not UTF-8") as exc:
        read_env_key("TEST_ENV_KEY", env_file)
    assert str(env_file) in str(exc.value)


def test_each_model_reads_a_paper_as_its_card_says():
    from ragscope.retrieve.dense import SPECTER3, document_text

    paper = Doc("1", "A title", "Some text.")
    assert document_text("BAAI/bge-base-en-v1.5", paper) == "A title Some text."
    assert document_text(SPECTER3, paper) == "Title: A title\n\nAbstract: Some text."


def test_only_a_filtered_search_is_exact():
    from types import SimpleNamespace

    from ragscope.retrieve.dense import QdrantIndex
    from ragscope.retrieve.filters import PaperFilter

    asked = []
    index = QdrantIndex.__new__(QdrantIndex)
    index.collection = "c"
    index.client = SimpleNamespace(
        query_points=lambda *a, **kw: asked.append(kw) or SimpleNamespace(points=[])
    )
    index.search(np.ones(2), 5)
    index.search(np.ones(2), 5, only=PaperFilter(categories=("cs.CL",)))
    assert [bool(kw["search_params"].exact) for kw in asked] == [False, True]


def test_an_empty_vector_file_is_built_again(tmp_path):
    from types import SimpleNamespace

    from ragscope.retrieve.dense import encode_corpus_cached

    encoder = SimpleNamespace(name="a/b", encode_passages=lambda texts: np.ones((len(texts), 2)))
    docs = {"x": Doc("x", "t", "text")}
    encode_corpus_cached(encoder, docs, tmp_path)
    (tmp_path / "a__b.npy").write_bytes(b"")
    _, vectors, seconds = encode_corpus_cached(encoder, docs, tmp_path)
    assert seconds is not None and vectors.shape == (1, 2)
