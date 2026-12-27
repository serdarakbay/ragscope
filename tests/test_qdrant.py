"""Integration checks against a running Qdrant (`docker compose up -d qdrant`).

They fail, never skip, when Qdrant is down: a skipped check would hide that it never ran.
CI starts Qdrant as a service container.
"""

import numpy as np
import pytest

from ragscope.config import PipelineConfig
from ragscope.retrieve.dense import QdrantIndex
from ragscope.retrieve.filters import PaperFilter

pytestmark = pytest.mark.qdrant
URL = PipelineConfig(name="t", dataset="t").qdrant_url
VECTORS = np.eye(3, dtype=np.float32)
IDS = ["a", "b", "c"]


@pytest.fixture
def index():
    idx = QdrantIndex(URL, "ragscope_test_index")
    if idx.client.collection_exists(idx.collection):
        idx.client.delete_collection(idx.collection)
    yield idx
    idx.client.delete_collection(idx.collection)


def test_qdrant_reachable():
    QdrantIndex(URL, "unused").client.get_collections()  # raises if Qdrant is down


def test_payloads_stored_next_to_doc_id(index):
    index.ensure(IDS, VECTORS, "fp1", payloads=[{"title": t} for t in "xyz"])
    points = index.client.query_points(
        index.collection, query=VECTORS[0].tolist(), limit=3, with_payload=True
    ).points
    assert {p.payload["doc_id"]: p.payload["title"] for p in points} == {
        "a": "x",
        "b": "y",
        "c": "z",
    }


def test_search_returns_doc_ids(index):
    index.ensure(IDS, VECTORS, "fp1", payloads=[{"title": t} for t in "xyz"])
    ranking = index.search(VECTORS[1], k=3)
    assert next(iter(ranking)) == "b" and set(ranking) == set(IDS)


def test_filter_by_category_and_date(index):
    payloads = [
        {"date": "2025-03-01", "categories": ["cs.CL", "cs.AI"]},
        {"date": "2026-01-15", "categories": ["cs.IR"]},
        {"date": "2026-06-30", "categories": ["cs.CL"]},
    ]
    index.ensure(IDS, VECTORS, "f1", payloads)
    query = np.array([1, 0.9, 0.8], dtype=np.float32)

    def found(**fields) -> list[str]:
        return list(index.search(query, 3, PaperFilter(**fields)))

    assert found(categories=("cs.CL",)) == ["a", "c"]
    assert found(categories=("cs.CL", "cs.IR")) == ["a", "b", "c"]
    assert found(date_from="2026-01-15", date_to="2026-06-30") == ["b", "c"]
    assert found(categories=("cs.CL",), date_from="2026-01-01") == ["c"]


def test_reused_only_for_same_corpus(index):
    assert index.ensure(IDS, VECTORS, "fp1") is not None  # built
    assert index.matches("fp1", 3)
    assert index.ensure(IDS, VECTORS, "fp1") is None  # reused
    # Same size, different corpus: must be rebuilt, not reused.
    assert not index.matches("fp2", 3)
    assert index.ensure(["x", "y", "z"], VECTORS, "fp2") is not None
    assert set(index.search(VECTORS[0], k=3)) == {"x", "y", "z"}


def test_payload_count_must_match_ids(index):
    with pytest.raises(ValueError, match="2 payloads for 3 ids"):
        index.ensure(IDS, VECTORS, "fp1", payloads=[{}, {}])


def test_collection_green_after_ensure(index):
    from qdrant_client import models

    index.ensure(IDS, VECTORS, "fp1")
    assert index.client.get_collection(index.collection).status == models.CollectionStatus.GREEN


def test_read_only_pipeline_leaves_another_corpus_alone(monkeypatch):
    """Serving a different corpus under the same collection name must not wipe the collection."""
    import ragscope.pipeline as pipeline_mod
    from ragscope.config import PipelineConfig, RetrievalConfig
    from ragscope.data.dataset import Dataset, Doc

    class Encoder:
        def __init__(self, name):
            self.name = name

    name = "ragscope_test_ro__stub"
    owner = QdrantIndex(URL, name)
    vectors = np.eye(3, dtype=np.float32)
    owner.ensure(["a", "b", "c"], vectors, "their-corpus")
    try:
        monkeypatch.setattr(pipeline_mod, "DenseEncoder", Encoder)
        monkeypatch.setattr(pipeline_mod, "dataset_name", lambda d: "ragscope_test_ro")
        cfg = PipelineConfig(
            name="ro",
            dataset="x",
            qdrant_url=URL,
            retrieval=RetrievalConfig(method="dense", dense_model="stub"),
        )
        data = Dataset(name="x", docs={"z": Doc("z", "t", "text")}, queries={}, qrels={})
        with pytest.raises(ValueError, match="ragscope index"):
            pipeline_mod.Pipeline(cfg, data, read_only=True)
        assert owner.matches("their-corpus", 3)
    finally:
        owner.client.delete_collection(name)
