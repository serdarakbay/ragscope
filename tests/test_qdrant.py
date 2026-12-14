"""Integration check: needs `docker compose up -d qdrant`. Skipped when Qdrant is not running."""

import pytest

from ragscope.config import PipelineConfig

pytestmark = pytest.mark.qdrant


def test_qdrant_reachable():
    from qdrant_client import QdrantClient

    url = PipelineConfig(name="t", dataset="t").qdrant_url
    client = QdrantClient(url=url, timeout=3)
    try:
        client.get_collections()
    except Exception as exc:  # connection refused, timeout, ...
        pytest.skip(f"Qdrant not reachable at {url}: {exc}")


def test_payloads_stored_next_to_doc_id():
    import numpy as np
    from qdrant_client import QdrantClient

    from ragscope.retrieve.dense import QdrantIndex

    url = PipelineConfig(name="t", dataset="t").qdrant_url
    try:
        QdrantClient(url=url, timeout=3).get_collections()
    except Exception as exc:
        pytest.skip(f"Qdrant not reachable at {url}: {exc}")
    index = QdrantIndex(url, "ragscope_test_payloads")
    try:
        vectors = np.eye(3, dtype=np.float32)
        index.ensure(
            ["a", "b", "c"], vectors, payloads=[{"title": "x"}, {"title": "y"}, {"title": "z"}]
        )
        points = index.client.query_points(
            index.collection, query=vectors[0].tolist(), limit=3, with_payload=True
        ).points
        assert {p.payload["doc_id"]: p.payload["title"] for p in points} == {
            "a": "x",
            "b": "y",
            "c": "z",
        }
    finally:
        index.client.delete_collection(index.collection)
