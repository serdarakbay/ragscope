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
