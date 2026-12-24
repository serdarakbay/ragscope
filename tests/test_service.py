"""The search service on its own, as the agent and the evaluation use it (no HTTP)."""

from pathlib import Path

import pytest

from ragscope.config import PipelineConfig
from ragscope.data.dataset import load_beir_dir
from ragscope.pipeline import Pipeline
from ragscope.service import RUN_LOCK, BadRequest, SearchService

FIXTURE = Path(__file__).parent / "fixtures" / "tiny"


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    cfg = PipelineConfig(name="s", dataset=str(FIXTURE), cache_dir=tmp_path_factory.mktemp("c"))
    return SearchService(Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny")), cfg)


def test_search_and_documents(service):
    retrieval, rerank = service.settings()
    res = service.search("reciprocal rank fusion", retrieval, rerank, k=4)
    docs = service.documents(res.ranking, 2)
    assert [d["rank"] for d in docs] == [1, 2] and docs[0]["doc_id"] == "d07"
    assert not RUN_LOCK.locked()


@pytest.mark.parametrize(
    ("retrieval", "rerank", "message"),
    [
        ({"dense_model": "nope"}, None, "nope"),
        ({"method": "hybrid"}, None, "dense_model"),
        (None, {"model": "no/reranker"}, "no/reranker"),
    ],
)
def test_impossible_settings_are_bad_requests(service, retrieval, rerank, message):
    with pytest.raises(BadRequest, match=message):
        service.settings(retrieval, rerank)


def test_gate_without_a_config_is_a_bad_request(service):
    with pytest.raises(BadRequest, match="no gate config"):
        service.check_gate_ready()
