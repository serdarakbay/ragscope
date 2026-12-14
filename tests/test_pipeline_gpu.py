"""End-to-end hybrid + rerank on the fixture with real models (downloads ~220 MB once).

Needs Qdrant running; excluded from CI by the `qdrant` marker.
"""

from pathlib import Path

import pytest

from ragscope.config import PipelineConfig
from ragscope.data.dataset import load_beir_dir
from ragscope.eval.metrics import evaluate
from ragscope.pipeline import Pipeline

pytestmark = pytest.mark.qdrant
FIXTURE = Path(__file__).parent / "fixtures" / "tiny"


def test_hybrid_rerank_on_fixture(tmp_path):
    cfg = PipelineConfig(
        name="hybrid_rerank",
        dataset=str(FIXTURE),
        cache_dir=tmp_path,
        k=10,
        retrieval={"method": "hybrid", "dense_model": "BAAI/bge-small-en-v1.5", "candidates": 20},
        rerank={"model": "cross-encoder/ms-marco-MiniLM-L6-v2", "top_n": 10},
    )
    ds = load_beir_dir(FIXTURE, name="tiny")
    try:
        pipeline = Pipeline(cfg, ds)
    except Exception as exc:  # Qdrant down
        pytest.skip(f"pipeline could not start: {exc}")

    run = {}
    for qid, q in ds.queries.items():
        run[qid], timings = pipeline.search(q.text)
    assert set(timings) == {"bm25", "dense_encode", "dense_search", "fusion", "rerank", "total"}
    ndcg = evaluate(ds.qrels, run)["nDCG@10"]
    assert sum(ndcg.values()) / len(ndcg) > 0.7
