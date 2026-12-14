import json
from pathlib import Path

import pytest

from ragscope.data.dataset import load_beir_dir

FIXTURE = Path(__file__).parent / "fixtures" / "tiny"


def test_fixture_sizes():
    ds = load_beir_dir(FIXTURE, name="fixture")
    assert len(ds.docs) == 30
    assert len(ds.queries) == 10
    assert set(ds.qrels) == set(ds.queries)  # every query has at least one judgment
    assert ds.docs["d07"].title == "Reciprocal rank fusion"


def test_dangling_qrel_rejected(tmp_path):
    (tmp_path / "corpus.jsonl").write_text(
        json.dumps({"_id": "a", "title": "", "text": "x"}) + "\n"
    )
    (tmp_path / "queries.jsonl").write_text(json.dumps({"_id": "q", "text": "x"}) + "\n")
    (tmp_path / "qrels.tsv").write_text("query-id\tcorpus-id\tscore\nq\tmissing\t1\n")
    with pytest.raises(ValueError, match="missing"):
        load_beir_dir(tmp_path, name="broken")
