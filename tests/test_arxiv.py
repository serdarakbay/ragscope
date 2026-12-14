import json
import zipfile

import pytest
from typer.testing import CliRunner

from ragscope.cli import app
from ragscope.data import arxiv
from ragscope.data.arxiv import ingest_arxiv, load_arxiv, to_paper


def _rec(id, cats, created, title=None, abstract="  line one\n  line two\n"):
    return {
        "id": id,
        "title": title or f"T {id}",
        "abstract": abstract,
        "authors": "A. Author",
        "categories": cats,
        "versions": [{"version": "v1", "created": created}],
    }


RECORDS = [
    _rec("a", "cs.CL", "Sun, 1 Mar 2026 10:00:00 GMT"),
    _rec("b", "math.CO cs.LG", "Sun, 1 Feb 2026 10:00:00 GMT"),
    _rec("c", "hep-ph", "Fri, 1 May 2026 10:00:00 GMT"),
    _rec("d", "cs.IR", "Sun, 1 Feb 2026 10:00:00 GMT"),
    _rec("cs/0101001", "cs.AI", "Mon, 1 Jan 2001 10:00:00 GMT"),
    _rec("e", "cs.AI", "Wed, 1 Jan 2020 10:00:00 GMT"),
    _rec("f", "cs.LG", "Tue, 1 Jan 2019 10:00:00 GMT"),
]


def _zip(tmp_path, records):
    path = tmp_path / "src.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "arxiv-metadata-oai-snapshot.json",
            "".join(json.dumps(r) + "\n" for r in records),
        )
    return path


def _jsonl(path):
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def test_ingest_selects_newest_matching(tmp_path):
    stats = ingest_arxiv(_zip(tmp_path, RECORDS), tmp_path / "out", n_keep=3, n_queries=2, seed=42)
    papers = _jsonl(tmp_path / "out" / "corpus.jsonl")
    assert [p["id"] for p in papers] == ["a", "b", "d"]  # newest first, b<d by id on equal date
    assert stats["n_scanned"] == 7 and stats["n_matched"] == 6 and stats["n_kept"] == 3
    assert papers[0]["abstract"] == "line one line two"
    assert papers[1]["categories"] == ["math.CO", "cs.LG"]
    assert papers[0]["url"] == "https://arxiv.org/abs/a" and papers[0]["date"] == "2026-03-01"


def test_latency_queries_only_from_unselected(tmp_path):
    ingest_arxiv(_zip(tmp_path, RECORDS), tmp_path / "out", n_keep=3, n_queries=2, seed=42)
    qs = _jsonl(tmp_path / "out" / "latency_queries.jsonl")
    assert len(qs) == 2 and [q["_id"] for q in qs] == ["lq000", "lq001"]
    assert {q["text"] for q in qs} <= {"T cs/0101001", "T e", "T f"}


def test_ingest_deterministic(tmp_path):
    z = _zip(tmp_path, RECORDS)
    ingest_arxiv(z, tmp_path / "o1", n_keep=3, n_queries=2, seed=42)
    ingest_arxiv(z, tmp_path / "o2", n_keep=3, n_queries=2, seed=42)
    for name in ["corpus.jsonl", "latency_queries.jsonl"]:
        assert (tmp_path / "o1" / name).read_bytes() == (tmp_path / "o2" / name).read_bytes()


def test_too_many_queries_raises(tmp_path):
    with pytest.raises(ValueError):
        ingest_arxiv(_zip(tmp_path, RECORDS), tmp_path / "out", n_keep=3, n_queries=4)


def test_old_style_id_url():
    rec = _rec("cs/0101001", "cs.AI", "Mon, 1 Jan 2001 10:00:00 GMT")
    assert to_paper(rec)["url"] == "https://arxiv.org/abs/cs/0101001"


def test_load_arxiv(tmp_path):
    ingest_arxiv(_zip(tmp_path, RECORDS), tmp_path / "out", n_keep=3, n_queries=2, seed=42)
    ds = load_arxiv(tmp_path / "out")
    assert list(ds.docs) == ["a", "b", "d"] and ds.qrels == {}
    assert ds.docs["a"].text == "line one line two" and ds.meta["b"]["date"] == "2026-02-01"
    assert len(ds.queries) == 2


def test_cli_ingest_writes_record(tmp_path, monkeypatch):
    monkeypatch.setattr(arxiv, "ARXIV_DIR", tmp_path / "processed")
    z = _zip(tmp_path, RECORDS)
    args = ["ingest", "--dataset", "arxiv", "--source", str(z), "--results-dir", str(tmp_path)]
    args += ["--n-keep", "3", "--n-queries", "2"]  # defaults exceed the 7-record zip
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    rec = json.loads((tmp_path / "arxiv" / "ingest.json").read_text(encoding="utf-8"))
    assert len(rec["zip_sha256"]) == 64 and rec["n_kept"] == 3
    assert (tmp_path / "processed" / "corpus.jsonl").exists()
