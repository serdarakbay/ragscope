"""The M2 arXiv section of the report, built from a fake results tree."""

import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "make_report", Path(__file__).resolve().parents[1] / "scripts" / "make_report.py"
)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)

STAGES = {"bm25": {"p50": 4.0, "p95": 6.0}, "total": {"p50": 5.5, "p95": 9.0}}


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def fake_results(tmp_path: Path) -> Path:
    arxiv = tmp_path / "arxiv"
    write(
        arxiv / "ingest.json",
        {
            "n_scanned": 3000,
            "n_matched": 1200,
            "n_kept": 1000,
            "date_min": "2020-01-01",
            "date_max": "2024-05-06",
            "n_queries": 200,
        },
    )
    write(arxiv / "index" / "bm25.json", {"index_seconds": {"bm25_index": 12.5}})
    write(
        arxiv / "index" / "hybrid_rrf.json",
        {
            "index_seconds": {
                "bm25_index": None,
                "corpus_encode": 100.0,
                "qdrant_upload": 30.0,
            }
        },
    )
    write(arxiv / "test" / "hybrid_rrf.json", {"latency_ms": STAGES})
    write(arxiv / "test" / "bm25.json", {"latency_ms": STAGES})
    return tmp_path


def test_missing_arxiv_folder_gives_no_section(tmp_path):
    assert report.arxiv_section(tmp_path) == []


def test_section_tables(tmp_path):
    text = "\n".join(report.arxiv_section(fake_results(tmp_path)))
    assert "# M2 — arXiv demo corpus" in text
    assert "| Papers kept | 1000 |" in text
    assert "| Date range (v1) | 2020-01-01 to 2024-05-06 |" in text
    assert "| bm25 | 12.5 | – | – |" in text
    assert "| bm25 | 4.0 / 6.0 | – | – | – | – | 5.5 / 9.0 |" in text


def test_null_stage_is_cached(tmp_path):
    text = "\n".join(report.arxiv_section(fake_results(tmp_path)))
    assert "| hybrid_rrf | cached | 100.0 | 30.0 |" in text


def test_configs_follow_config_order(tmp_path):
    root = fake_results(tmp_path)
    for name in ("hybrid_rrf", "bm25"):  # written out of order on purpose
        write(root / "arxiv" / "index" / f"{name}.json", {"index_seconds": {}})
    index_rows = [
        line.split(" |")[0]
        for line in report.arxiv_section(root)
        if line.startswith(("| bm25 | ", "| hybrid_rrf | ")) and " / " not in line
    ]
    assert index_rows == ["| bm25", "| hybrid_rrf"]
