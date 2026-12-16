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


def test_missing_ingest_skips_corpus_table(tmp_path):
    write(tmp_path / "arxiv" / "test" / "bm25.json", {"latency_ms": STAGES})
    text = "\n".join(report.arxiv_section(tmp_path))
    assert "Papers kept" not in text and "| bm25 | 4.0 / 6.0" in text


def test_cold_pass_table_only_when_present(tmp_path):
    root = fake_results(tmp_path)
    assert "cold" not in "\n".join(report.arxiv_section(root))
    cold = {"latency_ms": {"total": {"p50": 7.0, "p95": 8.0}}}
    write(root / "arxiv" / "cold" / "bm25.json", cold)
    text = "\n".join(report.arxiv_section(root))
    assert "cold Qdrant/OS cache" in text and "| bm25 | – | – | – | – | – | 7.0 / 8.0 |" in text


# --- M3 rewrite ablation section ---

ALL_CONFIGS = [
    "bm25",
    "dense_bge-small",
    "dense_e5-base",
    "dense_bge-base",
    "hybrid_rrf",
    "hybrid_weighted",
    "hybrid_rrf_rerank_minilm-l6",
    "hybrid_rrf_rerank_bge-reranker-base",
]
PRIMARY_CONFIGS = ["bm25", "dense_bge-base", "hybrid_weighted"]
MODES = ["rewrite", "multi_query", "hyde"]


def run_file(scores: dict[str, float], rewrite: dict | None = None) -> dict:
    data = {
        "per_query": {"nDCG@10": scores},
        "latency_ms": {"total": {"p50": 5.0, "p95": 9.0}},
    }
    if rewrite:
        data["latency_ms"]["rewrite"] = {"p50": 120.0, "p95": 300.0}
        data["rewrite"] = {"mode": rewrite["mode"], "n_fallback": 2}
    return data


def rewrite_tree(tmp_path: Path, configs: list[str]) -> Path:
    folder = tmp_path / "scifact" / "test"
    qids = [f"q{i}" for i in range(30)]
    for i, cfg in enumerate(configs):
        base = {q: 0.3 + 0.01 * ((j * 7 + i) % 9) for j, q in enumerate(qids)}
        write(folder / f"{cfg}.json", run_file(base))
        for k, mode in enumerate(MODES):
            shift = 0.02 * (k + 1) * (i % 3)  # a different effect per run, so p-values differ
            better = {
                q: min(1.0, v + shift + 0.01 * (j % 4)) for j, (q, v) in enumerate(base.items())
            }
            write(folder / f"{cfg}__{mode}.json", run_file(better, {"mode": mode}))
    return tmp_path


def test_primary_holm_over_nine(tmp_path):
    root = rewrite_tree(tmp_path, ALL_CONFIGS)
    text = "\n".join(report.rewrite_section("scifact", root))
    primary = text.split("Exploratory")[0]
    assert "Holm over 9 comparisons" in primary
    rows = [
        line
        for line in primary.splitlines()
        if line.split("|")[1:2] and line.split("|")[1].strip() in PRIMARY_CONFIGS
    ]
    assert len(rows) == 9
    ps = [report.fmt_p(p) for p in report.holm(raw_p(root, PRIMARY_CONFIGS))]
    assert [line.split("|")[-2].strip() for line in rows] == ps


def raw_p(root: Path, configs: list[str]) -> list[float]:
    folder = root / "scifact" / "test"
    out = []
    for cfg in ALL_CONFIGS:
        if cfg not in configs:
            continue
        base = json.loads((folder / f"{cfg}.json").read_text())["per_query"]["nDCG@10"]
        for mode in MODES:
            run = json.loads((folder / f"{cfg}__{mode}.json").read_text())["per_query"]["nDCG@10"]
            qids = sorted(base)
            out.append(
                report.paired_randomization_test(
                    [run[q] for q in qids], [base[q] for q in qids], report.N_RESAMPLES, report.SEED
                )
            )
    return out


def test_exploratory_holm_over_twenty_four(tmp_path):
    root = rewrite_tree(tmp_path, ALL_CONFIGS)
    text = "\n".join(report.rewrite_section("scifact", root))
    assert "Holm over all 24 comparisons" in text
    explo = text.split("Exploratory")[1].split("`*`")[0]
    rows = [line for line in explo.splitlines() if line.startswith("| ") and "__" not in line]
    rows = [r for r in rows if r.split("|")[1].strip() in ALL_CONFIGS]
    assert len(rows) == 15
    adjusted = report.holm(raw_p(root, ALL_CONFIGS))  # config-major order, 3 modes each
    expected = [
        report.fmt_p(p)
        for cfg_i, cfg in enumerate(ALL_CONFIGS)
        if cfg not in PRIMARY_CONFIGS
        for p in adjusted[cfg_i * 3 : cfg_i * 3 + 3]
    ]
    assert [r.split("|")[-2].strip() for r in rows] == expected


def test_no_rewrite_results_no_section(tmp_path):
    folder = tmp_path / "scifact" / "test"
    write(folder / "bm25.json", run_file({"q1": 0.5}))
    assert report.rewrite_section("scifact", tmp_path) == []
    assert report.rewrite_section("fiqa", tmp_path) == []


def test_m1_sections_unchanged(tmp_path, monkeypatch):
    plain = rewrite_tree(tmp_path / "a", ["bm25", "hybrid_rrf"])
    for p in (plain / "scifact" / "test").glob("*__*.json"):
        p.unlink()
    with_rewrite = rewrite_tree(tmp_path / "b", ["bm25", "hybrid_rrf"])
    monkeypatch.setattr(report, "RESULTS", plain)
    before = report.load("scifact", "test")
    monkeypatch.setattr(report, "RESULTS", with_rewrite)
    after = report.load("scifact", "test")
    assert list(after) == list(before) == ["bm25", "hybrid_rrf"]
    assert report.compare(after) == report.compare(before)
