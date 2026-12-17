"""arXiv demo corpus: stream the Kaggle metadata zip twice, keep the newest matching papers.

Pass 1 keeps only (date, id) of matching records; pass 2 collects the kept papers and the
latency-query titles. The zip is never extracted.
"""

import hashlib
import json
import os
import random
import re
import time
import zipfile
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path

from ragscope.data.dataset import Dataset, Doc, Query

CATEGORIES = frozenset({"cs.CL", "cs.LG", "cs.AI", "cs.IR"})
ARXIV_DIR = Path("data/processed/arxiv")
MEMBER = "arxiv-metadata-oai-snapshot.json"


def clean(text: str) -> str:
    """Collapse every whitespace run (including line breaks) to one space and strip."""
    return re.sub(r"\s+", " ", text).strip()


def v1_date(record: dict) -> datetime:
    """Date of the first version (v1), in UTC. arXiv writes GMT; a date without a zone
    is read as UTC too, so the order never depends on the machine's time zone."""
    date = parsedate_to_datetime(record["versions"][0]["created"])
    return date.replace(tzinfo=UTC) if date.tzinfo is None else date.astimezone(UTC)


def to_paper(record: dict) -> dict:
    return {
        "id": record["id"],
        "title": clean(record["title"]),
        "abstract": clean(record["abstract"]),
        "authors": clean(record["authors"]),
        "date": v1_date(record).date().isoformat(),
        "categories": record["categories"].split(),
        "url": f"https://arxiv.org/abs/{record['id']}",
    }


def _records(zip_path: Path):
    with zipfile.ZipFile(zip_path) as z, z.open(MEMBER) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _matches_categories(rec: dict) -> bool:
    return bool(CATEGORIES & set(rec["categories"].split()))


def sample_unindexed(
    zip_path: Path, indexed_ids: set[str], n: int, seed: int, cache_dir: Path | None = None
) -> list[dict]:
    """Reservoir-sample `n` matching papers that are not indexed, in one streaming pass.

    Returns paper dicts (as `to_paper`) sorted by id; the same seed gives the same sample.
    With `cache_dir`, the sample is kept on disk keyed by (indexed ids, n, seed), so a rerun
    skips the ~10 min zip scan."""
    if cache_dir is None:
        return _sample_unindexed(zip_path, indexed_ids, n, seed)
    ids_hash = hashlib.sha256("\n".join(sorted(indexed_ids)).encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"arxiv_unindexed_{ids_hash}_n{n}_s{seed}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    sample = _sample_unindexed(zip_path, indexed_ids, n, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(sample, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return sample


def _sample_unindexed(zip_path: Path, indexed_ids: set[str], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    reservoir: list[dict] = []
    seen = 0
    for rec in _records(zip_path):
        if rec["id"] in indexed_ids or not _matches_categories(rec):
            continue
        seen += 1
        if len(reservoir) < n:
            reservoir.append(to_paper(rec))
        elif (j := rng.randrange(seen)) < n:
            reservoir[j] = to_paper(rec)
    return sorted(reservoir, key=lambda p: p["id"])


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def ingest_arxiv(
    zip_path: Path,
    out_dir: Path,
    n_keep: int = 200_000,
    n_queries: int = 200,
    seed: int = 42,
) -> dict:
    """Write corpus.jsonl (newest first) and latency_queries.jsonl; return the ingest stats."""
    start = time.perf_counter()
    n_scanned = 0
    matched: list[tuple[datetime, str]] = []
    for rec in _records(zip_path):
        n_scanned += 1
        if _matches_categories(rec):
            matched.append((v1_date(rec), rec["id"]))
    matched.sort(key=lambda m: (-m[0].timestamp(), m[1]))
    kept = matched[:n_keep]
    kept_ids = [i for _, i in kept]
    unselected = sorted(i for _, i in matched[n_keep:])
    if n_queries > len(unselected):
        raise ValueError(
            f"{n_queries} latency queries requested, {len(unselected)} papers unselected"
        )
    query_ids = random.Random(seed).sample(unselected, n_queries)

    keep_set, query_set = set(kept_ids), set(query_ids)
    papers: dict[str, dict] = {}
    titles: dict[str, str] = {}
    for rec in _records(zip_path):
        if rec["id"] in keep_set:
            papers[rec["id"]] = to_paper(rec)
        elif rec["id"] in query_set:
            titles[rec["id"]] = clean(rec["title"])

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "corpus.jsonl", [papers[i] for i in kept_ids])
    _write_jsonl(
        out_dir / "latency_queries.jsonl",
        [{"_id": f"lq{n:03d}", "text": titles[i]} for n, i in enumerate(query_ids)],
    )
    return {
        "n_scanned": n_scanned,
        "n_matched": len(matched),
        "n_kept": len(kept),
        "date_min": papers[kept_ids[-1]]["date"] if kept_ids else None,
        "date_max": papers[kept_ids[0]]["date"] if kept_ids else None,
        "n_queries": n_queries,
        "seed": seed,
        "seconds": round(time.perf_counter() - start, 1),
    }


def load_arxiv(processed_dir: Path) -> Dataset:
    """Load the processed corpus; no qrels, so only latency can be measured on it."""
    if not (processed_dir / "corpus.jsonl").is_file():
        raise FileNotFoundError(
            f"{processed_dir / 'corpus.jsonl'} not found: run `ragscope ingest --dataset arxiv` "
            "from the repository root first"
        )
    docs, meta = {}, {}
    with open(processed_dir / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            docs[p["id"]] = Doc(p["id"], p["title"], p["abstract"])
            meta[p["id"]] = {k: p[k] for k in ("authors", "date", "categories", "url")}
    with open(processed_dir / "latency_queries.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    queries = {r["_id"]: Query(r["_id"], r["text"]) for r in rows}
    return Dataset(name="arxiv", docs=docs, queries=queries, qrels={}, meta=meta)
