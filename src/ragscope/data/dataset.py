"""One in-memory shape for every retrieval dataset (fixture now, BEIR via ir_datasets in M1)."""

import csv
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    text: str

    @property
    def full_text(self) -> str:
        """What retrievers and rerankers see: title and body."""
        return f"{self.title} {self.text}".strip()


@dataclass(frozen=True)
class Query:
    id: str
    text: str


@dataclass
class Dataset:
    name: str
    docs: dict[str, Doc]
    queries: dict[str, Query]
    qrels: dict[str, dict[str, int]]  # query id -> {doc id: relevance}
    meta: dict[str, dict] = field(default_factory=dict)  # doc id -> display metadata (arXiv)


def corpus_fingerprint(docs: dict[str, Doc]) -> str:
    """SHA-256 over every doc's id, title and text, in order.

    It changes when a doc is added, removed, reordered or edited, so caches and Qdrant
    collections keyed on it can never serve a different corpus of the same size.
    """
    h = hashlib.sha256()
    for d in docs.values():
        h.update(f"{d.id}\x00{d.title}\x00{d.text}\x00".encode())
    return h.hexdigest()


def load_beir_dir(path: str | Path, name: str) -> Dataset:
    """Load a folder in BEIR format: corpus.jsonl, queries.jsonl, qrels.tsv (with header)."""
    path = Path(path)
    docs = {}
    for row in _read_jsonl(path / "corpus.jsonl"):
        docs[row["_id"]] = Doc(row["_id"], row.get("title", ""), row["text"])
    queries = {
        row["_id"]: Query(row["_id"], row["text"]) for row in _read_jsonl(path / "queries.jsonl")
    }

    qrels: dict[str, dict[str, int]] = {}
    with open(path / "qrels.tsv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qid, did = row["query-id"], row["corpus-id"]
            if qid not in queries or did not in docs:
                raise ValueError(f"qrels row points to unknown id: query={qid!r} doc={did!r}")
            qrels.setdefault(qid, {})[did] = int(row["score"])

    return Dataset(name=name, docs=docs, queries=queries, qrels=qrels)


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
