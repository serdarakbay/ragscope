"""BEIR datasets via ir_datasets, loaded into our Dataset shape.

`dataset` is either a BEIR name below or a path to a folder in BEIR format (the test fixture).
`dataset="arxiv"` loads the processed demo corpus (split ignored).
`split="dev"` is the split we tune on; SciFact has no dev split, so its train split plays that role.
"""

from pathlib import Path

import ir_datasets

from ragscope.data.dataset import Dataset, Doc, Query, load_beir_dir

BEIR_IDS = {
    "scifact": {"test": "beir/scifact/test", "dev": "beir/scifact/train"},
    "nfcorpus": {"test": "beir/nfcorpus/test", "dev": "beir/nfcorpus/dev"},
    "fiqa": {"test": "beir/fiqa/test", "dev": "beir/fiqa/dev"},
}


def dataset_name(dataset: str) -> str:
    """Short name used in file and collection names: 'scifact', or the fixture folder's name."""
    return dataset if dataset in BEIR_IDS else Path(dataset).name


def load_dataset(dataset: str, split: str) -> Dataset:
    if dataset == "arxiv":
        from ragscope.data import arxiv

        return arxiv.load_arxiv(arxiv.ARXIV_DIR)
    if dataset not in BEIR_IDS:
        return load_beir_dir(dataset, name=dataset_name(dataset))
    ds = ir_datasets.load(BEIR_IDS[dataset][split])

    qrels: dict[str, dict[str, int]] = {}
    for q in ds.qrels_iter():
        qrels.setdefault(q.query_id, {})[q.doc_id] = q.relevance
    # Only queries that have judgments in this split are evaluated.
    queries = {
        q.query_id: Query(q.query_id, q.text) for q in ds.queries_iter() if q.query_id in qrels
    }
    docs = {d.doc_id: Doc(d.doc_id, getattr(d, "title", ""), d.text) for d in ds.docs_iter()}

    missing = [qid for qid in qrels if qid not in queries]
    if missing:
        raise ValueError(f"{len(missing)} judged queries missing from {dataset}/{split}")
    return Dataset(name=dataset, docs=docs, queries=queries, qrels=qrels)
