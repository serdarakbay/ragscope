"""Download the questions, titles and abstracts of LitSearch (about 60 MB of its 2.85 GB).

    python scripts/get_litsearch.py    # needs pyarrow; writes data/raw/litsearch/

https://huggingface.co/datasets/princeton-nlp/LitSearch, licence ODC-By 1.0. Only the needed columns
of the remote files are read; the full papers stay there.
"""

import json
from pathlib import Path

REVISION = "9573fb284a1026c998df47024b888a163f0f0e25"
REPO = f"datasets/princeton-nlp/LitSearch@{REVISION}"
OUT = Path("data/raw/litsearch")


def main() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    OUT.mkdir(parents=True, exist_ok=True)
    for config, name, columns in (
        ("query", "queries", None),
        ("corpus_clean", "corpus", ["corpusid", "title", "abstract"]),
    ):
        rows = [
            row
            for path in sorted(fs.glob(f"{REPO}/{config}/*.parquet"))
            for row in pq.read_table(fs.open(path), columns=columns).to_pylist()
        ]
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(row) + "\n" for row in rows)
        print(name, len(rows))


if __name__ == "__main__":
    main()
