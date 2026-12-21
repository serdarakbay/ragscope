"""Turn a blind labels CSV (`ragscope export-labels` format) into one offline HTML page.

    uv run python scripts/label_page.py labels/labels.csv labels/label.html

    # The 50 question rows do not need the judge, so they can be labelled first:
    uv run python scripts/label_page.py --questions labels/questions.csv labels/questions.html

The page shows one row at a time with yes / no buttons, keeps the answers in the browser
(localStorage) and downloads the filled CSV. `--questions` writes the same 50 questions that
`export-labels` will sample, with opaque row ids; it prints no item types.
"""

import argparse
import csv
import json
import random
from pathlib import Path

from ragscope.config import load_answer_eval_config
from ragscope.eval.answers import load_items
from ragscope.eval.labels import CSV_COLUMNS

CONFIG = "configs/arxiv/answer_eval.yaml"
PAGE = Path(__file__).with_name("label_page.html")


def write_questions(path: Path) -> None:
    """The question sample of `export_labels` (same seed, first draw), shuffled."""
    cfg = load_answer_eval_config(CONFIG)
    _, items = load_items(cfg, "test")
    sample = random.Random(cfg.seed).sample(items, min(cfg.n_label_questions, len(items)))
    random.Random(cfg.seed + 1).shuffle(sample)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, restval="")
        writer.writeheader()
        for i, q in enumerate(sample, start=1):
            row = {"question": q["question"], "source_text": q["source_text"]}
            writer.writerow({"row_id": f"q{i:03d}", "kind": "question", **row})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", action="store_true", help="write the CSV first")
    parser.add_argument("csv", type=Path)
    parser.add_argument("html", type=Path)
    args = parser.parse_args()
    if args.questions:
        write_questions(args.csv)
    with open(args.csv, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    data = {"name": args.csv.stem, "columns": CSV_COLUMNS, "rows": rows}
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    args.html.write_text(
        PAGE.read_text(encoding="utf-8").replace("/*DATA*/null", blob), encoding="utf-8"
    )
    print(f"{len(rows)} rows -> {args.html}")


if __name__ == "__main__":
    main()
