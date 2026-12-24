"""Owner labels: a blind CSV of sampled questions and judged claims, and its import with kappa.

`export_labels` writes one CSV with two kinds of rows, shuffled (seeded):
  question  a usable test question and its source abstract; the owner fills `sensible`,
            `answerable_from_gold` and `gold_correct`
  claim     a judged claim and the text of the sources it cites; the owner fills `supported`
Cells take `yes` or `no`. The CSV holds no judge labels, generator or model names; the hidden
`key.json` maps each opaque row id back to its item and holds the judge and NLI labels.

Claims are drawn in two strata (`eval/sampling.py`): hard ones first, up to `n_label_hard`, then
easy ones. Only the key says which is which.

`import_labels` reports yes-rates for the question columns per question type (for traps and
unindexed questions "no" on `answerable_from_gold` is the intended answer), and the weighted
agreement of the judge and of the NLI model with the owner on the claims. Blank or unrecognised
cells are skipped and counted.
"""

import csv
import datetime as dt
import json
import random
from pathlib import Path

from ragscope.config import AnswerEvalConfig, PipelineConfig, load_config
from ragscope.data.beir import dataset_name, load_dataset
from ragscope.eval.answers import load_items
from ragscope.eval.faithfulness import (
    cited_source_text,
    load_judged_claims,
)
from ragscope.eval.sampling import NLI_THRESHOLD, draw, is_hard, weighted_agreement

QUESTION_COLUMNS = ["sensible", "answerable_from_gold", "gold_correct"]
CSV_COLUMNS = [
    "row_id",
    "kind",
    "question",
    "claim",
    "source_text",
    *QUESTION_COLUMNS,
    "supported",
    "notes",
]


def export_labels(cfg: AnswerEvalConfig, out_dir: Path = Path("labels")) -> tuple[Path, Path]:
    """Write `labels.csv` and `key.json` to `out_dir`; return both paths."""
    pipe_cfg = load_config(cfg.pipeline_config)
    _, questions = load_items(cfg, "test")
    claims = [c for c in load_judged_claims(cfg) if c["cited_doc_ids"] and c["judge"] is not None]
    other = _cross_check_verdicts(pipe_cfg)
    hard = [is_hard(c, other.get((c["generator"], c["qid"], c["claim_index"]))) for c in claims]
    dataset = load_dataset(pipe_cfg.dataset, pipe_cfg.split)

    rng = random.Random(cfg.seed)
    entries = []  # (csv fields, key entry)
    for q in rng.sample(questions, min(cfg.n_label_questions, len(questions))):
        entries.append(
            (
                {"kind": "question", "question": q["question"], "source_text": q["source_text"]},
                {"kind": "question", "qid": q["qid"], "type": q["type"]},
            )
        )
    sample, population = draw(claims, hard, cfg.n_label_claims, cfg.n_label_hard, rng)
    for stratum, c in sample:
        source = cited_source_text(dataset, c["cited_doc_ids"])
        entries.append(
            (
                {"kind": "claim", "claim": c["text"], "source_text": source},
                {
                    "kind": "claim",
                    "stratum": stratum,
                    "generator": c["generator"],
                    "qid": c["qid"],
                    "claim_index": c["claim_index"],
                    "judge": c["judge"],
                    "nli": c["nli"],
                },
            )
        )
    rng.shuffle(entries)

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, key_path = out_dir / "labels.csv", out_dir / "key.json"
    key = {}
    # utf-8-sig so that spreadsheet programs read the accents in abstracts correctly.
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, restval="")
        writer.writeheader()
        for i, (fields, entry) in enumerate(entries, start=1):
            row_id = f"r{i:03d}"
            writer.writerow({"row_id": row_id, **fields})
            key[row_id] = entry
    saved = {"seed": cfg.seed, "claim_population": population, "rows": key}
    key_path.write_text(json.dumps(saved, indent=1), encoding="utf-8")
    return csv_path, key_path


def _cross_check_verdicts(pipe_cfg: PipelineConfig) -> dict[tuple[str, str, int], bool]:
    """The cross-check labels when that run is done; {} before it."""
    path = pipe_cfg.results_dir / dataset_name(pipe_cfg.dataset) / "cross_check.json"
    if not path.is_file():
        return {}
    items = json.loads(path.read_text(encoding="utf-8"))["items"]
    return {
        (i["generator"], i["qid"], i["claim_index"]): i["cross_check"]
        for i in items
        if i["cross_check"] is not None
    }


def _yes_rate(values: list[bool]) -> dict:
    n_yes = sum(values)
    return {"n": len(values), "n_yes": n_yes, "yes_rate": n_yes / len(values) if values else None}


def import_labels(cfg: AnswerEvalConfig, csv_path: Path, key_path: Path) -> Path:
    """Score the filled CSV against the key; write `results/<dataset>/labels.json`."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"labels CSV not found: {csv_path}")
    if not key_path.is_file():
        raise FileNotFoundError(f"labels key not found: {key_path}")
    saved = json.loads(key_path.read_text(encoding="utf-8"))
    key, population = saved["rows"], saved["claim_population"]
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    counts = {"blank": 0, "unrecognised": 0}

    def parse(cell: str | None) -> bool | None:
        value = (cell or "").strip().lower()
        if value in ("yes", "no"):
            return value == "yes"
        counts["blank" if not value else "unrecognised"] += 1
        return None

    questions: dict[str, dict[str, list[bool]]] = {}  # type -> column -> labels
    judge_pairs, nli_pairs = [], []
    for row in rows:
        entry = key.get(row["row_id"])
        if entry is None:
            raise ValueError(f"row {row['row_id']!r} is not in {key_path}")
        if entry["kind"] == "question":
            by_column = questions.setdefault(entry["type"], {c: [] for c in QUESTION_COLUMNS})
            for column in QUESTION_COLUMNS:
                label = parse(row[column])
                if label is not None:
                    by_column[column].append(label)
            continue
        owner = parse(row["supported"])
        if owner is None:
            continue
        judge_pairs.append((entry["stratum"], entry["judge"], owner))
        if entry["nli"] is not None:
            nli_pairs.append((entry["stratum"], entry["nli"] >= NLI_THRESHOLD, owner))

    result = {
        "questions_by_type": {
            type_: {column: _yes_rate(values) for column, values in by_column.items()}
            for type_, by_column in sorted(questions.items())
        },
        "n_blank": counts["blank"],
        "n_unrecognised": counts["unrecognised"],
        "judge_vs_owner": weighted_agreement(judge_pairs, population) if judge_pairs else None,
        "nli_vs_owner": weighted_agreement(nli_pairs, population) if nli_pairs else None,
        "nli_threshold": NLI_THRESHOLD,
        "finished_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    pipe_cfg = load_config(cfg.pipeline_config)
    path = pipe_cfg.results_dir / dataset_name(pipe_cfg.dataset) / "labels.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return path
