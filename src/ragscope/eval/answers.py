"""Answer eval runner: retrieve, generate a cited answer for every question, score the answers.

Retrieval is the serve pipeline config with rewrite `none`; the top `k_context` docs are the
sources, as in /ask. Metrics (None when nothing can be measured):
  hit_rate            answerable: gold doc is among the sources
  citation_recall     answerable: 1 if gold is cited, else 0 (an abstaining answer counts as 0)
  citation_precision  answerable answers with a valid citation: share of cited docs that are gold
  abstention_rate     share of answers that abstain, per question type; unindexed items that
                      screening flagged (an indexed paper may answer them) are kept apart as
                      `unindexed_flagged`
  uncited_rate        share of all answers that neither abstain nor cite
"""

import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ragscope.config import AnswerEvalConfig, load_config, load_llm_config
from ragscope.data import arxiv
from ragscope.data.beir import dataset_name, load_dataset
from ragscope.eval.runner import _latency_ms
from ragscope.generate.answer import PROMPT_VERSION, answer_question
from ragscope.llm import make_client
from ragscope.pipeline import Pipeline
from ragscope.seed import set_seed


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _group(row: dict) -> str:
    return f"{row['type']}_flagged" if row["flagged"] else row["type"]


def _metrics(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["type"] == "answerable"]
    cited = [r for r in answerable if r["cited_doc_ids"]]
    groups = sorted({_group(r) for r in rows})
    return {
        "hit_rate": _mean([r["gold"] in r["context"] for r in answerable]),
        "citation_recall": _mean(
            [r["gold"] in r["cited_doc_ids"] and not r["abstained"] for r in answerable]
        ),
        "citation_precision": _mean(
            [
                sum(d == r["gold"] for d in r["cited_doc_ids"]) / len(r["cited_doc_ids"])
                for r in cited
            ]
        ),
        "abstention_rate": {
            g: _mean([r["abstained"] for r in rows if _group(r) == g]) for g in groups
        },
        "uncited_rate": _mean([r["uncited"] for r in rows]),
    }


def load_items(
    cfg: AnswerEvalConfig, split: str, filename: str | None = None
) -> tuple[list[dict], list[dict]]:
    """Items of `split`, and the ones the runner uses (parsed, under max_jaccard). The M3 set holds
    dev and test; any other split is a separate set with its own file."""
    if filename is None:
        filename = "answer_set.jsonl" if split in ("dev", "test") else f"{split}_set.jsonl"
    items = [
        json.loads(line)
        for line in (arxiv.ARXIV_DIR / filename).read_text("utf-8").splitlines()
        if line.strip()
    ]
    in_split = [i for i in items if i["split"] == split]
    usable = [i for i in in_split if not i["fallback"]]  # a fallback item has no question
    if cfg.max_jaccard is not None:
        usable = [i for i in usable if i["jaccard"] <= cfg.max_jaccard]
    return in_split, usable


def load_calib_items(cfg: AnswerEvalConfig) -> list[dict]:
    """Calibration set items the gate uses (parsed, under max_jaccard)."""
    return load_items(cfg, "calib", "calib_set.jsonl")[1]


def run_answers(
    cfg: AnswerEvalConfig,
    generator: str,
    split: str = "test",
    repeat: int | None = None,
    workers: int = 1,
) -> Path:
    """Answer every usable item; `repeat` salts the LLM cache so repeats are distinct but resumable.

    Retrieval runs sequentially (the pipeline is not thread-safe); generation runs on `workers`
    threads and rows keep the item order.
    """
    if generator not in cfg.generators:
        raise ValueError(f"unknown generator {generator!r}; choose one of {sorted(cfg.generators)}")
    pipe_cfg = load_config(cfg.pipeline_config)
    set_seed(pipe_cfg.seed)

    in_split, usable = load_items(cfg, split)
    dataset = load_dataset(pipe_cfg.dataset, pipe_cfg.split)
    pipeline = Pipeline(pipe_cfg, dataset)
    llm_cfg = load_llm_config(cfg.generators[generator])
    llm = (
        make_client(llm_cfg, pipe_cfg.cache_dir)
        if repeat is None
        else make_client(llm_cfg, pipe_cfg.cache_dir, repeat=repeat, workers=workers)
    )

    retrieved = []
    for item in usable:
        res = pipeline.run(
            item["question"],
            pipe_cfg.retrieval,
            pipe_cfg.rerank,
            max(pipe_cfg.k, cfg.k_context),
        )
        context = list(res.ranking)[: cfg.k_context]
        sources = [
            {"doc_id": d, "title": dataset.docs[d].title, "text": dataset.docs[d].text}
            for d in context
        ]
        retrieved.append((item, res, context, sources))

    def generate(entry):
        return answer_question(llm, entry[0]["question"], entry[3])

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        answered = list(pool.map(generate, retrieved))

    rows, timings = [], []
    for (item, res, context, _), answer in zip(retrieved, answered, strict=True):
        stage_seconds = dict(res.timings)
        stage_seconds["generation"] = answer.seconds
        stage_seconds["total"] += answer.seconds
        timings.append(stage_seconds)
        rows.append(
            {
                "qid": item["qid"],
                "type": item["type"],
                "gold": item["gold"],
                "flagged": item["flagged"],
                "question": item["question"],
                "context": context,
                "answer": answer.text,
                "cited_doc_ids": answer.cited_doc_ids,
                "invalid_citations": answer.invalid_citations,
                "abstained": answer.abstained,
                "uncited": answer.uncited,
                "cached": answer.cached,
                "timings_ms": {s: round(t * 1000, 3) for s, t in stage_seconds.items()},
            }
        )

    metrics = _metrics(rows)
    metrics["latency_ms"] = _latency_ms(timings) if timings else {}
    result = {
        "generator": {"name": generator, "backend": llm_cfg.backend, "model": llm_cfg.model},
        "prompt_version": PROMPT_VERSION,
        "split": split,
        "max_jaccard": cfg.max_jaccard,
        "k_context": cfg.k_context,
        "workers": workers,
        "n_excluded_fallback": sum(i["fallback"] for i in in_split),
        "metrics": metrics,
        "per_question": rows,
        "finished_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    if workers > 1:  # not comparable to the sequential M3 latencies
        result["latency_note"] = f"generation latency includes queueing at concurrency {workers}"
    out_dir = pipe_cfg.results_dir / dataset_name(pipe_cfg.dataset) / "answers"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if repeat is None else f"__r{repeat}__c{workers}"
    path = out_dir / f"{generator}__{split}{suffix}.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return path
