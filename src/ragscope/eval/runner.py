"""Run one retrieval config end to end and save everything needed to recompute comparisons."""

import datetime as dt
import json
from pathlib import Path

import numpy as np

from ragscope.config import PipelineConfig
from ragscope.data.beir import dataset_name, load_dataset
from ragscope.environment import environment
from ragscope.eval.metrics import METRICS, evaluate
from ragscope.llm import make_client
from ragscope.pipeline import Pipeline
from ragscope.rewrite import PROMPT_VERSION, rewrite_query
from ragscope.seed import set_seed


def result_path(cfg: PipelineConfig) -> Path:
    return cfg.results_dir / dataset_name(cfg.dataset) / cfg.split / f"{cfg.name}.json"


def index_record_path(cfg: PipelineConfig) -> Path:
    return cfg.results_dir / dataset_name(cfg.dataset) / "index" / f"{cfg.name}.json"


def run_index(cfg: PipelineConfig) -> Path:
    """Build or reuse every index the config needs and save how long each stage took.

    A stage reused from cache reports None. It then keeps the seconds measured when it was
    built (from the existing record), so indexing a second time never erases a measurement.
    """
    dataset = load_dataset(cfg.dataset, cfg.split)
    pipeline = Pipeline(cfg, dataset)
    path = index_record_path(cfg)
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    same_corpus = old.get("fingerprint") == pipeline.fingerprint
    old_seconds = old.get("index_seconds", {}) if same_corpus else {}
    seconds = {
        stage: s if s is not None else old_seconds.get(stage)
        for stage, s in pipeline.index_seconds.items()
    }
    record = {
        "config": cfg.model_dump(mode="json"),
        "n_docs": len(dataset.docs),
        "fingerprint": pipeline.fingerprint,
        "index_seconds": seconds,
        "environment": environment(),
        "finished_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return path


def _latency_ms(per_query: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """p50/p95 per stage. A stage that only some queries ran (e.g. `rewrite_fusion` when
    multi_query fell back to the original query) is summarised over those queries, with `n`."""
    stages = list(dict.fromkeys(stage for t in per_query for stage in t))
    out = {}
    for stage in stages:
        ms = np.array([t[stage] for t in per_query if stage in t]) * 1000
        out[stage] = {"p50": float(np.percentile(ms, 50)), "p95": float(np.percentile(ms, 95))}
        if len(ms) < len(per_query):
            out[stage]["n"] = len(ms)
    return out


def run_config(cfg: PipelineConfig) -> Path:
    set_seed(cfg.seed)
    dataset = load_dataset(cfg.dataset, cfg.split)
    pipeline = Pipeline(cfg, dataset)

    query_ids = sorted(dataset.queries)
    pipeline.search(dataset.queries[query_ids[0]].text)  # warm-up (CUDA init), not timed

    rewrites = {}
    if cfg.rewrite.mode != "none":
        # Phase 1: every rewrite, so LLM time never mixes into retrieval timing. The disk cache
        # makes a rerun (or a rerun after a crash) skip the calls that already finished.
        llm = make_client(cfg.llm, cfg.cache_dir)
        for qid in query_ids:
            rewrites[qid] = rewrite_query(
                llm, dataset.queries[qid].text, cfg.rewrite.mode, cfg.rewrite.n_variants
            )

    # Phase 2: timed retrieval.
    run, timings = {}, []
    for qid in query_ids:
        res = pipeline.run(
            dataset.queries[qid].text,
            cfg.retrieval,
            cfg.rerank,
            cfg.k,
            rewrite=rewrites.get(qid),
        )
        run[qid] = res.ranking
        timings.append(res.timings)

    judged = {}
    if dataset.qrels:  # a corpus without relevance judgments gets latency only
        per_query = evaluate(dataset.qrels, run)
        judged = {
            "metrics": {m: float(np.mean(list(per_query[m].values()))) for m in METRICS},
            "per_query": per_query,
        }
    rewrite_block = {}
    if rewrites:
        rewrite_block = {
            "rewrite": {
                "mode": cfg.rewrite.mode,
                "n_variants": cfg.rewrite.n_variants,
                "prompt_version": PROMPT_VERSION,
                "n_fallback": sum(r.fallback for r in rewrites.values()),
                "llm": {"backend": cfg.llm.backend, "model": cfg.llm.model},
            }
        }
    result = {
        "config": cfg.model_dump(mode="json"),
        "dataset": {
            "name": dataset_name(cfg.dataset),
            "split": cfg.split,
            "n_docs": len(dataset.docs),
            "n_queries": len(query_ids),
        },
        **judged,
        **rewrite_block,
        "latency_ms": _latency_ms(timings),
        "index_seconds": pipeline.index_seconds,
        "environment": environment(),
        "finished_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    path = result_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return path
