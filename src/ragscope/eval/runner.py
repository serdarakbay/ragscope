"""Run one retrieval config end to end and save everything needed to recompute comparisons."""

import datetime as dt
import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path

import numpy as np

from ragscope.config import PipelineConfig
from ragscope.data.beir import dataset_name, load_dataset
from ragscope.eval.metrics import METRICS, evaluate
from ragscope.pipeline import Pipeline
from ragscope.seed import set_seed


def result_path(cfg: PipelineConfig) -> Path:
    return cfg.results_dir / dataset_name(cfg.dataset) / cfg.split / f"{cfg.name}.json"


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def _environment() -> dict:
    env = {"python": platform.python_version()}
    for pkg in ["torch", "sentence-transformers", "bm25s", "qdrant-client", "ir-measures"]:
        env[pkg] = metadata.version(pkg)
    try:
        import torch

        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        env["gpu"] = None
    try:
        env["git_commit"] = _git("rev-parse", "--short", "HEAD")
        env["git_dirty"] = bool(_git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        env["git_commit"] = env["git_dirty"] = None
    return env


def _latency_ms(per_query: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    stages = per_query[0].keys()
    out = {}
    for stage in stages:
        ms = np.array([t[stage] for t in per_query]) * 1000
        out[stage] = {"p50": float(np.percentile(ms, 50)), "p95": float(np.percentile(ms, 95))}
    return out


def run_config(cfg: PipelineConfig) -> Path:
    set_seed(cfg.seed)
    dataset = load_dataset(cfg.dataset, cfg.split)
    pipeline = Pipeline(cfg, dataset)

    query_ids = sorted(dataset.queries)
    pipeline.search(dataset.queries[query_ids[0]].text)  # warm-up (CUDA init), not timed

    run, timings = {}, []
    for qid in query_ids:
        ranking, t = pipeline.search(dataset.queries[qid].text)
        run[qid] = ranking
        timings.append(t)

    judged = {}
    if dataset.qrels:  # no relevance judgments (arXiv demo corpus) -> latency only
        per_query = evaluate(dataset.qrels, run)
        judged = {
            "metrics": {m: float(np.mean(list(per_query[m].values()))) for m in METRICS},
            "per_query": per_query,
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
        "latency_ms": _latency_ms(timings),
        "index_seconds": pipeline.index_seconds,
        "environment": _environment(),
        "finished_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    path = result_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return path
