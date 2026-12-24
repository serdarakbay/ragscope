"""Calibrate the evidence gate: per-item signals and errors, candidate choice, threshold."""

import hashlib
from pathlib import Path

import numpy as np

from ragscope.config import PipelineConfig
from ragscope.gate.calibrate import (
    Standardizer,
    aurc,
    cv_aurc_logistic,
    fit_logistic,
    threshold_for_risk,
)
from ragscope.gate.gate import GateConfig, evidence_score
from ragscope.gate.signals import K_AGREE, SIGNALS, compute_signals

CANDIDATES = (*SIGNALS, "logistic")  # tie order in AURC


def item_signals(
    pipeline, reranker, cfg: PipelineConfig, items: list[dict], k_context: int = 5
) -> list[dict]:
    """Signals and error (assuming the system answers) for each item.

    answerable: error iff gold is not among the top `k_context` sources; unindexed and trap:
    always an error. Flagged items are returned too; the caller leaves them out of the fit.
    """
    rows = []
    for item in items:
        res = pipeline.run(
            item["question"],
            cfg.retrieval,
            cfg.rerank,
            max(cfg.k, k_context),
            trace_depth=K_AGREE,
        )
        context = list(res.ranking)[:k_context]
        if not context:
            raise ValueError(f"retrieval returned no documents for {item['qid']}")
        scores = reranker.score(item["question"], context, pipeline.docs)
        error = True if item["type"] != "answerable" else item["gold"] not in context
        rows.append(
            {
                "qid": item["qid"],
                "type": item["type"],
                "flagged": bool(item.get("flagged")),
                "signals": compute_signals(res, scores),
                "error": error,
                "context": context,
            }
        )
    return rows


DEFAULT_RERANK_MODEL = GateConfig.model_fields["rerank_model"].default


def _provisional(
    signal: str, calib_sha256: str, rerank_model: str, target: float, k_context: int, **kw
):
    return GateConfig(
        signal=signal,
        threshold=0.0,
        target_met=False,
        calib_sha256=calib_sha256,
        rerank_model=rerank_model,
        target_risk=target,
        k_context=k_context,
        **kw,
    )


def calibrate_gate(
    rows: list[dict],
    calib_sha256: str,
    rerank_model: str = DEFAULT_RERANK_MODEL,
    target: float = 0.10,
    k_context: int = 5,
) -> tuple[GateConfig, dict]:
    """Choose the signal with the lowest AURC (logistic: CV AURC) and its threshold.

    The report keeps the refit logistic model (`logistic`) even when a single signal wins, so the
    test-split eval can draw its curve; `logistic_gate(report)` rebuilds it.
    """
    fit = [r for r in rows if not r["flagged"]]
    if not fit:
        raise ValueError("no unflagged calibration items")
    ids = [r["qid"] for r in fit]
    error = [r["error"] for r in fit]
    X = np.array([[r["signals"][s] for s in SIGNALS] for r in fit], dtype=float)

    gates: dict[str, GateConfig] = {}
    auc: dict[str, float] = {}
    for s in SIGNALS:
        gates[s] = _provisional(s, calib_sha256, rerank_model, target, k_context)
        auc[s] = aurc(X[:, SIGNALS.index(s)], error, ids)
    auc["logistic"] = cv_aurc_logistic(X, error, ids)
    std = Standardizer.fit(X)
    w, b = fit_logistic(X, ~np.asarray(error, dtype=bool))
    logistic_fit = {
        "weights": [float(v) for v in w],
        "bias": b,
        "mean": [float(v) for v in std.mean],
        "std": [float(v) for v in std.std],
    }
    gates["logistic"] = _provisional(
        "logistic", calib_sha256, rerank_model, target, k_context, **logistic_fit
    )

    report: dict = {"candidates": {}, "logistic": logistic_fit, "calib_sha256": calib_sha256}
    final: dict[str, GateConfig] = {}
    for name in CANDIDATES:
        # same scoring path as serving, so the threshold matches it bit for bit
        conf = [evidence_score(r["signals"], gates[name]) for r in fit]
        threshold, met = threshold_for_risk(conf, error, ids, target)
        final[name] = gates[name].model_copy(update={"threshold": threshold, "target_met": met})
        answered = [e for c, e in zip(conf, error, strict=True) if c >= threshold]
        report["candidates"][name] = {
            "aurc": auc[name],
            "aurc_kind": "cv" if name == "logistic" else "in_sample",
            "threshold": threshold,
            "target_met": met,
            "coverage": len(answered) / len(fit),
            "risk": float(np.mean(answered)) if answered else 0.0,
        }
    chosen = min(CANDIDATES, key=lambda n: (auc[n], CANDIDATES.index(n)))
    report["chosen"] = chosen
    report["target_risk"] = target
    by_type: dict[str, int] = {}
    for r in fit:
        by_type[r["type"]] = by_type.get(r["type"], 0) + 1
    report["n_by_type"] = by_type
    report["n_fit"] = len(fit)
    report["n_flagged_excluded"] = len(rows) - len(fit)
    report["rerank_model"] = rerank_model
    report["k_context"] = k_context
    return final[chosen], report


def logistic_gate(report: dict) -> GateConfig:
    """The calibrated logistic candidate from a `calibrate_gate` report."""
    if "logistic" not in report or "calib_sha256" not in report:
        raise ValueError("calibration report has no logistic fit; re-run calibrate-gate")
    cand = report["candidates"]["logistic"]
    return GateConfig(
        signal="logistic",
        threshold=cand["threshold"],
        target_met=cand["target_met"],
        target_risk=report["target_risk"],
        calib_sha256=report["calib_sha256"],
        rerank_model=report.get("rerank_model", DEFAULT_RERANK_MODEL),
        k_context=report.get("k_context", 5),
        **report["logistic"],
    )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_parts(cfg):
    """Heavy objects for the CLI: the serve pipeline, the reranker, the pipeline config."""
    from ragscope.config import load_config
    from ragscope.data.beir import load_dataset
    from ragscope.pipeline import Pipeline
    from ragscope.rerank.cross_encoder import CrossEncoderReranker

    pipe_cfg = load_config(cfg.pipeline_config)
    pipeline = Pipeline(pipe_cfg, load_dataset(pipe_cfg.dataset, pipe_cfg.split))
    return pipeline, CrossEncoderReranker(DEFAULT_RERANK_MODEL), pipe_cfg
