"""Gate config and the one scoring path shared by calibration, serving and the gate eval."""

import math
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

from ragscope.config import RetrievalConfig
from ragscope.gate.signals import SIGNALS

RETRIEVAL_FIELDS = ("method", "dense_model", "fusion", "rrf_k", "dense_weight")


def retrieval_fields(r: RetrievalConfig) -> dict[str, str | int | float | None]:
    """The retrieval settings that decide which documents and scores the gate sees."""
    return {f: getattr(r, f) for f in RETRIEVAL_FIELDS}


class GateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    signal: Literal["rerank_top", "margin", "agreement", "logistic"]
    threshold: float
    weights: list[float] | None = None  # logistic only, in standardised space, order SIGNALS
    bias: float | None = None
    mean: list[float] | None = None
    std: list[float] | None = None
    rerank_model: str = "BAAI/bge-reranker-base"
    target_risk: float = 0.10
    k_context: int = 5  # context docs the gate was calibrated on; older configs lack it
    target_met: bool
    calib_sha256: str
    # What the calibration ran on; None (older configs) means a request is never `calibrated`.
    dataset: str | None = None
    retrieval: dict[str, str | int | float | None] | None = None


def load_gate_config(path: str | Path) -> GateConfig:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Gate config file not found: {path}")
    return GateConfig(**(yaml.safe_load(path.read_text(encoding="utf-8")) or {}))


def write_gate_config(g: GateConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(g.model_dump(), sort_keys=False), encoding="utf-8")


def evidence_score(signals: dict[str, float], g: GateConfig) -> float:
    """Higher = more evidence. A single signal is returned as is; logistic gives P(answer)."""
    if g.signal != "logistic":
        return float(signals[g.signal])
    if g.weights is None or g.bias is None or g.mean is None or g.std is None:
        raise ValueError("logistic gate needs weights, bias, mean and std")
    z = g.bias + sum(
        w * (signals[name] - m) / s
        for name, w, m, s in zip(SIGNALS, g.weights, g.mean, g.std, strict=True)
    )
    z = max(-500.0, min(500.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def passes(score: float, g: GateConfig) -> bool:
    return score >= g.threshold
