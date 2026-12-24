"""EXPLORATORY, run after the test result was known: would the gate help if the calibration set had
the test set's mix of question types?

Only the threshold changes. The logistic signal and its weights stay as calibrated, and the rule is
the same (widest coverage with risk <= 10%), but each calibration item counts as
(share of its type in the test set) / (share of its type in the calibration set). This uses the
test set's type counts, not its answers or errors. `configs/arxiv/gate.yaml` is not touched.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ragscope.config import load_answer_eval_config
from ragscope.eval.answers import load_calib_items, load_items
from ragscope.gate import run as gate_run
from ragscope.gate.evaluate import evaluate_gate
from ragscope.gate.gate import evidence_score

TARGET = 0.10


def type_weights(calib_types: list[str], test_types: list[str]) -> dict[str, float]:
    calib, test = Counter(calib_types), Counter(test_types)
    return {t: (test[t] / len(test_types)) / (n / len(calib_types)) for t, n in calib.items()}


def weighted_threshold(conf, error, weight, target: float) -> tuple[float, bool, float, float]:
    """(threshold, target met, weighted coverage, weighted risk) of the widest prefix with
    risk <= target, else of the lowest-risk prefix. Prefixes end only between different scores."""
    order = np.argsort(-np.asarray(conf), kind="stable")
    c = np.asarray(conf, dtype=float)[order]
    w = np.asarray(weight, dtype=float)[order]
    cum = np.cumsum(w)
    risk = np.cumsum(w * np.asarray(error, dtype=float)[order]) / cum
    ends = np.flatnonzero(np.append(c[:-1] != c[1:], True))
    ok = ends[risk[ends] <= target]
    i = ok[-1] if len(ok) else ends[risk[ends] == risk[ends].min()][-1]
    return float(c[i]), bool(len(ok)), float(cum[i] / cum[-1]), float(risk[i])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/arxiv/answer_eval.yaml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    cfg = load_answer_eval_config(args.config)
    gate_dir = args.results_dir / "arxiv" / "gate"
    calibration = json.loads((gate_dir / "calibration.json").read_text(encoding="utf-8"))
    gate = gate_run.logistic_gate(calibration)

    pipeline, reranker, pipe_cfg = gate_run.build_parts(cfg)
    calib, test = (
        gate_run.item_signals(pipeline, reranker, pipe_cfg, items, cfg.k_context)
        for items in (load_calib_items(cfg), load_items(cfg, "test")[1])
    )
    fit = [r for r in calib if not r["flagged"]]
    conf = [evidence_score(r["signals"], gate) for r in fit]
    error = [r["error"] for r in fit]
    # Equal weights must give back the frozen gate, or these are not the calibrated signals.
    same = weighted_threshold(conf, error, [1.0] * len(fit), TARGET)[0]
    if abs(same - gate.threshold) > 1e-6:
        raise SystemExit(f"unweighted threshold {same} is not the frozen {gate.threshold}")

    weights = type_weights([r["type"] for r in fit], [r["type"] for r in test if not r["flagged"]])
    threshold, met, coverage, risk = weighted_threshold(
        conf, error, [weights[r["type"]] for r in fit], TARGET
    )
    new_gate = gate.model_copy(update={"threshold": threshold, "target_met": met})
    result = {
        "note": "exploratory: designed after the test result was known",
        "type_weights": weights,
        "frozen_threshold": gate.threshold,
        "threshold": threshold,
        "target_met": met,
        "calib_weighted": {"coverage": coverage, "risk": risk},
        "test": {},
    }
    for name in cfg.generators:
        path = args.results_dir / "arxiv" / "answers" / f"{name}__test.json"
        rows = json.loads(path.read_text(encoding="utf-8"))["per_question"]
        ev = evaluate_gate(test, new_gate, {r["qid"]: r for r in rows})
        result["test"][name] = {
            "systems": ev["systems"],
            "paired_error_diff_vs_model_only": ev["paired_error_diff_vs_model_only"],
        }
    out = gate_dir / "exploratory_reweight.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(out, json.dumps({k: v for k, v in result.items() if k != "test"}, indent=1))
    for name, ev in result["test"].items():
        for system, m in ev["systems"].items():
            print(name, system, m["coverage"], m["risk"], m["false_abstention_rate"])


if __name__ == "__main__":
    main()
