"""Gate eval on the test split: model-only vs gate-only vs gate-then-model.

Error rule (retrieval-level, as in calibration): an answered answerable item is an error iff
gold is not in the top-k context; an answered unindexed (not flagged) or trap item is an error;
abstaining is never an error. Flagged unindexed items are left out of coverage, risk and CIs and
are reported apart as an abstention rate per system.
"""

import json
from pathlib import Path

from ragscope.eval.stats import paired_bootstrap_ci
from ragscope.gate.calibrate import aurc, risk_coverage
from ragscope.gate.gate import GateConfig, evidence_score, passes
from ragscope.gate.signals import SIGNALS

SYSTEMS = ("model_only", "gate_only", "gate_then_model")
BASELINE = "model_only"
N_RESAMPLES = 10_000
SEED = 42
GROUPS = ("unindexed", "trap", "unindexed_flagged")


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _answers(system: str, gate_ok: bool, model_abstained: bool) -> bool:
    if system == "model_only":
        return not model_abstained
    if system == "gate_only":
        return gate_ok
    return gate_ok and not model_abstained


def evaluate_gate(
    rows: list[dict],
    gate: GateConfig,
    answers: dict[str, dict],
    faithfulness: dict[str, float | None] | None = None,
    logistic: GateConfig | None = None,
) -> dict:
    """Result for `rows` (item_signals output on the usable test items).

    `answers` maps qid to its M3 answer row; `faithfulness` maps qid to the judge's per-answer
    score (None, or a missing file, leaves the metric None). `logistic` is the calibrated logistic
    candidate for its curve (default: `gate` itself when it is the logistic one).
    """
    missing = [r["qid"] for r in rows if r["qid"] not in answers]
    if missing:
        raise ValueError(f"no M3 answer for {len(missing)} items, e.g. {missing[0]}")
    for r in rows:  # the gate must judge the very context the M3 answer was written from
        if r["context"] != answers[r["qid"]]["context"]:
            raise ValueError(
                f"retrieval context for {r['qid']} differs from its M3 answer row; "
                "the index or pipeline config changed since eval-answers"
            )
    if logistic is None and gate.signal == "logistic":
        logistic = gate
    if logistic is None:
        raise ValueError("the logistic curve needs the calibrated logistic gate")
    scored = [r for r in rows if not r["flagged"]]
    flagged = [r for r in rows if r["flagged"]]
    ids = [r["qid"] for r in scored]
    error = [r["error"] for r in scored]

    curves = {}
    confs = {s: [r["signals"][s] for r in scored] for s in SIGNALS}
    confs["logistic"] = [evidence_score(r["signals"], logistic) for r in scored]
    for name, conf in confs.items():
        cov, risk = risk_coverage(conf, error, ids)
        curves[name] = {
            "aurc": aurc(conf, error, ids),
            "coverage": cov.tolist(),
            "risk": risk.tolist(),
        }

    def decisions(rs: list[dict], system: str) -> list[bool]:
        return [
            _answers(
                system,
                passes(evidence_score(r["signals"], gate), gate),
                answers[r["qid"]]["abstained"],
            )
            for r in rs
        ]

    systems, per_q_error = {}, {}
    for system in SYSTEMS:
        ans = decisions(scored, system)
        errs = [float(a and r["error"]) for a, r in zip(ans, scored, strict=True)]
        per_q_error[system] = errs
        n_answered = sum(ans)
        abst = {}
        for g in GROUPS:
            if g == "unindexed_flagged":
                grp = [not a for a, r in zip(decisions(flagged, system), flagged, strict=True)]
            else:
                grp = [not a for a, r in zip(ans, scored, strict=True) if r["type"] == g]
            abst[g] = _mean([float(x) for x in grp])
        answerable = [
            r for a, r in zip(ans, scored, strict=True) if a and r["type"] == "answerable"
        ]
        cited = [answers[r["qid"]] for r in answerable if answers[r["qid"]]["cited_doc_ids"]]
        faith = [
            faithfulness[r["qid"]]
            for r in answerable
            if faithfulness is not None and faithfulness.get(r["qid"]) is not None
        ]
        systems[system] = {
            "n": len(scored),
            "n_answered": n_answered,
            "coverage": n_answered / len(scored) if scored else None,
            "risk": sum(errs) / n_answered if n_answered else None,
            "correct_abstention_rate": {g: abst[g] for g in GROUPS},
            "false_abstention_rate": _mean(
                [
                    float(not a)
                    for a, r in zip(ans, scored, strict=True)
                    if r["type"] == "answerable"
                ]
            ),
            # Refusals although the gold paper was in the context: the clear mistakes among them.
            "abstained_with_gold_rate": _mean(
                [
                    float(not a)
                    for a, r in zip(ans, scored, strict=True)
                    if r["type"] == "answerable" and not r["error"]
                ]
            ),
            "faithfulness": _mean(faith),
            "n_faith": len(faith),
            "n_cited": len(cited),
            "citation_precision": _mean(
                [
                    sum(d == a["gold"] for d in a["cited_doc_ids"]) / len(a["cited_doc_ids"])
                    for a in cited
                ]
            ),
        }

    vs_baseline = {}
    for system in SYSTEMS:
        if system == BASELINE:
            continue
        mean, lo, hi = paired_bootstrap_ci(
            per_q_error[system], per_q_error[BASELINE], N_RESAMPLES, SEED
        )
        vs_baseline[system] = {"mean_diff": mean, "ci_low": lo, "ci_high": hi}
    return {
        "n_scored": len(scored),
        "n_flagged": len(flagged),
        "gate": {"signal": gate.signal, "threshold": gate.threshold},
        "chosen": gate.signal,
        "curves": curves,
        "systems": systems,
        "paired_error_diff_vs_model_only": {
            "n_resamples": N_RESAMPLES,
            "seed": SEED,
            **vs_baseline,
        },
    }


def faithfulness_by_qid(path: Path) -> dict[str, float | None] | None:
    """qid -> per-answer faithfulness from the M3 judge file, or None if it is absent."""
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    return {a["qid"]: a["faithfulness"] for a in record["per_answer"]}
