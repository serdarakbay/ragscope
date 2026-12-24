"""Confirmation test 2 (docs/EVAL_PROTOCOL.md, section 7): the reweighted gate threshold.

A gate in front of the model can only take answers away, so fewer errors than the model alone
proves nothing. The question is whether the answers it takes away are wrong more often than answers
taken away at random: one-sided exact hypergeometric test over the model's answers. Run once. The
Holm correction over the three confirmation tests is applied when all three are done.
"""

import argparse
import json
from pathlib import Path

from scipy.stats import hypergeom

from ragscope.config import load_answer_eval_config
from ragscope.eval.answers import load_items
from ragscope.gate import run as gate_run
from ragscope.gate.evaluate import evaluate_gate
from ragscope.gate.gate import evidence_score, passes


def removal_test(error: list[bool], removed: list[bool]) -> dict:
    """`error` and `removed` over the questions the model answered."""
    n, wrong, taken = len(error), sum(error), sum(removed)
    caught = sum(e and r for e, r in zip(error, removed, strict=True))
    return {
        "answers": n,
        "wrong_answers": wrong,
        "removed": taken,
        "wrong_removed": caught,
        "expected_at_random": taken * wrong / n,
        "p_raw": float(hypergeom.sf(caught - 1, n, wrong, taken)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/arxiv/confirm_set.yaml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    arxiv = args.results_dir / "arxiv"
    cfg = load_answer_eval_config(args.config)

    def read(path: Path) -> dict:
        return json.loads(path.read_text(encoding="utf-8"))

    gate = gate_run.logistic_gate(read(arxiv / "gate" / "calibration.json"))
    threshold = read(arxiv / "gate" / "exploratory_reweight.json")["threshold"]
    gate = gate.model_copy(update={"threshold": threshold})

    pipeline, reranker, pipe_cfg = gate_run.build_parts(cfg)
    items = load_items(cfg, "confirm")[1]
    rows = gate_run.item_signals(pipeline, reranker, pipe_cfg, items, cfg.k_context)
    saved = read(arxiv / "answers" / "local__confirm.json")["per_question"]
    answers = {r["qid"]: r for r in saved}
    systems = evaluate_gate(rows, gate, answers)["systems"]
    answered = [r for r in rows if not r["flagged"] and not answers[r["qid"]]["abstained"]]
    test = removal_test(
        [r["error"] for r in answered],
        [not passes(evidence_score(r["signals"], gate), gate) for r in answered],
    )
    out = arxiv / "gate" / "confirm_reweight.json"
    result = {"threshold": threshold, "test": test, "systems": systems}
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(out, json.dumps(test, indent=1))
    for name in ("model_only", "gate_then_model"):
        m = systems[name]
        keys = ("coverage", "risk", "false_abstention_rate", "abstained_with_gold_rate")
        print(name, {k: round(m[k], 4) for k in keys}, m["correct_abstention_rate"])


if __name__ == "__main__":
    main()
