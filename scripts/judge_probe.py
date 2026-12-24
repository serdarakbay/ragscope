"""Does the claim judge notice claims that are wrong? Planted errors with a known answer.

Takes claims that both the judge and the NLI model accepted, and breaks each one in a known way:
  wrong_source   the claim stays, its source is swapped for one from another question
  altered_claim  the source stays, one number or one direction word in the claim is changed
Then the same judge and NLI model score them. "No" is the right verdict every time. Planted errors
are easier to see than real ones, so a high detection rate is necessary, not sufficient.
"""

import argparse
import json
import random
import re
from pathlib import Path

from scipy.stats import binomtest

from ragscope.config import load_answer_eval_config, load_config, load_llm_config
from ragscope.data.beir import dataset_name, load_dataset
from ragscope.eval.faithfulness import (
    cited_source_text,
    judge_claims,
    load_judged_claims,
    nli_entailment,
)
from ragscope.eval.sampling import NLI_THRESHOLD, is_hard
from ragscope.llm import make_client

N_PER_KIND = 50
SWAPS = {
    "increases": "decreases",
    "increase": "decrease",
    "improves": "worsens",
    "improve": "worsen",
    "improved": "worsened",
    "higher": "lower",
    "outperforms": "underperforms",
    "outperform": "underperform",
    "reduces": "increases",
    "reduce": "increase",
    "faster": "slower",
    "better": "worse",
    "more": "less",
    "without": "with",
}
SWAPS |= {v: k for k, v in SWAPS.items() if v not in SWAPS}
NUMBER = re.compile(r"(?<![\w.-])\d+(?:\.\d+)?(?![\w-])")
WORD = re.compile(r"\b(" + "|".join(SWAPS) + r")\b")


def alter(claim: str) -> str | None:
    """The claim with its first number tripled, else its first direction word reversed; None when
    it has neither."""
    if m := NUMBER.search(claim):
        value = float(m[0]) * 3 or 3.0
        text = f"{value:.{len(m[0].partition('.')[2])}f}"
        return claim[: m.start()] + text + claim[m.end() :]
    if m := WORD.search(claim):
        return claim[: m.start()] + SWAPS[m[0]] + claim[m.end() :]
    return None


def plant(claims: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Up to `n` probes of each kind: {kind, text, doc_ids} plus where the claim came from."""
    order = rng.sample(claims, len(claims))
    probes, used = [], set()
    for i, c in enumerate(order):
        if len(probes) == n:
            break
        if (text := alter(c["text"])) is not None:
            probes.append({"kind": "altered_claim", "text": text, "doc_ids": c["cited_doc_ids"]})
            used.add(i)
    rest = [c for i, c in enumerate(order) if i not in used]
    for c in rest[:n]:
        others = [
            o
            for o in claims
            if o["qid"] != c["qid"] and not set(o["cited_doc_ids"]) & set(c["cited_doc_ids"])
        ]
        if others:
            source = rng.choice(others)["cited_doc_ids"]
            probes.append({"kind": "wrong_source", "text": c["text"], "doc_ids": source})
    return probes


def detection(caught: list[bool]) -> dict:
    ci = binomtest(sum(caught), len(caught)).proportion_ci(0.95, "exact")
    return {
        "n": len(caught),
        "caught": sum(caught),
        "rate": sum(caught) / len(caught),
        "ci_low": float(ci[0]),
        "ci_high": float(ci[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/arxiv/answer_eval.yaml"))
    cfg = load_answer_eval_config(parser.parse_args().config)
    pipe_cfg = load_config(cfg.pipeline_config)
    dataset = load_dataset(pipe_cfg.dataset, pipe_cfg.split)
    accepted = [c for c in load_judged_claims(cfg) if c["cited_doc_ids"] and not is_hard(c)]
    probes = plant(accepted, N_PER_KIND, random.Random(cfg.seed))

    judge = make_client(load_llm_config(cfg.judge_llm), pipe_cfg.cache_dir)
    items = [
        {"claim": p["text"], "source_text": cited_source_text(dataset, p["doc_ids"])}
        for p in probes
    ]
    verdicts = judge_claims(judge, items, cfg.seed, workers=cfg.llm_workers)
    pairs = [
        (i, cited_source_text(dataset, [d]), p["text"])
        for i, p in enumerate(probes)
        for d in p["doc_ids"]
    ]
    best = [0.0] * len(probes)
    scores = nli_entailment(cfg.nli_model, [(source, text) for _, source, text in pairs])
    for (i, _, _), score in zip(pairs, scores, strict=True):
        best[i] = max(best[i], score)

    result = {"judge_model": judge.model, "nli_model": cfg.nli_model, "kinds": {}}
    for kind in ("wrong_source", "altered_claim"):
        idx = [i for i, p in enumerate(probes) if p["kind"] == kind]
        known = [i for i in idx if verdicts[i] is not None]
        result["kinds"][kind] = {
            "judge": detection([verdicts[i] is False for i in known]),
            "nli": detection([best[i] < NLI_THRESHOLD for i in idx]),
            "n_unparseable": len(idx) - len(known),
        }
    result["items"] = [
        p | {"judge": v, "nli": s} for p, v, s in zip(probes, verdicts, best, strict=True)
    ]
    out = pipe_cfg.results_dir / dataset_name(pipe_cfg.dataset) / "judge_probe.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(out, json.dumps(result["kinds"], indent=1))


if __name__ == "__main__":
    main()
