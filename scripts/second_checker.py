"""The claims Gemma judged, judged again by MiniCheck, which has nothing to do with Gemma.

    uv run python scripts/second_checker.py            # local GPU, no API
    uv run python scripts/second_checker.py --final    # the claims of the final prompt test
    uv run python scripts/second_checker.py --final --paid-sample   # 150 of them by a paid Gemini

Threshold from the claim checker exam. Faithfulness as before: the share of supported claims per
answer, a claim without a citation counts as unsupported. Shows whether the comparisons between
systems depend on the judge; it does not say which judge is right on a single claim.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from checker_exam import minicheck, read_docs

from ragscope.config import load_llm_config
from ragscope.eval.faithfulness import judge_claims
from ragscope.eval.stats import cohen_kappa, paired_bootstrap_ci

SAMPLE, SEED = 75, 42  # cited claims per prompt for the paid judge, fixed before the final test
PROMPTS = ("m3-v1", "cite-check")


def per_answer(claims: list[dict], key: str) -> dict[str, float]:
    by: dict[str, list[bool]] = {}
    for c in claims:
        if c[key] is not None:
            by.setdefault(c["qid"], []).append(bool(c[key]))
    return {q: sum(v) / len(v) for q, v in by.items()}


def compare(old: list[dict], new: list[dict], key: str) -> dict:
    """Mean per answer of both systems, and their difference on the questions both answered."""
    # A claim whose Gemma label could not be read counts for neither judge.
    old, new = ([c for c in g if c["supported"] is not None] for g in (old, new))
    a, b = per_answer(old, key), per_answer(new, key)
    shared = sorted(a.keys() & b.keys())
    mean, low, high = paired_bootstrap_ci([b[q] for q in shared], [a[q] for q in shared])
    return {
        "old": float(np.mean(list(a.values()))),
        "new": float(np.mean(list(b.values()))),
        "difference": {"mean": mean, "ci_low": low, "ci_high": high, "n": len(shared)},
    }


def agreement(claims: list[dict], other: str = "minicheck") -> dict:
    """Only claims with a citation: the others are unsupported for both without a look."""
    looked = [
        c
        for c in claims
        if c["cited_doc_ids"] and c["supported"] is not None and c[other] is not None
    ]
    gemma = [bool(c["supported"]) for c in looked]
    second = [bool(c[other]) for c in looked]
    return {
        "claims": len(looked),
        "gemma_accepts": sum(gemma) / len(looked),
        f"{other}_accepts": sum(second) / len(looked),
        "same_verdict": sum(a == b for a, b in zip(gemma, second, strict=True)) / len(looked),
        "kappa": cohen_kappa(gemma, second),
    }


def final_claims(rows: list[dict]) -> dict[str, list[dict]]:
    """Per prompt, the judged claims of the answers in prompt_final.json."""
    return {p: [{"qid": r["qid"]} | c for r in rows for c in r[p]["claims"]] for p in PROMPTS}


def sample(claims: list[dict]) -> list[dict]:
    """The same claims on every run: a seeded draw among those with a citation."""
    cited = [c for c in claims if c["cited_doc_ids"]]
    return random.Random(SEED).sample(cited, min(SAMPLE, len(cited)))


def paid_sample(systems: dict[str, list[dict]], llm, workers: int = 4) -> dict:
    chosen = {p: sample(claims) for p, claims in systems.items()}
    every = [c for claims in chosen.values() for c in claims]
    docs = read_docs({d for c in every for d in c["cited_doc_ids"]})
    items = [
        {"claim": c["text"], "source_text": "\n\n".join(docs[d] for d in c["cited_doc_ids"])}
        for c in every
    ]
    for c, label in zip(every, judge_claims(llm, items, SEED, workers), strict=True):
        c["paid"] = label
    return {"judge_model": llm.model} | {p: agreement(c, "paid") for p, c in chosen.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--final", action="store_true", help="the final prompt test")
    parser.add_argument("--paid-sample", action="store_true", help="paid API, with --final")
    parser.add_argument(
        "--paid-llm", type=Path, default=Path("configs/llm/gemini-cross-check.yaml")
    )
    args = parser.parse_args()
    if args.paid_sample and not args.final:
        parser.error("--paid-sample needs --final")
    arxiv = args.results_dir / "arxiv"

    def load(name: str) -> list[dict]:
        claims = json.loads((arxiv / name).read_text(encoding="utf-8"))["claims"]
        return [{"supported": c.get("judge")} | c for c in claims]  # the older files say `judge`

    if args.final:
        rows = json.loads((arxiv / "prompt_final.json").read_text(encoding="utf-8"))["rows"]
        systems = final_claims([r for r in rows if r["type"] == "answerable"])
        pairs = {"cite-check against m3-v1": PROMPTS}
    else:
        prompts = load("prompt_judge.json")
        systems = {
            "local, test": load("answers/local__test__faithfulness.json"),
            "gemini, test": load("answers/gemini__test__faithfulness.json"),
            "m3-v1, used": [c for c in prompts if c["prompt"] == "m3-v1"],
            "cite-check, used": [c for c in prompts if c["prompt"] == "cite-check"],
        }
        pairs = {
            "Gemini against the local model": ("local, test", "gemini, test"),
            "cite-check against m3-v1": ("m3-v1, used", "cite-check, used"),
        }
    if args.paid_sample:
        from ragscope.llm import make_client

        result = paid_sample(systems, make_client(load_llm_config(args.paid_llm), Path("cache")))
        print(json.dumps(result, indent=1))
        (arxiv / "second_checker_paid.json").write_text(json.dumps(result, indent=1), "utf-8")
        return
    cut = json.loads((arxiv / "checker_exam_second.json").read_text("utf-8"))["MiniCheck"][
        "threshold"
    ]
    claims = [c for group in systems.values() for c in group]
    docs = read_docs({d for c in claims for d in c["cited_doc_ids"]})
    owner = [n for n, c in enumerate(claims) for _ in c["cited_doc_ids"]]
    scores = minicheck([(docs[d], c["text"]) for c in claims for d in c["cited_doc_ids"]])
    best = [0.0] * len(claims)
    for n, score in zip(owner, scores, strict=True):
        best[n] = max(best[n], score)
    for c, score in zip(claims, best, strict=True):
        c["minicheck"] = score >= cut

    result = {
        "threshold": cut,
        "agreement": {name: agreement(group) for name, group in systems.items()},
        "faithfulness": {
            name: {
                "gemma": compare(systems[a], systems[b], "supported"),
                "minicheck": compare(systems[a], systems[b], "minicheck"),
            }
            for name, (a, b) in pairs.items()
        },
    }
    print(json.dumps(result, indent=1))
    out = arxiv / ("second_checker_final.json" if args.final else "second_checker.json")
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
