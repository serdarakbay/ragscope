"""The claims Gemma judged, judged again by MiniCheck, which has nothing to do with Gemma.

    uv run python scripts/second_checker.py    # local GPU, no API

Threshold from the claim checker exam. Faithfulness as before: the share of supported claims per
answer, a claim without a citation counts as unsupported. Shows whether the comparisons between
systems depend on the judge; it does not say which judge is right on a single claim.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from checker_exam import minicheck, read_docs

from ragscope.eval.stats import cohen_kappa, paired_bootstrap_ci


def per_answer(claims: list[dict], key: str) -> dict[str, float]:
    by: dict[str, list[bool]] = {}
    for c in claims:
        if c[key] is not None:
            by.setdefault(c["qid"], []).append(bool(c[key]))
    return {q: sum(v) / len(v) for q, v in by.items()}


def compare(old: list[dict], new: list[dict], key: str) -> dict:
    """Mean per answer of both systems, and their difference on the questions both answered."""
    a, b = per_answer(old, key), per_answer(new, key)
    shared = sorted(a.keys() & b.keys())
    mean, low, high = paired_bootstrap_ci([b[q] for q in shared], [a[q] for q in shared])
    return {
        "old": float(np.mean(list(a.values()))),
        "new": float(np.mean(list(b.values()))),
        "difference": {"mean": mean, "ci_low": low, "ci_high": high, "n": len(shared)},
    }


def agreement(claims: list[dict]) -> dict:
    """Only claims with a citation: the others are unsupported for both without a look."""
    looked = [c for c in claims if c["cited_doc_ids"] and c["supported"] is not None]
    gemma = [bool(c["supported"]) for c in looked]
    mini = [bool(c["minicheck"]) for c in looked]
    return {
        "claims": len(looked),
        "gemma_accepts": sum(gemma) / len(looked),
        "minicheck_accepts": sum(mini) / len(looked),
        "same_verdict": sum(a == b for a, b in zip(gemma, mini, strict=True)) / len(looked),
        "kappa": cohen_kappa(gemma, mini),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    arxiv = args.results_dir / "arxiv"

    def load(name: str) -> list[dict]:
        claims = json.loads((arxiv / name).read_text(encoding="utf-8"))["claims"]
        return [{"supported": c.get("judge")} | c for c in claims]  # the older files say `judge`

    prompts = load("prompt_judge.json")
    systems = {
        "local, test": load("answers/local__test__faithfulness.json"),
        "gemini, test": load("answers/gemini__test__faithfulness.json"),
        "m3-v1, used": [c for c in prompts if c["prompt"] == "m3-v1"],
        "cite-check, used": [c for c in prompts if c["prompt"] == "cite-check"],
    }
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

    pairs = {
        "Gemini against the local model": ("local, test", "gemini, test"),
        "cite-check against m3-v1": ("m3-v1, used", "cite-check, used"),
    }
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
    (arxiv / "second_checker.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
