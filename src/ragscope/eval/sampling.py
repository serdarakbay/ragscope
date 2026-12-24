"""Two-stratum sampling of judged claims, and agreement estimates that undo the over-sampling.

Nearly every claim is judged "supported", so a plain random sample holds almost none of the cases
that show whether the judge is right. `hard` claims (the judge said no, or another check disagrees
with it) are sampled first; `easy` claims fill the rest at random. Estimates weight each claim by
(claims in its stratum) / (sampled claims in its stratum).
"""

import random

from scipy.stats import binomtest

STRATA = ("hard", "easy")
NLI_THRESHOLD = 0.5  # entailment probability that counts as "entailed"


def is_hard(claim: dict, other_verdict: bool | None = None) -> bool:
    """`other_verdict` is a second judge's label for the claim, when there is one."""
    nli_no = claim["nli"] is not None and claim["nli"] < NLI_THRESHOLD
    differs = other_verdict is not None and other_verdict != claim["judge"]
    return claim["judge"] is False or nli_no or differs


def draw(
    claims: list[dict], hard: list[bool], n: int, max_hard: int, rng: random.Random
) -> tuple[list[tuple[str, dict]], dict[str, int]]:
    """Up to `max_hard` hard claims, then easy ones up to `n`, as (stratum, claim) pairs, and the
    size of each stratum in `claims`."""
    pools = {
        "hard": [c for c, h in zip(claims, hard, strict=True) if h],
        "easy": [c for c, h in zip(claims, hard, strict=True) if not h],
    }
    n_hard = min(max_hard, n, len(pools["hard"]))
    n_easy = min(n - n_hard, len(pools["easy"]))
    sample = [("hard", c) for c in rng.sample(pools["hard"], n_hard)]
    sample += [("easy", c) for c in rng.sample(pools["easy"], n_easy)]
    return sample, {s: len(pools[s]) for s in STRATA}


def weighted_agreement(rows: list[tuple[str, bool, bool]], population: dict[str, int]) -> dict:
    """Agreement of rater a with rater b from (stratum, a, b) rows.

    Per stratum: the raw disagreement count with an exact 95% CI. Weighted over the strata:
    agreement, Cohen's kappa, and how often b says no when a says yes (and the reverse). The
    weighted numbers are None when a stratum that has claims was not sampled at all.
    """
    strata = {}
    for s in STRATA:
        pairs = [(a, b) for stratum, a, b in rows if stratum == s]
        d = sum(a != b for a, b in pairs)
        ci = binomtest(d, len(pairs)).proportion_ci(0.95, "exact") if pairs else (None, None)
        strata[s] = {
            "population": population[s],
            "n": len(pairs),
            "disagree": d,
            "ci_low": None if ci[0] is None else float(ci[0]),
            "ci_high": None if ci[1] is None else float(ci[1]),
        }
    out = {"n": len(rows), "strata": strata}
    names = ("agreement", "kappa", "b_no_when_a_yes", "b_yes_when_a_no")
    if not rows or any(v["population"] and not v["n"] for v in strata.values()):
        return out | dict.fromkeys(names)

    share = {(a, b): 0.0 for a in (True, False) for b in (True, False)}
    total = sum(population.values())
    for s, a, b in rows:
        share[a, b] += population[s] / strata[s]["n"] / total
    a_yes = share[True, True] + share[True, False]
    b_yes = share[True, True] + share[False, True]
    agreement = share[True, True] + share[False, False]
    chance = a_yes * b_yes + (1 - a_yes) * (1 - b_yes)
    return out | {
        "agreement": agreement,
        "kappa": (agreement - chance) / (1 - chance) if chance < 1 - 1e-12 else None,
        "b_no_when_a_yes": share[True, False] / a_yes if a_yes > 0 else None,
        "b_yes_when_a_no": share[False, True] / (1 - a_yes) if a_yes < 1 - 1e-12 else None,
    }
