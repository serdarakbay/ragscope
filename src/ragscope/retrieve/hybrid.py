"""Fusion of several rankings for one query. A ranking is {doc_id: score}, any order.

Both functions return a dict sorted best first; ties are broken by doc id so runs are deterministic.
"""


def _sorted(scores: dict[str, float]) -> dict[str, float]:
    return dict(sorted(scores.items(), key=lambda item: (-item[1], item[0])))


def _ranked_ids(ranking: dict[str, float]) -> list[str]:
    return list(_sorted(ranking))


def rrf(rankings: list[dict[str, float]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank), rank starting at 1."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(_ranked_ids(ranking), start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return _sorted(fused)


def _min_max(ranking: dict[str, float]) -> dict[str, float]:
    lo, hi = min(ranking.values()), max(ranking.values())
    if hi == lo:  # one doc, or all equal: every retrieved doc counts as fully matched
        return dict.fromkeys(ranking, 1.0)
    return {doc_id: (s - lo) / (hi - lo) for doc_id, s in ranking.items()}


def weighted(rankings: list[dict[str, float]], weights: list[float]) -> dict[str, float]:
    """Weighted sum of min-max normalized scores. A doc missing from a list gets 0 there."""
    if len(rankings) != len(weights):
        raise ValueError(f"{len(rankings)} rankings but {len(weights)} weights")
    fused: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        if not ranking or weight == 0:
            continue
        for doc_id, s in _min_max(ranking).items():
            fused[doc_id] = fused.get(doc_id, 0.0) + weight * s
    return _sorted(fused)
