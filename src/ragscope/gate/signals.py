"""Evidence signals computed from one retrieval, used by the gate."""

from ragscope.pipeline import SearchResult

SIGNALS = ("rerank_top", "margin", "agreement")
K_AGREE = 10


def compute_signals(
    res: SearchResult, context_scores: list[float] | None = None
) -> dict[str, float]:
    """`res` must come from `Pipeline.run(..., trace_depth >= K_AGREE)`.

    rerank_top: best cross-encoder score among the context docs; left out when
      `context_scores` is None (a gate on margin or agreement needs no cross-encoder).
    margin: top1 - top2 of the final ranking (top1 alone if only one doc).
    agreement: |bm25 top-K ∩ dense top-K| / K; always divides by K, even if a stage returned fewer.
    """
    scores = list(res.ranking.values())
    margin = scores[0] - scores[1] if len(scores) > 1 else scores[0]
    bm25 = {d for d, _ in res.stages["bm25"][:K_AGREE]}
    dense = {d for d, _ in res.stages["dense"][:K_AGREE]}
    signals = {"margin": margin, "agreement": len(bm25 & dense) / K_AGREE}
    if context_scores is not None:
        signals = {"rerank_top": max(context_scores), **signals}
    return signals
