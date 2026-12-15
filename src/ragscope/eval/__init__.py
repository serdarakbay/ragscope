"""Evaluation: metrics, statistics and the config runner."""

# The measured configurations, in the order reports list them (BEIR test splits and arXiv).
CONFIG_ORDER = [
    "bm25",
    "dense_bge-small",
    "dense_e5-base",
    "dense_bge-base",
    "hybrid_rrf",
    "hybrid_weighted",
    "hybrid_rrf_rerank_minilm-l6",
    "hybrid_rrf_rerank_bge-reranker-base",
]
