# Decisions

A short log of non-obvious choices and why. Newest last.

## M0 — Setup (2026-12-14)

- **uv for environment and locking.** One tool for the Python version, the venv and a
  cross-platform lock file (`uv.lock`), so pinned versions are reproducible on the laptop and in CI.
- **Python 3.11 only** (`>=3.11,<3.12`), as the brief requires. The laptop's default Python is 3.14;
  uv picks 3.11 from `.python-version`.
- **torch from different indexes per platform.** Windows gets the CUDA 13.4 build (`cu134`, the
  newest torch 2.15.0 build; the driver supports CUDA 13.5). Linux gets the CPU build so CI stays
  small and fast. Consequence: a Linux/WSL2 install of this package is CPU-only; vLLM in WSL2 runs in
  its own environment anyway.
- **Qdrant in Docker Compose, image pinned to `v1.20.3`** (latest tag on Docker Hub, matching
  qdrant-client 1.20.1). Storage is a named Docker volume, not a repo folder.
- **PyStemmer added** (not named in the brief, approved): bm25s's standard stemmer backend.
- **Configs inherit with `base:`** (path relative to the config file, deep merge, child wins) so
  each ablation file only states what it changes. Unknown keys are rejected so a typo can never
  silently fall back to a default.
- **CLI stubs exit with code 1** until their milestone, so no script can mistake a stub for a run.
- **Tuning only on dev/train splits.** Choosing the dense model for hybrid and the weighted-fusion
  weight on the test qrels would leak test information. SciFact has a train split, NFCorpus and
  FiQA have dev splits; those are used for tuning, test only for reporting. (Applies from M1.)
- **Tiny fixture written by hand** (30 docs, 10 queries, BEIR format) so tests and CI need no
  downloads.

## M1 — Retrieval core (2026-12-14)

- **MiniLM reranker name.** `cross-encoder/ms-marco-MiniLM-L-6-v2` now redirects to
  `cross-encoder/ms-marco-MiniLM-L6-v2` on Hugging Face; we use the new name.
- **Query/passage prefixes from the model cards.** BGE v1.5 queries get
  `"Represent this sentence for searching relevant passages: "`, passages nothing; E5 uses
  `"query: "` / `"passage: "`. Neither model ships prompts in its sentence-transformers config,
  so they are set explicitly in `retrieve/dense.py`.
- **fp16 on GPU** for encoders and rerankers (`model.half()`), embeddings L2-normalized, cosine
  distance in Qdrant.
- **Qdrant with default HNSW** (approximate search). That is what the product uses, so the
  numbers include any ANN loss. A collection is reused if its point count matches the corpus;
  BEIR corpora never change, so this is safe here but would not catch an edited corpus of equal size.
- **Corpus embeddings cached** as `.npy` per (dataset, model) under `cache/`, reused by dev and
  test (same corpus).
- **Per-query loop, not batched search,** so every stage gets an honest per-query latency
  (p50/p95). One warm-up query (CUDA init) is run first and not timed.
- **Candidates:** each retriever returns 100 docs; fusion and the final ranking keep 100, so
  Recall@100 is meaningful.
- **Reranking keeps the tail.** The cross-encoder reorders the top 50; docs 51–100 stay below them
  in their original order, so Recall@100 is not cut off by reranking.
- **BM25 drops zero-score docs** (no shared term), so a query with no matching term returns nothing
  rather than arbitrary documents.
- **Queries without judgments are not evaluated;** a judged query with no results scores 0
  (ir_measures would silently skip it and inflate the mean).
- **Tuning rule fixed before test runs** (`scripts/make_configs.py`): hybrid dense model = best dev
  nDCG@10; weighted-fusion dense weight = best of 0.3/0.5/0.7 on dev; RRF k=60 and rerank top 50
  untuned. SciFact's train split serves as its dev split.
- **Statistics:** primary metric nDCG@10. Comparisons = every config vs BM25, plus each reranker vs
  the hybrid RRF run it reranks. Paired bootstrap (10,000 resamples) for the 95% CI, paired
  sign-flip randomization test (10,000) for p, Holm across all comparisons within a dataset.
- **Reranker scores are raw logits** (`activation_fn=Identity`), not sigmoid probabilities. With
  sigmoid in fp16, 53 of 1,500 bge-reranker scores on 30 FiQA queries were tied and ties fell back to
  doc-id order. Re-running all six reranker configs with logits changed no metric (the ties were
  all low-scored tail docs), so the reranker results are not a scoring artifact.
- **Latency was re-measured on an idle GPU.** The first pass of the 18 non-reranker test configs
  overlapped with ad-hoc GPU checks; they were re-run with nothing else on the GPU. Metrics were
  identical; only latency changed.

## M2 — Demo corpus data (prepared 2026-12-14)

- **Source: Kaggle `Cornell-University/arxiv`, Version 316**, downloaded manually from the browser
  (no API token) on 2026-12-14. `archive.zip` is 1,832.8 MB, SHA-256
  `c601dfcb53835899959006fc7ccd783bac8a7102926e24388451ebef4a07985f`, and holds one file,
  `arxiv-metadata-oai-snapshot.json` (5,799,438,572 bytes). It is read straight from the zip, never
  extracted. Chosen over the Hugging Face mirror `librarian-bots/arxiv-metadata-snapshot` (not
  official, no provenance on its card, last updated 2026-10-27) and over OAI-PMH harvesting (official
  but slow under its rate limit).
