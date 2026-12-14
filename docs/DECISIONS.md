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
