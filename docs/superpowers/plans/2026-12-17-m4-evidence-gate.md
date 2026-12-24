# M4 Evidence Gate and Run-to-Run Variance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A calibrated evidence gate that abstains before generation when retrieval evidence is weak, measured against the model's own abstention, plus run-to-run variance of the local and Gemini generators.

**Architecture:** A new `src/ragscope/gate/` package computes three signals from one retrieval (`SearchResult` + cross-encoder scores of the 5 context docs), fits/chooses a gate on a separate calibration set, and writes a gate config that both `/ask` and the eval read. Variance reuses the M3 answer runner with a repeat number salted into the LLM cache key.

**Tech Stack:** Python 3.11, numpy, scipy (`scipy.optimize` for the logistic fit), sentence-transformers CrossEncoder, FastAPI, typer, pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-17-m4-evidence-gate-design.md`

## Global Constraints

- No new dependencies (logistic regression via `scipy.optimize`, L2).
- Target risk 0.10: threshold = widest coverage with calibration risk <= 0.10.
- Risk is retrieval-level: answerable is an error if gold not in the top `k_context` = 5 sources; unindexed (not flagged) and trap are errors if answered.
- Flagged unindexed items are left out of fitting and reported apart.
- Calibration and gate eval use rewrite `none` and the serve retrieval (`configs/arxiv/serve.yaml`: hybrid weighted, bge-base, w 0.7, no reranker).
- The reranker only scores the 5 context docs (author's call, see Task 2); it never reorders the context, so M3 answers stay valid for the "gate then model" system.
- Nothing about the threshold or signal choice reads the test split.
- Tests never skip; LLM calls in tests use `FakeLLM`.
- Every number in docs comes from a file in `results/`.
- Paid Gemini runs only after the owner sees the cost and sets a cap.

## Review Focus

- A query where BM25 or dense returns fewer than 10 docs: agreement still divides by k = 10, no crash (Task 2).
- A ranking with one doc: margin = top1 score (no top2), no crash (Task 2).
- A calibration set where no threshold reaches risk 0.10: gate takes the lowest-risk threshold and records `target_met: false` (Task 3).
- Equal confidences: risk–coverage order is stable (confidence desc, then qid) so AURC is reproducible (Task 3).
- A signal with zero variance on the calibration set: standardisation uses std 1.0, no division by zero (Task 3).

---

### Task 1: Calibration set

**Files:**
- Modify: `src/ragscope/config.py` (AnswerEvalConfig), `src/ragscope/eval/answer_set.py`, `src/ragscope/cli.py` (`build-answer-set`)
- Create: `configs/arxiv/calib_set.yaml`
- Test: `tests/test_answer_set.py`

**Interfaces:**
- Produces: `AnswerEvalConfig.calib: bool = False`; `build_answer_set(cfg, dataset, unindexed, question_llm, screen, exclude_ids: frozenset[str] = frozenset()) -> list[dict]`; with `cfg.calib` every item has `split == "calib"` and the CLI writes `data/processed/arxiv/calib_set.jsonl` and `results/arxiv/calib_set_stats.json`; `load_calib_items(cfg) -> list[dict]` in `answers.py` (parsed, `jaccard <= max_jaccard`).

- [ ] **Step 1: Write failing tests**
  - `test_calib_set_excludes_answer_set_papers`: build with `exclude_ids={first 4 doc ids}`; assert no item's `source_id` is in them.
  - `test_calib_items_all_calib_split`: `cfg.calib=True`, `n_dev=0`; assert `{i["split"] for i in items} == {"calib"}`.
- [ ] **Step 2:** `uv run pytest tests/test_answer_set.py -q` — the two new tests fail.
- [ ] **Step 3: Implement.** `exclude_ids` removed from the sorted doc ids before `rng.sample`. CLI: when `cfg.calib`, read `answer_set.jsonl`, pass its `source_id`s as `exclude_ids`, pass its unindexed ids added to `indexed_ids` for `sample_unindexed` (so the unindexed draw is disjoint), and use the calib file names. `configs/arxiv/calib_set.yaml`: same LLM configs as `answer_eval.yaml`, `calib: true`, `n_answerable: 100`, `n_unindexed: 60`, `n_traps: 40`, `n_dev: 0`, `seed: 4242`, `llm_workers: 12`, `max_jaccard` copied from `answer_eval.yaml` once M3 sets it.
- [ ] **Step 4:** Tests pass; full suite 0 skipped; ruff.
- [ ] **Step 5: Commit** `feat: calibration answer set (disjoint from the M3 set)`.

### Task 2: Signals

**Files:**
- Create: `src/ragscope/gate/__init__.py`, `src/ragscope/gate/signals.py`
- Modify: `src/ragscope/rerank/cross_encoder.py`
- Test: `tests/test_gate_signals.py`

**Interfaces:**
- Produces: `CrossEncoderReranker.score(query: str, doc_ids: list[str], docs: dict[str, Doc]) -> list[float]` (raw scores, input order); `SIGNALS = ("rerank_top", "margin", "agreement")`; `K_AGREE = 10`; `compute_signals(res: SearchResult, context_scores: list[float]) -> dict[str, float]`. `res` must come from `Pipeline.run(..., trace_depth >= K_AGREE)`.

- [ ] **Step 1: Write failing tests**
  - `test_agreement_is_overlap_over_k`: stages bm25 top10 and dense top10 sharing 4 ids → `agreement == 0.4`; with 3 bm25 docs only, sharing 2 → `0.2`.
  - `test_margin_top1_minus_top2`: ranking `{a: 0.9, b: 0.6}` → `0.3`; single doc `{a: 0.7}` → `0.7`.
  - `test_rerank_top_is_max_context_score`: `[0.1, 2.3, -1.0]` → `2.3`.
- [ ] **Step 2:** Run — fail.
- [ ] **Step 3: Implement** `score` (CrossEncoder `predict` on the given docs' `full_text`, no merge) and `compute_signals` (`margin` from `res.ranking` values; `agreement` from `res.stages["bm25"]`/`["dense"]` top `K_AGREE`; `rerank_top = max(context_scores)`).
- [ ] **Step 4:** Pass; ruff.
- [ ] **Step 5: Commit** `feat: gate signals (rerank top, margin, dense/BM25 agreement)`.

### Task 3: Calibration math

**Files:**
- Create: `src/ragscope/gate/calibrate.py`
- Test: `tests/test_gate_calibrate.py`

**Interfaces:**
- Produces: `risk_coverage(conf: Sequence[float], error: Sequence[bool], ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray]` (coverage, risk; order by conf desc then id asc); `aurc(conf, error, ids) -> float` (mean risk over the n prefix points); `threshold_for_risk(conf, error, ids, target: float = 0.10) -> tuple[float, bool]` (threshold = conf of the last item of the widest prefix with risk <= target; `(threshold, target_met)`; if none, the lowest-risk prefix and `False`); `Standardizer` (`mean`, `std`, std 0 → 1.0); `fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> tuple[np.ndarray, float]` (y = 1 for "should answer"); `cv_aurc_logistic(X, error, ids, folds: int = 5, seed: int = 42) -> float` (out-of-fold probabilities, then `aurc`).

- [ ] **Step 1: Write failing tests**
  - `test_risk_coverage_hand_example`: conf `[0.9, 0.8, 0.7, 0.6]`, error `[F, T, F, T]` → coverage `[.25,.5,.75,1]`, risk `[0, .5, 1/3, .5]`; `aurc == mean(risk)`.
  - `test_ties_break_by_id`: two items with equal conf give the same AURC whatever the input order.
  - `test_threshold_widest_prefix_under_target`: 10 items, risk <= 0.10 up to item 7 → threshold = conf of item 7, `target_met is True`; all-error input → `target_met is False`.
  - `test_logistic_separates`: separable 1-D data → predicted order matches labels; `fit_logistic` on a constant column does not raise.
  - `test_cv_aurc_deterministic`: same seed → same value.
- [ ] **Step 2:** Run — fail.
- [ ] **Step 3: Implement** with numpy; `fit_logistic` minimises mean log-loss + `l2 * ||w||²/2` with `scipy.optimize.minimize(method="L-BFGS-B")` on standardised X; folds stratified by error, seeded.
- [ ] **Step 4:** Pass; ruff.
- [ ] **Step 5: Commit** `feat: risk-coverage, AURC, risk-target threshold, logistic fit`.

### Task 4: Gate config and `calibrate-gate`

**Files:**
- Create: `src/ragscope/gate/gate.py`, `src/ragscope/gate/run.py`
- Modify: `src/ragscope/cli.py`
- Test: `tests/test_gate.py`

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces: `GateConfig` (pydantic, `extra="forbid"`): `signal: Literal["rerank_top", "margin", "agreement", "logistic"]`, `threshold: float`, `weights: list[float] | None`, `bias: float | None`, `mean: list[float] | None`, `std: list[float] | None`, `rerank_model: str = "BAAI/bge-reranker-base"`, `target_risk: float = 0.10`, `target_met: bool`, `calib_sha256: str`; `load_gate_config(path) -> GateConfig`; `evidence_score(signals: dict[str, float], g: GateConfig) -> float`; `passes(score: float, g: GateConfig) -> bool` (`score >= threshold`); `item_signals(pipeline, reranker, cfg: PipelineConfig, items: list[dict]) -> list[dict]` in `run.py` (per item: `qid`, `type`, `flagged`, signals, `error` per the Global Constraints rule assuming the system answers); CLI `ragscope calibrate-gate -c configs/arxiv/answer_eval.yaml` → `configs/arxiv/gate.yaml` and `results/arxiv/gate/calibration.json` (per-signal AURC, CV AURC for logistic, chosen signal, threshold, coverage and risk at it, n by type).

- [ ] **Step 1: Write failing tests**
  - `test_evidence_score_single_signal` and `test_evidence_score_logistic` (hand weights → expected sigmoid value).
  - `test_calibrate_gate_on_fixture`: tiny fixture + FakeLLM-free calib file of 6 items → writes `gate.yaml` that loads, `results/.../calibration.json` has all four candidates and the chosen one has the lowest AURC.
  - `test_flagged_left_out_of_fit`: a flagged item does not change the chosen threshold.
- [ ] **Step 2:** Run — fail.
- [ ] **Step 3: Implement.** Selection: lowest AURC; logistic judged by its CV AURC, then refit on all items. Single signals: confidence = raw value. `calib_sha256` = sha256 of `calib_set.jsonl`.
- [ ] **Step 4:** Pass; full suite; ruff.
- [ ] **Step 5: Commit** `feat: gate config and calibrate-gate command`.

### Task 5: Gate in `/ask`

**Files:**
- Modify: `src/ragscope/api/app.py`, `src/ragscope/cli.py` (`serve --gate-config`, default `configs/arxiv/gate.yaml` if present)
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `GateConfig`, `compute_signals`, `evidence_score`, `passes`, `CrossEncoderReranker.score`.
- Produces: `AskRequest.gate: bool | None = None` (None → on if a gate config is loaded); response adds `evidence_score: float | None`, `gate: {"signal", "threshold", "passed", "calibrated"} | None`, `abstain_reason: "gate" | "model" | None`; timings get a `gate` key. `calibrated` is false when `rewrite != "none"`. A gate abstention returns the M3 abstain phrase, `abstained: true`, no LLM call, no `generator` check failure.

- [ ] **Step 1: Write failing tests**
  - `test_ask_gate_abstains_without_llm`: gate threshold above any score → `abstained`, `abstain_reason == "gate"`, the FakeLLM call count stays 0.
  - `test_ask_gate_passes_calls_llm`: threshold below → answer from FakeLLM, `gate.passed is True`.
  - `test_ask_gate_off_has_no_score`: `gate: false` → `evidence_score is None`.
  - `test_ask_gate_with_rewrite_not_calibrated`.
- [ ] **Step 2:** Run — fail.
- [ ] **Step 3: Implement** inside the existing `_RUN_LOCK`; run the pipeline with `trace_depth >= K_AGREE` internally and keep the response trace at the requested depth.
- [ ] **Step 4:** Pass; full suite; ruff.
- [ ] **Step 5: Commit** `feat: evidence gate in /ask`.

### Task 6: `eval-gate` on test

**Files:**
- Create: `src/ragscope/gate/evaluate.py`
- Modify: `src/ragscope/cli.py`
- Test: `tests/test_gate_eval.py`

**Interfaces:**
- Consumes: `item_signals`, `risk_coverage`, `aurc`, `GateConfig`, M3 files `results/arxiv/answers/<generator>__test.json` and `..._faithfulness.json`, `paired_bootstrap_ci` / `bootstrap_ci` from `eval/stats.py`.
- Produces: `ragscope eval-gate -c configs/arxiv/answer_eval.yaml --generator local` → `results/arxiv/gate/test__<generator>.json` with: per-signal `curve` (coverage, risk) and `aurc`; for systems `model_only`, `gate_only`, `gate_then_model`: coverage, risk, correct-abstention rate by type (`unindexed`, `trap`, `unindexed_flagged`), false-abstention rate, and answer-level faithfulness / citation precision over answered answerable items; paired bootstrap CIs (10,000 resamples, seed 42) of each system minus `model_only` on per-question error.

- [ ] **Step 1: Write failing tests**
  - `test_three_systems_on_hand_example`: 4 questions with given gate pass/fail and model abstain flags → expected coverage/risk per system.
  - `test_eval_gate_never_reads_calib`: calib file absent → still runs on test.
- [ ] **Step 2:** Run — fail.
- [ ] **Step 3: Implement.** `gate_then_model` answers only if the gate passes and the model did not abstain; error rule as in Global Constraints.
- [ ] **Step 4:** Pass; ruff.
- [ ] **Step 5: Commit** `feat: eval-gate on the test split`.

### Task 7: Repeats for variance

**Files:**
- Modify: `src/ragscope/llm/cache.py`, `src/ragscope/llm/__init__.py`, `src/ragscope/eval/answers.py`, `src/ragscope/cli.py` (`eval-answers --repeat N --workers W`)
- Create: `configs/llm/gemini-flash-lite-paid.yaml` (`api_key_env: GEMINI_PAID_API_KEY`, `budget_tokens` left `null` until the owner sets a cap)
- Test: `tests/test_llm.py`, `tests/test_answers_eval.py`

**Interfaces:**
- Produces: `CachedClient(inner, cache_dir, repeat: int | None = None)` — `repeat` joins the key only when not None (old keys unchanged); `make_client(cfg, cache_dir, repeat=None)`; Gemini budget file `budget/<model>.json` for `GEMINI_API_KEY`, `budget/<model>__<api_key_env>.json` otherwise; `run_answers(cfg, generator, split="test", repeat: int | None = None, workers: int = 1) -> Path` writing `<generator>__<split>__r<repeat>__c<workers>.json` when `repeat` is set (generation in a thread pool of `workers`; retrieval stays sequential).

- [ ] **Step 1: Write failing tests**
  - `test_repeat_changes_key_none_keeps_old`: same prompt, repeat 1 vs 2 → two cache files; repeat None → the pre-M4 key.
  - `test_paid_key_has_own_budget_file`.
  - `test_run_answers_repeat_file_name_and_parallel_same_rows`: workers 1 vs 4 give the same rows with FakeLLM.
- [ ] **Step 2:** Run — fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Pass; full suite; ruff.
- [ ] **Step 5: Commit** `feat: repeat-salted LLM cache and parallel answer runs for variance`.

### Task 8: Variance summary

**Files:**
- Create: `src/ragscope/eval/variance.py`
- Modify: `src/ragscope/cli.py`
- Test: `tests/test_variance.py`

**Interfaces:**
- Consumes: repeat files from Task 7.
- Produces: `variance_summary(runs: list[list[dict]]) -> dict` with `text_changed`, `abstain_flipped`, `citations_changed` (share of questions where any run differs from the others) and the same per pair; CLI `ragscope variance -c configs/arxiv/answer_eval.yaml --generator local --workers 1` → `results/arxiv/variance/<generator>__c<workers>.json`.

- [ ] **Step 1: Write failing tests** — `test_variance_identical_runs_zero`, `test_variance_one_flip`: 3 runs, one question's abstain differs in run 2 → `abstain_flipped == 1/n`.
- [ ] **Step 2:** Run — fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Pass; ruff.
- [ ] **Step 5: Commit** `feat: run-to-run variance summary`.

### Task 9: Report section

**Files:**
- Modify: `scripts/make_report.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: `results/arxiv/gate/calibration.json`, `results/arxiv/gate/test__*.json`, `results/arxiv/variance/*.json`.
- Produces: `gate_section(root) -> list[str]` (calibration table with provenance line: calib set size by type, `calib_sha256`, chosen signal, threshold, `target_met`; test table of the three systems with CIs; abstention by type; variance table) and `docs/figures/risk_coverage.png` (one line per signal on test; the operating point marked). Section absent when files are absent; M1–M3 sections unchanged.

- [ ] **Step 1: Write failing tests** — `test_gate_section_absent_without_files`, `test_gate_section_tables` (fake tree), `test_gate_section_says_target_not_met`.
- [ ] **Step 2:** Run — fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Pass; `make_report.py` leaves README/RESULTS byte-identical without M4 files; ruff.
- [ ] **Step 5: Commit** `feat: M4 report section and risk-coverage figure`.

### Task 10: Real runs (controller, owner's gates)

- [ ] **Step 1:** After M3 sets `max_jaccard`: copy it into `calib_set.yaml`; `uv run ragscope build-answer-set -c configs/arxiv/calib_set.yaml` in a retry loop (free tier, ~1.5–2 h).
- [ ] **Step 2:** `uv run ragscope calibrate-gate -c configs/arxiv/answer_eval.yaml`; commit `configs/arxiv/gate.yaml` before any test-side run.
- [ ] **Step 3:** `eval-gate` for `local` and `gemini` (needs M3 answers and judge results).
- [ ] **Step 4:** Local variance on vLLM: `eval-answers --generator local --repeat {1,2,3} --workers 1`, then `--workers 8` (the worker count is part of a repeat's cache key, so the c=1 and c=8 repeats are distinct cache entries, not cache hits of each other); `ragscope variance` for both (`--workers 1`, `--workers 8`), then `ragscope variance -c configs/arxiv/answer_eval.yaml --generator local --workers 1 --against 8` for c=1 vs c=8 (`results/arxiv/variance/local__c1_vs_c8.json`).
- [ ] **Step 5:** Gemini variance: look up the current `gemini-3.5-flash-lite` price, show the owner tokens × price, set `budget_tokens` from the owner's cap, then 3 repeats with the paid config; `ragscope variance`.
- [ ] **Step 6:** Commit `results/` `M4: gate calibration, abstention eval, run-to-run variance`.

### Task 11: Docs

- [ ] **Step 1:** DECISIONS M4 (calibration set, risk definition, signal choice and why, threshold rule and value, reranker scores context only, logistic via scipy, variance setup and paid cost).
- [ ] **Step 2:** EVAL_PROTOCOL: calibration set and gate eval sections. README: status, `/ask` gate example, limitations (traps, rewrite not calibrated). OGRENME_NOTLARI (Turkish): selective prediction, risk–coverage and AURC, calibration vs test, logistic gate, nondeterminism at temperature 0; 3 interview Q&A each; numbers from `results/`.
- [ ] **Step 3:** `uv run python scripts/make_report.py`; full suite 0 skipped; ruff; commit `docs: M4 report, decisions, README, learning notes`; push; CI green.
- [ ] **Step 4:** Turkish milestone summary to Serdar.
