# M3 — Generation and query rewriting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an LLM layer (Ollama / vLLM / Gemini), query rewriting measured on BEIR with a
pre-registered analysis, a cited-answer `/ask` endpoint, and an answer-level eval on the arXiv
corpus with a blind, human-checked judge.

**Architecture:** `ragscope.llm` gives one `LLMClient.generate()` over three HTTP backends with a
disk cache. `ragscope.rewrite` turns a query into one or more query texts; `Pipeline.run` retrieves
for each and fuses them. `ragscope.generate` builds the numbered-source prompt and parses
citations. `ragscope.eval` gains the answer-set builder, the answer runner and the faithfulness
judge. Real runs (bake-off, ablation, answer eval, labelling) are a controller task with user gates.

**Tech Stack:** Python 3.11, existing deps only (HTTP via stdlib `urllib.request`; NLI via
`sentence-transformers` `CrossEncoder`), FastAPI, pydantic, pytest.

**Spec:** `docs/superpowers/specs/2026-12-15-m3-generation-rewriting-design.md` (approved
2026-12-15). Brief: `RAGSCOPE_PROMPT.md` (local, gitignored).

## Global Constraints

- No new dependencies. HTTP calls use `urllib.request` through one helper (`ragscope.llm.http.post_json`) that tests monkeypatch.
- Ask Serdar before: any download > 2 GB (models, vLLM), any GPU job > ~20 min (give an estimate first), any new dependency.
- Tests never skip (a skip fails, `tests/conftest.py`). Unit tests use `FakeLLM`; nothing in the test suite calls a real LLM. CI: `pytest -m "not gpu and not models"` with a Qdrant service.
- `rewrite = none` keeps M1/M2 behaviour, timing keys, result-file shape and numbers unchanged.
- Every LLM call goes through `CachedClient` (except the serving benchmark). Measured runs: `temperature 0.0`, `seed 42`.
- Gemini model ids (verified 2026-12-15): `gemma-4-31b-it` (questions, claim splitting, judge), `gemini-3.5-flash-lite` (Gemini generator arm), `gemini-3.8-flash` (paid judge cross-check). Free-tier limits: gemma-4-31b-it 30 RPM / 16,000 TPM; gemini-3.5-flash-lite 15 RPM / 250,000 TPM; gemini-3.8-flash 5 RPM / 250,000 TPM. Free key: `GEMINI_API_KEY`; paid key (cross-check only): `GEMINI_PAID_API_KEY`, both in `.env`.
- Gemma models on the Gemini API: the system text is prepended to the prompt (no `systemInstruction`).
- Abstention phrase, exact: `Not enough evidence in the corpus.`
- Pre-registered primary rewrite analysis: configs `bm25`, `dense_bge-base`, `hybrid_weighted` × modes `rewrite`, `multi_query`, `hyde`; nDCG@10; Holm over these 9 per dataset. Exploratory: the other 5 configs, Holm over all 24 per dataset. Multi-query: 3 variants + original, RRF k = 60.
- Reranker always scores against the original query. HyDE text feeds both legs (dense encoded with the passage prefix).
- Prompts are tuned only on dev splits (SciFact dev = train split) and the arXiv dev slice; each prompt module has `PROMPT_VERSION` recorded in results.
- Never invent numbers; docs numbers come from `results/`. Docs English, except `docs/OGRENME_NOTLARI.md` (Turkish). No AI attribution in commits. Code plain enough for the owner to explain in an interview.

## Review Focus

1. LLM output that does not parse (no numbered variants, empty HyDE text, JSON claims list broken) → fall back (original query / sentence split), record `fallback = true`, never crash. Tests in Tasks 3 and 11.
2. Backend down or timeout mid-run → clear error naming the backend URL; rerun continues from cache without repeating finished calls. Tests in Tasks 1 and 5.
3. Gemini 429: per-minute → wait and retry; daily quota → stop with `QuotaExhausted` naming the model. Test in Task 2.
4. Answer citing `[7]` with 5 sources, `[1, 3]`, or no citation → invalid numbers recorded, `uncited` set, no crash. Test in Task 7.
5. `/ask` with a generator that is not available (no key, Ollama down) or a rewrite mode with no LLM → 422 listing options, never 500. Test in Task 8.

---

### Task 1: LLM client core and cache

**Files:** Create `src/ragscope/llm/base.py`, `src/ragscope/llm/http.py`, `src/ragscope/llm/openai_compat.py`, `src/ragscope/llm/cache.py`, `src/ragscope/llm/fake.py`; modify `src/ragscope/llm/__init__.py`, `src/ragscope/config.py`; create `configs/llm/ollama.yaml`, `configs/llm/vllm.yaml`; test `tests/test_llm.py`.

**Interfaces — Produces:**
- `LLMResult` (frozen dataclass): `text: str, input_tokens: int, output_tokens: int, seconds: float, backend: str, model: str, cached: bool = False`.
- `LLMClient` (Protocol): attributes `backend: str`, `model: str`; `generate(prompt: str, *, system: str | None = None) -> LLMResult`.
- `LLMConfig` in `config.py`: `backend: Literal["ollama", "vllm", "gemini"]`, `model: str`, `base_url: str | None = None` (defaults: ollama `http://localhost:11434/v1`, vllm `http://localhost:8000/v1`), `temperature: float = 0.0`, `max_tokens: int = 512`, `seed: int = 42`, `timeout: float = 120.0`, `api_key_env: str = "GEMINI_API_KEY"`, `budget_tokens: int | None = None`; `extra="forbid"`. `load_llm_config(path) -> LLMConfig`.
- `post_json(url: str, payload: dict, headers: dict, timeout: float) -> dict` (raises `LLMHTTPError(status, body, url)`; connection errors → `LLMUnavailable(url)`).
- `OpenAICompatClient(cfg: LLMConfig)`: POST `{base_url}/chat/completions` with `model, messages, temperature, max_tokens, seed`; text = `choices[0].message.content`; tokens from `usage.prompt_tokens / completion_tokens`. Serves both `ollama` and `vllm`.
- `CachedClient(inner: LLMClient, cache_dir: Path)`: key = sha256 of `json.dumps({backend, model, prompt, system, temperature, max_tokens, seed}, sort_keys=True)`; file `cache_dir/llm/<key[:2]>/<key>.json`; a hit returns the stored result with `cached=True` and its original `seconds`.
- `FakeLLM(reply: Callable[[str, str | None], str] | dict[str, str], model: str = "fake")`: `backend = "fake"`, counts calls in `.calls`.
- `make_client(cfg: LLMConfig, cache_dir: Path | None) -> LLMClient` (Gemini branch added in Task 2).

- [ ] **Step 1: Failing tests** in `tests/test_llm.py`:
  - `test_openai_compat_request_and_parse` (monkeypatch `post_json`; assert URL ends `/chat/completions`, payload has `temperature == 0.0`, `seed == 42`, messages `[system, user]`; result text/tokens parsed).
  - `test_cache_hit_returns_original_seconds_and_cached_flag` (FakeLLM inner; second call → `cached is True`, same `seconds`, inner called once).
  - `test_cache_key_changes_with_prompt_model_and_params`.
  - `test_backend_down_names_url` (`post_json` raises `LLMUnavailable("http://localhost:11434/v1/...")`; message contains the URL).
  - `test_rerun_continues_from_cache` (fake inner fails on call 3 of 5; second pass calls inner only for the 3 unfinished prompts).
  - `test_llm_config_rejects_unknown_key`.
- [ ] **Step 2:** `uv run pytest tests/test_llm.py -v` → FAIL (imports).
- [ ] **Step 3:** Implement the interfaces above; `configs/llm/ollama.yaml` (`backend: ollama`, `model: TBD-after-bakeoff` placeholder string, comment says Task 13 fills it) and `configs/llm/vllm.yaml` likewise.
- [ ] **Step 4:** `uv run pytest tests/test_llm.py -v` → PASS; full `uv run pytest` (Qdrant up) → 0 skipped; ruff.
- [ ] **Step 5:** Commit `feat: LLM client (OpenAI-compatible backends) with disk cache`.

### Task 2: Gemini backend (rate limits, retries, quota, budget)

**Files:** Create `src/ragscope/llm/gemini.py`, `src/ragscope/llm/env.py`; modify `src/ragscope/llm/__init__.py`; create `configs/llm/gemma-judge.yaml` (`gemma-4-31b-it`), `configs/llm/gemini-flash-lite.yaml` (`gemini-3.5-flash-lite`), `configs/llm/gemini-cross-check.yaml` (`gemini-3.8-flash`, `api_key_env: GEMINI_PAID_API_KEY`, `budget_tokens` placeholder `0` with a comment: set in Task 13 from balance and price); test `tests/test_gemini.py`.

**Interfaces — Produces:**
- `read_env_key(name: str, env_file: Path = Path(".env")) -> str | None` (process env first, then `.env` lines `NAME=value`; no new dependency).
- `GEMINI_LIMITS: dict[str, tuple[int, int]]` = `{"gemma-4-31b-it": (30, 16_000), "gemini-3.5-flash-lite": (15, 250_000), "gemini-3.8-flash": (5, 250_000)}` (RPM, TPM).
- `GeminiClient(cfg: LLMConfig, api_key: str, clock=time.monotonic, sleep=time.sleep)`: POST `https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent`, header `x-goog-api-key`; body `contents`, `generationConfig {temperature, maxOutputTokens, seed}`, `systemInstruction` except for `gemma-*` (system prepended to prompt). Text = joined `candidates[0].content.parts[].text`; tokens from `usageMetadata.promptTokenCount / candidatesTokenCount`.
- Sliding 60 s window limiter on requests and estimated tokens (`len(prompt) // 4 + max_tokens`).
- Retry 429 / 5xx with waits 2, 4, 8, 16, 32 s; a 429 whose body mentions a per-day quota raises `QuotaExhausted(model)` at once.
- `budget_tokens`: before a call whose estimate would push the running total past it → `BudgetExceeded`.
- `make_client` builds `GeminiClient` when `backend == "gemini"`; a missing key → `ValueError` naming `api_key_env`.

- [ ] **Step 1: Failing tests** (fake clock/sleep, monkeypatched `post_json`): `test_request_shape_and_parse`, `test_gemma_gets_system_in_prompt`, `test_waits_when_rpm_reached` (31st call within 60 s sleeps), `test_waits_when_tpm_reached`, `test_retries_minute_429_then_succeeds`, `test_daily_quota_raises_quota_exhausted`, `test_budget_exceeded_before_call`, `test_missing_key_names_env_var`, `test_read_env_key_from_file`.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** tests PASS; full suite 0 skipped; ruff.
- [ ] **Step 5:** Commit `feat: Gemini backend with rate limits, retries, quota and budget stops`.

### Task 3: Query rewrite module

**Files:** Create `src/ragscope/rewrite/rewrite.py`; modify `src/ragscope/rewrite/__init__.py`; test `tests/test_rewrite.py`.

**Interfaces — Consumes:** `LLMClient`, `LLMResult`, `FakeLLM` (Task 1). **Produces:**
- `REWRITE_MODES = ("none", "rewrite", "multi_query", "hyde")`; `PROMPT_VERSION = "m3-v1"`.
- `Rewrite` (frozen dataclass): `mode: str, queries: list[str], as_passage: bool, seconds: float, cached: bool, fallback: bool`.
- `rewrite_query(llm: LLMClient | None, query: str, mode: str, n_variants: int = 3) -> Rewrite`:
  - `none` → `queries=[query]`, no LLM call, `seconds=0.0`.
  - `rewrite` → one cleaned line (strip quotes, labels like "Rewritten query:").
  - `multi_query` → `[query] + variants` parsed from numbered/bulleted lines, deduplicated (case-insensitive), at most `n_variants`.
  - `hyde` → `[passage]`, `as_passage=True` (~100-word abstract-style passage prompt).
  - Unparseable / empty output → `queries=[query]`, `as_passage=False`, `fallback=True`.
  - `mode != "none"` with `llm is None` → `ValueError`.

- [ ] **Step 1: Failing tests:** `test_none_makes_no_llm_call`, `test_rewrite_strips_labels_and_quotes`, `test_multi_query_parses_numbered_and_bulleted_lines` (reply `"1. a\n2) b\n- c\n- a"` → `[query, "a", "b", "c"]`), `test_multi_query_caps_at_n_variants`, `test_hyde_marks_passage`, `test_empty_output_falls_back` (each mode), `test_unknown_mode_raises`, `test_llm_required_for_non_none`.
- [ ] **Steps 2–4:** FAIL → implement → PASS; full suite 0 skipped; ruff.
- [ ] **Step 5:** Commit `feat: query rewrite modes (rewrite, multi-query, HyDE) with fallbacks`.

### Task 4: Rewrite inside the pipeline

**Files:** Modify `src/ragscope/pipeline.py`; test `tests/test_rewrite_pipeline.py`.

**Interfaces — Consumes:** `Rewrite` (Task 3). **Produces:**
- `SearchResult` gains `queries: list[str] = field(default_factory=list)` (the texts actually searched).
- `Pipeline.run(query, retrieval, rerank, k, trace_depth=0, rewrite: Rewrite | None = None)`. `None` or mode `none` → exactly today's code path (same timings keys). Otherwise: the first stage (BM25 / dense / fusion, as configured) runs once per text in `rewrite.queries` — dense uses `encode_passages` when `rewrite.as_passage`; per-stage seconds are summed over texts; with >1 text the rankings are fused by `rrf(..., k=60)` timed as `rewrite_fusion` and traced as `rewrite_fused`; rerank scores against the original `query`; `timings["rewrite"] = rewrite.seconds`; `total` includes it.
- Approach: extract the existing first-stage block into `_first_stage(text, r, timings, trace, as_passage) -> dict[str, float]` used by both paths.

- [ ] **Step 1: Failing tests** (fixture pipeline, BM25 + stubbed dense like `tests/test_trace.py`): `test_rewrite_none_identical_to_m1` (ranking, timing keys and stages equal `run(...)` without rewrite on 5 fixture queries), `test_multi_query_fuses_variants_with_rrf` (stub BM25 rankings per text; expected RRF order), `test_hyde_uses_passage_encoder` (spy: `encode_passages` called, `encode_queries` not), `test_rerank_uses_original_query` (spy reranker receives the original text), `test_rewrite_timings_and_queries_recorded` (`rewrite`, `rewrite_fusion` keys; `result.queries`).
- [ ] **Steps 2–4:** FAIL → implement → PASS; full suite 0 skipped (M1 tests unchanged and green); ruff.
- [ ] **Step 5:** Commit `feat: pipeline searches rewritten queries and fuses them`.

### Task 5: Rewrite ablation runner and CLI

**Files:** Modify `src/ragscope/config.py`, `src/ragscope/eval/runner.py`, `src/ragscope/cli.py`; test `tests/test_rewrite_runner.py`.

**Interfaces — Produces:**
- `RewriteConfig`: `mode: Literal["none", "rewrite", "multi_query", "hyde"] = "none"` (the Literal lives in `config.py`; `rewrite.REWRITE_MODES` is derived from it, no import cycle), `n_variants: int = 3`. `PipelineConfig` gains `rewrite: RewriteConfig = RewriteConfig()` and `llm: LLMConfig | None = None`; validator: `rewrite.mode != "none"` needs `llm`.
- `run_config(cfg)`: when `rewrite.mode != "none"`: build the client with `make_client(cfg.llm, cfg.cache_dir)`; phase 1 makes every rewrite (cached, resumable), phase 2 times retrieval with `pipeline.run(..., rewrite=...)`. The result file gains `"rewrite": {"mode", "n_variants", "prompt_version", "n_fallback", "llm": {"backend", "model"}}` only in that case (M1 shape unchanged for `none`).
- CLI: `ragscope eval-retrieval -c CFG [--rewrite MODE --llm-config PATH]` → `cfg.rewrite.mode = MODE`, `cfg.llm = load_llm_config(PATH)`, `cfg.name = f"{cfg.name}__{MODE}"` (results file `results/<ds>/<split>/<name>__<mode>.json`).

- [ ] **Step 1: Failing tests** (fixture config, FakeLLM via monkeypatched `make_client`): `test_rewrite_run_writes_suffixed_file_with_rewrite_block`, `test_none_run_has_no_rewrite_block`, `test_rewrite_needs_llm_config` (CLI exit 1 with message), `test_fallback_count_recorded`, `test_second_run_makes_no_new_llm_calls`.
- [ ] **Steps 2–4:** FAIL → implement → PASS; full suite 0 skipped; ruff.
- [ ] **Step 5:** Commit `feat: rewrite ablation runs from the CLI`.

### Task 6: Report — rewrite ablation section

**Files:** Modify `scripts/make_report.py`, `src/ragscope/eval/__init__.py`; test `tests/test_report.py`.

**Interfaces — Produces:** `PRIMARY_REWRITE_CONFIGS = ("bm25", "dense_bge-base", "hybrid_weighted")`, `REWRITE_MODES` reused; `rewrite_section(dataset: str, root: Path = RESULTS) -> list[str]`: for each `<cfg>__<mode>.json` present, paired comparison vs `<cfg>.json` on nDCG@10 (existing `paired_bootstrap_ci`, `paired_randomization_test`, 10,000 resamples, seed 42); primary table = 9 rows, Holm over those 9; exploratory table = the other rows, Holm over all 24 (primary + exploratory), titled "exploratory"; per-mode rewrite latency p50/p95 and fallback counts. Returns `[]` when no rewrite results exist. M1 sections unchanged.

- [ ] **Step 1: Failing tests** on a fake results tree: `test_primary_holm_over_nine`, `test_exploratory_holm_over_twenty_four`, `test_no_rewrite_results_no_section`, `test_m1_sections_unchanged` (output for a tree without rewrite files equals the current output).
- [ ] **Steps 2–4:** FAIL → implement → PASS; ruff.
- [ ] **Step 5:** Commit `feat: report section for the pre-registered rewrite ablation`.

### Task 7: Cited answer generation

**Files:** Create `src/ragscope/generate/answer.py`; modify `src/ragscope/generate/__init__.py`; test `tests/test_answer.py`.

**Interfaces — Produces:**
- `ABSTAIN_PHRASE = "Not enough evidence in the corpus."`, `PROMPT_VERSION = "m3-v1"`.
- `build_prompt(question: str, sources: list[dict]) -> tuple[str, str]` → `(system, prompt)`; sources numbered `[1]..[n]` with title and text; system says: answer only from the sources, cite every claim with `[n]`, otherwise reply exactly the abstain phrase.
- `parse_citations(text: str, n_sources: int) -> tuple[list[int], list[int]]` → valid numbers (first-appearance order, no duplicates) and invalid ones; handles `[2]`, `[1, 3]`, `[1][2]`.
- `is_abstention(text: str) -> bool`: lowercase, collapse whitespace, drop punctuation; substring of the normalized phrase.
- `Answer` (dataclass): `text, cited_doc_ids: list[str], invalid_citations: list[int], abstained: bool, uncited: bool, seconds: float, cached: bool, backend: str, model: str`.
- `answer_question(llm: LLMClient, question: str, sources: list[dict]) -> Answer` (`uncited` = not abstained and no valid citation).

- [ ] **Step 1: Failing tests:** `test_prompt_numbers_sources`, `test_parse_single_multi_and_adjacent_citations`, `test_out_of_range_citation_is_invalid` (`[7]` with 5 sources), `test_abstention_detected_with_case_and_punctuation_changes`, `test_uncited_answer_flagged`, `test_cited_doc_ids_follow_first_appearance`.
- [ ] **Steps 2–4:** FAIL → implement → PASS; ruff.
- [ ] **Step 5:** Commit `feat: cited answer generation with citation parsing and abstention detection`.

### Task 8: `/ask` endpoint, rewrite in `/search`

**Files:** Modify `src/ragscope/api/app.py`, `src/ragscope/cli.py` (`serve` gains `--llm-config` for the rewrite LLM, default `configs/llm/ollama.yaml`, and `--generator-config` (repeatable), default `configs/llm/ollama.yaml`, `configs/llm/vllm.yaml`, `configs/llm/gemini-flash-lite.yaml`); test `tests/test_api.py`.

**Interfaces — Produces:**
- `/search` accepts `rewrite` in `REWRITE_MODES` (the M3 rejection is removed); a non-`none` mode uses the server's rewrite LLM; none configured or unreachable → 422.
- `AskRequest(SearchRequest)`: `generator: str | None = None` (an option name from `/config`), `k_context: int = 5` (1–10).
- `create_app(pipeline, defaults, *, llm_configs: dict[str, LLMConfig] | None = None, client_factory: Callable[[LLMConfig], LLMClient] = <make_client with cache>)`. Generator names: `"<backend>:<model>"`. Clients are created lazily on first use and kept. `available_generators()`: gemini only when its key is present; local ones only when `GET {base_url}/models` answers within 1 s.
- `POST /ask` → `{"answer", "citations": [{"n", "doc_id", "title", "url"}], "invalid_citations", "abstained", "uncited", "results" (the context docs), "trace", "timings_ms" (search stages + "generation" + "total"), "settings" (incl. "generator", "k_context")}`; same `_RUN_LOCK`.
- `/config` options gain `"rewrite": list(REWRITE_MODES)` (`none` only if no rewrite LLM) and `"generator": [...]`.

- [ ] **Step 1: Failing tests** (fixture pipeline, FakeLLM through `client_factory`): `test_ask_returns_answer_with_citations`, `test_ask_unknown_generator_422_lists_options`, `test_ask_gemini_hidden_without_key`, `test_search_rewrite_without_llm_422`, `test_search_multi_query_trace_has_queries`, `test_ask_abstention_flag`, `test_config_lists_generators_and_rewrite_modes`; update the old rewrite-422 test to the new rule.
- [ ] **Steps 2–4:** FAIL → implement → PASS; full suite 0 skipped; ruff.
- [ ] **Step 5:** Commit `feat: /ask with cited answers; rewrite modes in /search`.

### Task 9: Answer eval set builder

**Files:** Modify `src/ragscope/data/arxiv.py`, `src/ragscope/config.py`, `src/ragscope/cli.py`; create `src/ragscope/eval/answer_set.py`, `configs/arxiv/answer_eval.yaml`; test `tests/test_answer_set.py`.

**Interfaces — Produces:**
- `sample_unindexed(zip_path: Path, indexed_ids: set[str], n: int, seed: int) -> list[dict]`: one streaming pass with the ingest category filter; reservoir sample of matched papers not in `indexed_ids` (paper dicts as `to_paper`).
- `AnswerEvalConfig` (`extra="forbid"`): `pipeline_config: Path` (= `configs/arxiv/serve.yaml`), `question_llm: Path`, `judge_llm: Path`, `generators: dict[str, Path]`, `cross_check_llm: Path`, `n_answerable: 240`, `n_unindexed: 40`, `n_traps: 20`, `n_dev: 50`, `max_jaccard: float | None = None`, `k_context: 5`, `screen_top: 3`, `n_label_questions: 50`, `n_label_claims: 150`, `cross_check_n: 100`, `seed: 42`; `load_answer_eval_config(path)`.
- `token_jaccard(a: str, b: str) -> float` on lowercase `\w+` token sets.
- `build_answer_set(cfg, dataset, unindexed, question_llm, screen) -> list[dict]`; item keys: `qid, question, type ("answerable" | "unindexed" | "trap"), gold (doc_id | None), source_id, source_text, jaccard, flagged, fallback, split ("dev" | "test")`. Prompts: `QUESTION_PROMPT` (paraphrase, own words, one question answerable from the abstract alone), `TRAP_PROMPT` (change one concrete detail: dataset, number or method, so the abstract no longer answers it), `SCREEN_PROMPT` (yes/no: does this abstract answer the question?). `screen(question) -> bool` runs the serve retrieval top `screen_top` and asks the judge LLM; any yes → `flagged`. Dev slice: `n_dev` items, stratified by type, seeded.
- CLI `ragscope build-answer-set -c configs/arxiv/answer_eval.yaml --source data/raw/archive.zip` → `data/processed/arxiv/answer_set.jsonl` and `results/arxiv/answer_set_stats.json` (counts by type and split, jaccard quantiles, flagged count, fallbacks, prompt version, LLM model). Resumable via the LLM cache.

- [ ] **Step 1: Failing tests** (tiny in-memory zip like `tests/test_arxiv.py`, FakeLLM): `test_sample_unindexed_excludes_indexed_and_is_seeded`, `test_token_jaccard_values` (`("a b c", "b c d") == 0.5`), `test_build_counts_types_and_dev_split`, `test_trap_and_unindexed_have_no_gold`, `test_screen_yes_flags_question`, `test_unparseable_question_marked_fallback`, `test_cli_writes_set_and_stats`.
- [ ] **Steps 2–4:** FAIL → implement → PASS; full suite 0 skipped; ruff.
- [ ] **Step 5:** Commit `feat: arXiv answer eval set builder (paraphrased, unanswerable, traps, screening)`.

### Task 10: Answer eval runner

**Files:** Create `src/ragscope/eval/answers.py`; modify `src/ragscope/cli.py` (replace the `eval-answers` stub; delete `_not_implemented` and `test_later_milestone_stub_exits_1`, the last stub is gone); test `tests/test_answers_eval.py`.

**Interfaces — Consumes:** `answer_question` (Task 7), `AnswerEvalConfig` (Task 9), `Pipeline.run`. **Produces:**
- `run_answers(cfg: AnswerEvalConfig, generator: str, split: str = "test") -> Path`: questions of `split` with `jaccard <= max_jaccard` (if set); retrieval = serve config, rewrite `none`; top `k_context` docs → `answer_question`; writes `results/arxiv/answers/<generator-name>__<split>.json` with `per_question` (qid, type, gold, context doc_ids, answer fields, timings) and `metrics`:
  - `hit_rate` (gold in context, answerable only);
  - `citation_recall` (answerable: 1 if gold cited else 0; abstained → 0);
  - `citation_precision` (answerable answers with ≥ 1 valid citation: share of cited docs equal to gold);
  - `abstention_rate` by type; `uncited_rate`; latency p50/p95 per stage incl. `generation`.
- CLI `ragscope eval-answers -c configs/arxiv/answer_eval.yaml --generator NAME [--split dev|test]`.

- [ ] **Step 1: Failing tests** (fixture-sized fake answer set + FakeLLM + BM25 fixture pipeline): `test_metrics_on_known_answers` (hand-computed hit/precision/recall/abstention), `test_jaccard_filter_applied`, `test_abstained_answerable_counts_zero_recall`, `test_cli_eval_answers_writes_file`.
- [ ] **Steps 2–4:** FAIL → implement → PASS; full suite 0 skipped; ruff.
- [ ] **Step 5:** Commit `feat: answer eval runner (hit rate, citation precision/recall, abstention)`.

### Task 11: Faithfulness judge, NLI check, labels and kappa

**Files:** Create `src/ragscope/eval/faithfulness.py`, `src/ragscope/eval/labels.py`; modify `src/ragscope/eval/stats.py`, `src/ragscope/cli.py`, `.gitignore` (`labels/key.json`); test `tests/test_faithfulness.py`, `tests/test_labels.py`.

**Interfaces — Produces:**
- `Claim` (dataclass): `text: str, citations: list[int]`.
- `split_claims(llm, answer_text: str) -> tuple[list[Claim], bool]` — `CLAIMS_PROMPT` asks for a JSON list of `{"claim", "citations"}`; broken JSON → sentence split with per-sentence `[n]` parsing, returns `fallback=True`.
- `judge_claims(llm, items: list[dict], seed: int) -> list[bool]` — items `{claim, source_text}` judged in a seeded random order, `JUDGE_PROMPT` gives no system or generator name (blind); answer parsed as yes/no (unparseable → `None`, counted and reported). A claim with no valid citation is `False` without a call.
- `faithfulness(answer_claim_labels: list[bool]) -> float` (supported / all; abstained answers excluded upstream).
- `nli_entailment(model_name: str, pairs: list[tuple[str, str]]) -> list[float]` via `sentence_transformers.CrossEncoder` softmax entailment probability (model name chosen in Task 13 after checking it exists on Hugging Face; tests stub the model).
- `cohen_kappa(a: list[bool], b: list[bool]) -> float` and `kappa_ci(a, b, n_resamples=10_000, seed=42) -> tuple[float, float, float]` in `stats.py`.
- CLI: `ragscope judge-answers -c ... --generator NAME` → `results/arxiv/answers/<gen>__test__faithfulness.json` (per-claim labels, per-answer faithfulness, mean with bootstrap CI, NLI scores and judge–NLI agreement); `ragscope export-labels -c ...` → `labels/labels.csv` (`n_label_questions` questions + `n_label_claims` claims sampled across generators, seeded, judge labels NOT included; a hidden key file `labels/key.json` maps rows to items); `ragscope import-labels -c ... labels/labels.csv` → `results/arxiv/labels.json` (question-quality stats; judge-vs-owner kappa with CI; NLI-vs-owner kappa); `ragscope cross-check -c ...` → re-judges `cross_check_n` claims with `cross_check_llm` (budgeted) → `results/arxiv/cross_check.json` (judge–judge kappa with CI, tokens spent).
- `labels/key.json` is gitignored until the labels are imported; the filled `labels/labels.csv` and the key are committed in Task 13.

- [ ] **Step 1: Failing tests:** `test_split_claims_json_and_fallback`, `test_uncited_claim_unsupported_without_call`, `test_judge_order_is_shuffled_and_blind` (prompt contains no generator/model name; order differs from input, seeded), `test_unparseable_verdict_counted`, `test_cohen_kappa_known_values` (perfect = 1.0; a hand-computed 2×2 case), `test_kappa_ci_contains_point`, `test_export_hides_judge_labels`, `test_import_computes_kappa`, `test_cross_check_stops_at_budget`.
- [ ] **Steps 2–4:** FAIL → implement → PASS; full suite 0 skipped; ruff.
- [ ] **Step 5:** Commit `feat: claim-level faithfulness judge, NLI check, labelling and kappa`.

### Task 12: LLM bake-off and serving benchmark scripts

**Files:** Create `scripts/llm_bakeoff.py`, `scripts/llm_bench.py`, `src/ragscope/llm/vram.py`; test `tests/test_llm_scripts.py`.

**Interfaces — Produces:**
- `PeakVRAM` context manager polling `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits` every 0.5 s → `.peak_mib` (no GPU → `None`, recorded as such).
- `llm_bakeoff.py --candidates configs/llm/candidates/*.yaml`: per candidate, 30 rewrite prompts (10 dev queries per BEIR set, seeded) → format compliance (no fallback) per mode; 30 answers on the arXiv dev slice → valid-citation rate, abstention, claim faithfulness judged by Gemma (Task 11 functions); tokens/s; peak VRAM → `results/llm/bakeoff.json` and a printed table.
- `llm_bench.py --model-config A.yaml --model-config B.yaml`: 50 fixed prompts, no cache, concurrency 1 and 8 → throughput (output tokens/s), latency p50/p95, peak VRAM, exact-output agreement between the two backends at temperature 0 → `results/llm/serving_bench.json`.

- [ ] **Step 1: Failing tests:** `test_bench_metrics_from_fake_clients` (two FakeLLMs, known timings → throughput/percentiles), `test_peak_vram_none_without_nvidia_smi`, `test_bakeoff_compliance_counts`.
- [ ] **Steps 2–4:** FAIL → implement → PASS; ruff.
- [ ] **Step 5:** Commit `feat: LLM bake-off and Ollama-vs-vLLM benchmark scripts`.

### Task 13: Real runs (controller, with Serdar's gates)

No new code beyond config values and fixes. Each step's output goes to `results/`; commit at the end.

- [ ] **Step 1: Candidates.** Pick 2–3 current ~3–4B instruct models that exist both in the Ollama library and as AWQ/GPTQ on Hugging Face (check pages; record links). Tell Serdar the total download size; pull after OK. Write `configs/llm/candidates/*.yaml`.
- [ ] **Step 2: Answer set.** `ragscope build-answer-set` (free tier; may span days — resumable). Inspect dev-slice jaccard distribution; set `max_jaccard` (rule written in DECISIONS before any test answers exist).
- [ ] **Step 3: Bake-off** on Ollama → choose the model (rule: highest claim faithfulness; ties → citation validity, then tokens/s; must fit VRAM with the serve models loaded). Fill `configs/llm/ollama.yaml`, `vllm.yaml`.
- [ ] **Step 4: Prompt development** on dev splits only (rewrite prompts on BEIR dev; answer prompt on arXiv dev). Freeze; bump `PROMPT_VERSION` if changed.
- [ ] **Step 5: vLLM.** Start WSL2; tell Serdar the download size (CUDA wheels + vLLM + AWQ weights); install after OK; serve with `--gpu-memory-utilization` chosen so the serve models fit (record value), `--max-model-len 8192`. If it cannot work: record why, use Ollama for measured runs.
- [ ] **Step 6: Serving benchmark** (`llm_bench.py`, Ollama vs vLLM, same model). Rerun the frozen prompts on dev with the measured backend; report those dev numbers.
- [ ] **Step 7: Rewrite ablation.** Time 20 rewrites per mode → estimate the full 1,271 × 3 generation and 72 retrieval runs; tell Serdar; run after OK (`eval-retrieval --rewrite` for every config × mode × dataset).
- [ ] **Step 8: Answer eval.** `eval-answers` for the local generator and `gemini:gemini-3.5-flash-lite` (test split); `judge-answers` for both.
- [ ] **Step 9: Labelling.** `export-labels`; send Serdar `labels/labels.csv` (~1.5 h, blind); `import-labels` when filled.
- [ ] **Step 10: Cross-check.** Serdar adds `GEMINI_PAID_API_KEY`; set `budget_tokens` from the current balance and price (show the arithmetic); `ragscope cross-check`.
- [ ] **Step 11:** Commit `results/` (+ filled `labels/labels.csv`, configs) `M3: rewrite ablation, answer eval, judge agreement, LLM benchmarks`.

### Task 14: Report and docs

**Files:** Modify `scripts/make_report.py`, `docs/DECISIONS.md`, `README.md`, `docs/OGRENME_NOTLARI.md`; create `docs/EVAL_PROTOCOL.md`; test `tests/test_report.py`.

- [ ] **Step 1:** `answers_section(root)` in `make_report.py`: answer-set stats, local vs Gemini table (hit rate, citation P/R, faithfulness with paired bootstrap CIs, abstention by type), judge agreement block (owner kappa with CI, NLI agreement, cross-check kappa) — the faithfulness table is not printed unless `results/arxiv/labels.json` exists; LLM bake-off and serving-benchmark tables. Tests on fake trees, including `test_faithfulness_hidden_without_kappa`.
- [ ] **Step 2:** `docs/EVAL_PROTOCOL.md`: how the answer set was built (prompts, types, screening, jaccard rule, dev/test, labelling instructions).
- [ ] **Step 3:** DECISIONS M3 entries (serving order, model choice and rule, pre-registration, rerank-on-original, HyDE both legs, faithfulness definition, abstention detection, free-tier plan and cross-check budget, vLLM settings or why not).
- [ ] **Step 4:** README: status, `/ask` example, reproduce steps for M3, limitations. OGRENME_NOTLARI (Turkish): LLM serving (continuous batching, PagedAttention, quantization), rewrite modes, pre-registration and Holm, LLM-as-judge and kappa, faithfulness; numbers from `results/`; 3 interview Q&A each.
- [ ] **Step 5:** `uv run python scripts/make_report.py`; M1/M2 sections unchanged; full suite 0 skipped; ruff; commit `docs: M3 report, protocol, decisions, README, learning notes`; push; CI green.
- [ ] **Step 6:** Turkish milestone summary to Serdar.
