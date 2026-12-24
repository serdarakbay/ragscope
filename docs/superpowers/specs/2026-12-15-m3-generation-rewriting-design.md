# M3 — Generation and query rewriting: design

Status: draft for approval (2026-12-15). Brief: `RAGSCOPE_PROMPT.md` §2, §3, §4, §5C, §6, §7.1, §7.3, §9 (M3).

## Intent

ragscope is a RAG system that measures itself. M1 measured retrieval on BEIR; M2 served retrieval
on a 200k-paper arXiv corpus with a trace. M3 adds the two LLM-dependent parts — query rewriting
and cited answer generation — and measures both with the same rigour as M1, so that the owner can
answer in an interview, with confidence intervals: "does query rewriting help, where, and why?" and
"what does a small local model lose against an API model when answering with citations?"

## Goals

1. One `LLMClient` interface with three backends: `ollama`, `vllm` (OpenAI-compatible server in
   WSL2), `gemini`. Every LLM output is cached on disk (key = hash of prompt + model + params).
2. Query rewrite modes `none`, `rewrite`, `multi_query` (n = 3 variants, fused with RRF), `hyde`,
   usable in configs, in `/search` and in `/ask`.
3. Rewrite ablation on the three BEIR test splits (§7.1), with a pre-registered primary analysis
   (below).
4. `POST /ask`: retrieval (same toggles as `/search`) → top-5 documents → answer with `[n]`
   citations; the model may answer "Not enough evidence in the corpus." Returns answer, citations
   (doc_id, title, url), the retrieval trace (incl. rewritten queries) and per-stage latency
   (rewrite, retrieval, rerank, generation).
5. Answer-level eval set for arXiv (§5C) and answer-quality evaluation (§7.3).
6. Local model chosen by a measured bake-off; Ollama vs vLLM compared on the same model.

## Non-goals (later milestones)

- Calibrated evidence gate, abstention metrics, risk–coverage, run-to-run variance (M4). M3 only
  records the model's own "Not enough evidence" answers so M4 can compare them with the gate.
- Agent mode, multi-document (synthesis) questions, web UI, Docker Compose for the API (M5).

## Anti-goals (failure even if it "works")

- Any number in docs that does not come from a file in `results/`.
- LLM judge scores reported without judge-vs-human agreement (Cohen's kappa).
- An eval set that flatters the system (questions copying abstract wording; judge that knows which
  system wrote the answer).
- Choosing configs, prompts or thresholds after looking at test results.
- The pipeline needing an API key to run end to end (Gemini stays optional).
- Changing M1/M2 behaviour or numbers.

## Constraints

- RTX 4060 Laptop, 8 GB VRAM; Windows + WSL2 (Ubuntu installed, currently stopped). Python 3.11,
  pinned deps, YAML configs, seeds. Ask before new dependencies, downloads > 2 GB and GPU jobs
  > ~20 min (give an estimate first).
- Gemini: free-tier key in a billing-free AI Studio project (`ragscope-free`, `GEMINI_API_KEY` in
  `.env`, verified). Free-tier limits read from AI Studio on 2026-12-15: Gemma 4 31B 30 RPM /
  16K TPM / 14.4K RPD; Gemini 3.5 Flash Lite 15 RPM / 250K TPM / 500 RPD; Gemini 3.8 Flash and
  Gemini 4 Hydrogen 5 RPM / 20 RPD. A paid Tier-1 project holds ~17 TL credit that the owner wants
  used fully (see Judge cross-check).
- Tests never skip (a skip fails); CI runs `-m "not gpu and not models"` with a Qdrant service.
  LLM calls in tests use a fake backend; real backends are marked (`llm`) and left out of CI.

## Approaches considered

Serving order:
- **A. vLLM first** (brief order): strong CV signal, but a risky WSL2/CUDA/vLLM install sits on
  the critical path.
- **B. Ollama first, vLLM added in M3 and used for the measured runs** — chosen by the owner.
  Development starts at once on the installed Ollama; vLLM brings continuous batching for the
  ~3.8k rewrite calls; Ollama vs vLLM (throughput, latency p50/p95, VRAM) on the same model is an
  extra measured finding. If vLLM cannot be made to work, measured runs use Ollama and the README
  says why (the brief's fallback).

Rewrite ablation scope:
- **A. Full grid** (8 configs × 3 modes × 3 datasets = 72 comparisons): Holm per dataset over 24
  makes borderline effects (raw p ≈ 0.004) non-significant; 72-row table.
- **B. Focused** (3 configs): keeps power, loses the rest of the grid.
- **C. Full grid run, primary analysis pre-registered** — chosen by the owner (below).

Generator model: choosing by benchmark tables (mostly maker-reported) vs **a small measured
bake-off** — chosen; the owner found a local Qwen model much weaker than Claude in an earlier
project, so the choice must be evidence-based, and the local-vs-API gap is measured, not hidden.

## Decided design

### LLM layer (`src/ragscope/llm/`)

- `LLMClient.generate(prompt, *, system=None, temperature=0.0, max_tokens, seed) -> LLMResult`
  (text, input/output token counts, seconds, backend, model). Backends: `ollama` (HTTP API),
  `vllm` (OpenAI-compatible HTTP), `gemini` (REST). Backend and model come from config.
- Disk cache: key = sha256 of (backend, model, prompt, system, params); a hit returns the stored
  result with its original seconds, plus a flag that it came from cache (latency tables only use
  fresh calls).
- Gemini client: rate limiting to the RPM/TPM above, retry with backoff on 429/5xx, resumable
  (cache makes a re-run continue where it stopped), and a token budget cap for paid calls.
- Deterministic decoding (temperature 0, fixed seed) for all measured runs.

### Local model choice (bake-off)

- 2–3 current instruct models of ~3–4B params with 4-bit weights, available in both Ollama (GGUF)
  and as AWQ/GPTQ for vLLM, verified to exist before use. VRAM budget: LLM + the API's preloaded
  retrieval models + Windows desktop within 8 GB.
- Same small set for each: ~30 rewrite prompts (BEIR dev queries) and ~30 cited answers (arXiv
  eval-set dev slice). Measured: answer faithfulness and citation validity (judge below),
  format compliance (citations parse, rewrite output parses), tokens/s, VRAM.
- Winner documented in DECISIONS.md with the table; that model is used for everything in M3.

### Serving

- Ollama for development. vLLM in WSL2 for measured runs: `gpu_memory_utilization` set so the
  retrieval models fit beside it, `max_model_len` ~8K, 4-bit weights. Only one LLM server holds
  VRAM at a time.
- Ollama vs vLLM benchmark on the chosen model: same prompts, concurrency 1 and 8; throughput,
  latency p50/p95, peak VRAM.

### Query rewriting (`src/ragscope/rewrite/`)

- `rewrite`: one clarified query. `multi_query`: 3 variants + the original, each retrieved,
  fused with RRF (k = 60, as in M1). `hyde`: a short hypothetical abstract, used as the query
  (dense: embedded with the passage prefix; BM25: as query text; hybrid: both legs).
- Prompts are developed only on BEIR dev splits (and arXiv dev slice); test splits are touched
  once, for the final runs.
- Rewrite is a pipeline stage with its own timing key (`rewrite`) and a trace entry (the rewritten
  queries); `none` leaves M1/M2 behaviour and numbers unchanged.

### Rewrite ablation (pre-registered, §7.1)

- Run: all 8 M1 configs × {rewrite, multi_query, hyde} × SciFact (300 test queries), NFCorpus
  (323), FiQA-2018 (648); baseline = the same config with `none` (M1 results).
- **Primary analysis (fixed now, before any results):** configs `bm25`, `dense_bge-base`,
  `hybrid_weighted` × 3 modes vs `none`; nDCG@10; paired bootstrap 95% CI, randomization test,
  10,000 resamples, Holm over these 9 comparisons per dataset (M1 convention: Holm per dataset).
  Hypotheses: rewrite helps BM25 most (vocabulary mismatch), dense least; open question whether it
  adds anything on top of the best system.
- **Exploratory:** the other 5 configs, Holm over all 24 per dataset, labelled exploratory.
- Latency p50/p95 per stage reported for every run; LLM cost = ~1,271 queries × 3 modes
  (~3.8k calls, cached, shared by all configs). GPU time estimate given before running.

### `/ask` (`src/ragscope/generate/`, `src/ragscope/api/`)

- Request: the `/search` toggles + `rewrite` (now all four modes) + `generator` (backend/model
  from `/config` options) + `k_context` (default 5).
- Prompt: answer only from the numbered sources, cite each claim with `[n]`, otherwise say
  "Not enough evidence in the corpus." Citations parsed and mapped to doc_ids; a citation to a
  number not in the context is recorded as invalid.
- Response: answer, citations, abstained (model's own phrase detected), trace, timings_ms.
  Same one-request-at-a-time lock as `/search`.

### Answer eval set (§5C, `docs/EVAL_PROTOCOL.md`)

- ~240 answerable: random indexed arXiv abstracts (seeded), one question each, generated by
  Gemma 4 31B with an instruction to paraphrase (own words, no copied phrases). Gold = that paper.
- ~60 unanswerable: (a) questions from papers that matched the category filter but were not
  indexed (~311k such papers), screened by retrieval: if the top results look like they answer it,
  the question is flagged; (b) near-miss traps: a detail of an indexed paper altered (wrong dataset,
  wrong number) so that the faithful answer is "not enough evidence".
- Leakage control: lexical overlap (token Jaccard) between question and source abstract measured,
  reported, and questions above a threshold (fixed on the dev slice) dropped.
- Split: a dev slice (~50) for prompt and threshold work; the rest is test.
- `labels.csv` for the owner: 50 random questions with source abstract and columns
  `sensible`, `answerable_from_gold`, `gold_correct` (+ notes). Question-quality stats come from
  these labels.

### Answer quality (§7.3)

- Gold-document hit rate in the top-5 context; citation precision and recall against the gold doc.
- Faithfulness, claim level: the answer is split into atomic claims; each claim is judged
  "supported / not supported" by the cited source. Judge: Gemma 4 31B (free tier), blind to which
  system wrote the answer, items in random order.
- Second, LLM-free signal: a local NLI cross-encoder (via `sentence-transformers`, no new
  dependency) scores claim–source entailment; its agreement with the judge is reported.
- Judge vs owner: Cohen's kappa on the owner's labels of a judged subset; judge scores are never
  shown without it.
- Judge cross-check: Gemini 3.8 Flash (paid project, budget-capped to the ~17 TL credit) re-judges
  a 50–100 item sample; judge–judge agreement reported.
- Systems compared: chosen local model vs a Gemini generator (Gemini 3.5 Flash Lite, free tier),
  same retrieval and prompts; paired CIs on each metric. Prompt-level abstention rate on the
  unanswerable questions recorded for M4.

### Outputs

- `results/<dataset>/test/<config>__<mode>.json` for the ablation (same shape as M1);
  `results/arxiv/answers/...` for answer eval; `results/llm/` for the bake-off and the
  Ollama-vs-vLLM benchmark. `make_report.py` gains M3 sections; README headline unchanged unless
  the owner decides otherwise.
- DECISIONS.md, README, OGRENME_NOTLARI.md (Turkish, with interview Q&A) updated at the end.

## Calls made after the builder check (author's calls, owner may override)

1. **Answer-eval retrieval** (pre-registered): the arXiv server default (`configs/arxiv/serve.yaml`:
   hybrid weighted, bge-base, w = 0.7, no reranker), rewrite `none`, `k_context` = 5. Rewrite is
   not a factor in the answer eval; its effect is measured on BEIR only.
2. **Rate limits**: free tier for question generation, claim splitting and judging (Gemma 4 31B)
   and for the Gemini generator arm (3.5 Flash Lite); multi-day wall clock is acceptable because
   every call is cached and resumable. The paid project is used only for the judge cross-check.
   Gemma writes the questions and judges answers written by other models (the local model and
   Flash Lite), never its own; the 3.8 Flash cross-check and the NLI signal guard against a
   single-family judge.
3. **Faithfulness aggregation**: per answer, supported claims / all claims; a claim with no
   citation counts as unsupported; abstaining answers are excluded from faithfulness and reported
   as the abstention rate. Answerable questions enter the paired CIs for hit rate, citation
   precision/recall and faithfulness; unanswerable questions only give the abstention rate
   (correct-abstention analysis is M4).
4. **Rewrite + rerank**: the reranker always scores against the original query, on the candidate
   pool after rewrite (for `multi_query`, after the RRF fusion of the variant rankings). HyDE uses
   the hypothetical abstract for both legs of hybrid; BM25 gets it as query text.
5. **Backends**: prompts are developed on Ollama and frozen on the dev data; before the test runs
   the frozen prompts are re-run on vLLM on the dev data and those dev numbers are reported
   (cache keys include the backend). The Ollama-vs-vLLM benchmark also reports output agreement
   at temperature 0.
6. **Abstention detection**: normalized substring match on "Not enough evidence in the corpus";
   an answer with no valid `[n]` citation that is not an abstention is stored with
   `uncited = true` (both fields kept for M4).
7. **`/ask` generators**: clients are created lazily per request; `/config` lists `gemini` only
   when `GEMINI_API_KEY` is set and local backends only when reachable; an unlisted generator → 422.
8. **SciFact dev** = its train split (as in M1, DECISIONS.md).
9. **Owner labelling** (owner's decision: both question quality and a robust judge check): one
   CSV, one session (~1.5 h), done blind (the judge's labels are not shown): (a) 50 random
   questions — `sensible`, `answerable_from_gold`, `gold_correct`; (b) 150 random claims from the
   judged test answers — `supported` yes/no against the cited source. Kappa reported with a
   bootstrap 95% CI. Scheduled once the eval set and the first judged answers exist; other work
   continues meanwhile, only the final answer-quality report waits for the labels.

## Left to the builder (plan)

Exact prompts, the Jaccard threshold value (dev slice), cache file layout, how claims are split
(LLM prompt vs sentence split), NLI model choice (must exist on Hugging Face, checked), concrete
bake-off candidates (verified available), task order and sizes.
