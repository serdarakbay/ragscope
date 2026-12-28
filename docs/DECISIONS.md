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
- **Two-pass streaming ingest.** Pass 1 reads every record once and keeps only the id, v1 date and
  a match flag, which is enough to pick the newest 200,000 papers. Pass 2 re-reads the zip and
  writes only the chosen papers. The 5.8 GB file (5,799,438,572 bytes uncompressed, `results/arxiv/manual_checks.json`) is never held in memory and never extracted.
- **Any-category filter.** A paper matches if any of its categories is cs.CL, cs.LG, cs.AI or
  cs.IR, not only the primary one.
- **Recency = the v1 date** (`versions[0]["created"]`), newest first, ties broken by arXiv id
  ascending. Later versions would move old papers to the front.
- **Latency queries are titles of older, unselected papers:** 200 titles, `random.Random(42)`,
  drawn only from matching papers that were not kept. They resemble real queries but cannot match
  their own document in the corpus. They have no relevance judgments, so arXiv runs report
  latency only.
- **Hybrid settings transferred from M1:** bge-base-en-v1.5 and dense weight 0.7, with no tuning on
  arXiv (there are no judgments to tune on).
- **Server preloads everything at start** (BM25, all dense models, both rerankers), so a request
  never pays a model-load cost. With all 3 dense models and both rerankers loaded and the
  server idle after 3 queries, `nvidia-smi` showed 2067 MiB of 8188 MiB used on the whole GPU
  (Windows desktop included; `results/arxiv/serve_vram.json`).
- **BM25 cache is opt-in and used for arXiv only** (`retrieval.bm25_cache`). Building BM25 over
  200k papers is slow enough to cache; the BEIR corpora are small. A cache is ignored and rebuilt
  when the corpus fingerprint differs.
- **Results path `results/arxiv/test/`.** arXiv has no real split; `test` keeps the path layout
  the report already reads.
- **`rewrite` is accepted only as `none` until M3.** Any other value is a 422.
- **Corpus fingerprint keys every cache and collection.** The BM25 cache, the embedding `.npy`
  files and the Qdrant collection are checked against a hash of the corpus, so an edited corpus of equal
  size can no longer reuse stale data (the M1 count check could not catch that). The M1 caches were
  upgraded once and the BEIR collections re-uploaded once; the metrics did not change.
- **`qdrant_upload` now includes the HNSW build and the wait for green status.** M1 recorded the
  upload only, so the two numbers are not comparable. The report labels the column "Upload +
  HNSW".
- **Qdrant points carry `doc_id` plus display metadata, while search fetches `doc_id` only.**
  `QdrantIndex.ensure` stores `{"doc_id"} | meta` on each point, and `search()` requests
  `with_payload=["doc_id"]` alone. The title, authors, date, categories and URL come from the
  in-memory corpus, keeping per-query Qdrant responses small.
- **`ragscope index` saves its times** to `results/<dataset>/index/<config>.json`. A stage reused
  from cache is recorded as `null` and keeps the seconds measured when it was built; the report
  prints `cached` only if no time was ever measured.
- **Models load from the local Hugging Face cache first,** and go to the network only if they are
  missing. Runs and tests work offline once the models are downloaded.
- **Tests never skip.** A skip fails (`tests/conftest.py`), so a missing Qdrant cannot hide as a
  pass. CI runs Qdrant as a service container and runs `pytest -m "not gpu and not models"`; the
  `models` marker covers tests that download or load real models.
- **`rerank_model: null` in a request switches reranking off.** Leaving the field out uses the
  server default. Only an explicit null means "no reranker".
- **One search at a time on the GPU** (a lock around each request). Per-stage timings stay honest
  and VRAM use stays bounded. Concurrent throughput is not measured.
- **Authors are cut at 300 characters** in responses, at the last ", ", followed by " et al.".
  One paper in the kept corpus (`2507.06261`) lists 60,660 characters of authors (source:
  `results/arxiv/manual_checks.json`).
- **Latency is reported from the warm second pass** (`results/arxiv/test/`). The first pass right
  after indexing is kept in `results/arxiv/cold/` and shown in the report (cold Qdrant and OS
  cache). The first pass is likely slower because Qdrant and OS caches are cold; this was not
  isolated. It shows mainly in `dense_search` of the dense-only configs: `dense_bge-base` total
  p50 / p95 was 24.6 / 36.0 ms warm and 40.7 / 125.6 ms cold (`dense_search` 15.4 / 25.7 warm,
  29.7 / 115.7 cold). Some hybrid and rerank configs show no cold penalty (`hybrid_rrf` total p50
  30.3 warm, 29.6 cold; `hybrid_rrf_rerank_bge-reranker-base` 251.5 warm, 249.2 cold).
- **Qdrant `indexed_vectors_count` was 198,912 of 200,000** for bge-small and bge-base right after
  indexing, and 200,000 for e5-base. The remainder sits in a small segment below Qdrant's indexing
  threshold and is searched exactly; collection status was green. Source:
  `results/arxiv/manual_checks.json` (collection status read by hand, not a ragscope output).
- **Encode time vs the scratch extrapolation.** A scratch measurement on the first 5,000 docs
  (657 / 276 / 273 docs/s) predicted 5.1 / 12.1 / 12.2 min for bge-small / bge-base / e5-base
  (source: `results/arxiv/manual_checks.json`, copied by hand). The measured corpus encode
  (`results/arxiv/index/*.json`) took 6.3 / 15.1 / 15.7 min, i.e. 1.23x / 1.25x / 1.29x. The cause
  of the extra time was not measured.
- **`ragscope serve` warms up before listening:** one throwaway query goes through every loaded
  dense model and reranker (`Pipeline.warm_up`). A manual check saw the first two requests take
  417 ms for dense_encode and 686 ms for the first rerank (source:
  `results/arxiv/manual_checks.json`). The warm-up warms the model kernels; the Qdrant search may
  still be cold on the first request. It is not timed and not saved as a result.

## M3 — Generation and rewriting (2026-12-17)

- **Local model: `qwen3.5:4b`.** Two candidates were measured, `qwen3.5:4b` and `qwen3.5:9b`
  (Ollama 0.40.22, `num_ctx` 8192, sizes from `/api/ps`). The VRAM rule is LLM + the server's
  preloaded retrieval models + Windows desktop within 8188 MiB; the latter two take 2067 MiB
  (M2). `qwen3.5:9b` takes 6091 MiB (751 MiB of it spilled to the CPU), 8158 MiB in all, and
  fails. `qwen3.5:4b` takes 3209 MiB, 5276 MiB in all, and fits. The bake-off (finished
  2026-12-24, `docs/RESULTS.md`) shows what that costs: both follow every rewrite format, and on 28
  answered dev questions the 9B model's claims are judged supported at 0.93 against 0.75 for the 4B.
  As on the test split, a claim without a citation counts as unsupported there.
- **Thinking is turned off on every backend.** Gemma 4 and Qwen3.5 think by default and the
  reasoning used the whole `max_tokens` budget. Gemma gets `thinkingLevel: minimal`, Ollama
  gets `reasoning_effort: "none"`, vLLM gets `chat_template_kwargs: {"enable_thinking": false}`.
  An empty reply is an error (`LLMBadResponse`), never an answer.
- **Rewrite prompts frozen as `m3-v1`, unchanged.** On 30 seeded BEIR dev queries (10 per set)
  `qwen3.5:4b` parsed in every mode (compliance 1.0 for rewrite, multi_query and HyDE).
- **The LLM cache is keyed by backend and model**, so Ollama and vLLM outputs are never mixed;
  measured runs are generated on the measured backend.
- **Leakage threshold rule (written before any test answer exists): Tukey's upper fence.**
  `max_jaccard` = Q3 + 1.5 × IQR of the question–abstract token Jaccard over the parsed
  (non-fallback) items of the dev slice, all item types, quartiles by `numpy.percentile`
  (linear), rounded to 4 decimals. Test items above it are dropped by the answer runner. The
  rule only removes outliers, so with no copying nothing is dropped; a fixed cut such as 0.5
  was rejected as arbitrary.
- **NLI model: `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`** (MIT, 870 MB). It
  checks the Gemma claim judge without an LLM. Chosen over the base model
  `DeBERTa-v3-base-mnli-fever-anli` for the hard cases our claims look like: on ANLI round 3
  (adversarial) the model cards report 0.640 vs 0.495; on MNLI mismatched the two are close
  (0.908 vs 0.903). The label column is found by name (`entailment`), so the label order does
  not matter.
- **Judge cross-check: 300 claims on `gemini-3.8-flash`, capped at 150 TL.** Thinking stays on
  (the model's default, "medium"), since the cross-check is meant to be the stronger judge; a
  real call used 173 thinking tokens for a one-token verdict, so `max_tokens` is 2048. The cap
  becomes `budget_tokens` = 394,000: 150 TL = 2.96 USD at 50.678 TL/USD (the 10 USD credit grant
  shows as 506.78 TL), priced as if every token were output at the 2027 rate (7.50 USD per 1M,
  thinking included). With 200–500 thinking tokens per verdict, 300 claims cost about 0.5–2.5 USD.
- **vLLM 0.35.0 in WSL2 serves `cyankiwi/Qwen3.5-4B-AWQ-4bit`** as `qwen3.5-4b-awq` with
  `--max-model-len 8192 --gpu-memory-utilization 0.65 --max-num-seqs 16
  --limit-mm-per-prompt '{"image": 0, "video": 0}' --port 8001` (8000 is `ragscope serve`, so
  both can run together). 0.65 of 8 GiB leaves room for the server's
  retrieval models and the desktop (whole GPU 5258 MiB used with vLLM idle). Qwen3.5 is a hybrid
  (Mamba) model: the default 256 concurrent sequences needed more Mamba cache blocks than fit
  (43), so `--max-num-seqs` is 16, above the benchmark's concurrency 8. Triton needs a C
  compiler at start-up (`build-essential`, `python3.12-dev` in Ubuntu). Real-call check of the
  thinking switch: without `enable_thinking: false` the reply was 512 tokens of "thinking
  process" text in `content` (finish `length`); with it, a direct answer.
- **Answer prompt frozen at `m3-v1` after the dev check (2026-12-21).** On the 50-item dev slice
  both generators cite in the right format (no invalid, missing or empty citations), and every
  abstention on an answerable question is one where the gold paper was not among the 5 sources.
  Nothing pointed at the prompt, so it was not changed. `answer_eval.yaml` now points the `local`
  generator at vLLM (`qwen3.5-4b-awq`), the backend of the measured runs. The local dev and test
  answers were generated with the laptop in silent mode, so their generation latency is higher
  than normal; the serving benchmark is the speed reference.
- **Leakage threshold applied: `max_jaccard` = 0.1799 (2026-12-19).** The rule above on the 50 dev
  items gives 0.1799; it drops 3 of the 250 test items (1 trap, 2 unindexed), no answerable one.
- **Test answers, local vs Gemini (2026-12-21, 247 questions, the same 5 sources for both).** From
  `docs/RESULTS.md`: citation recall is the same (0.815), and so is abstention on answerable
  (0.145) and trap (0.875) questions. The local 4B model cites less precisely (0.850 vs 0.940; 0.910 without its 12 refusals that also cite) and
  abstains less often on unindexed questions (0.80 vs 1.00). No confidence interval is given here;
  the paired CIs come with the faithfulness table.
- **The BEIR fusion weight does not carry over to arXiv; the server now uses 0.5 (2026-12-24).**
  *Choice:* on 139 answerable calibration and dev questions, hit@5 is 0.827 with dense weight 0.7,
  0.849 with BM25 alone and 0.942 with 0.5, by a rule committed before the run
  (`scripts/arxiv_fusion.py`). *Confirmation* on 239 new questions, run once
  (`scripts/confirm_fusion.py`, EVAL_PROTOCOL section 7): **0.891 with 0.5 against 0.816 with 0.7**,
  +0.075 [+0.038, +0.113], p = 0.0001; 20 papers are found only with 0.5 and 2 only with 0.7. The
  Holm correction over the three planned tests can at most triple that p, so the decision does not
  wait for the other two. With `bge-small` the best setting on the choice questions is RRF (0.928).
  Two limits: an LLM wrote the questions from the abstracts, which favours BM25 and so a lower dense
  weight; and every M3 and M4 answer, gate and judge result was measured with 0.7, which
  `configs/arxiv/eval_frozen.yaml` keeps. The evidence gate was calibrated on 0.7 as well, so with the
  new default `/ask` reports `calibrated: false` for it.
- **Flagged unindexed questions are reported apart** (user choice, 2026-12-17). Screening marks an
  unindexed question `flagged` when the judge says one of the top-3 indexed hits answers it. For
  those, abstaining is not clearly right, so their abstention rate is `unindexed_flagged`, not
  part of `unindexed`. They stay in the set and in every other metric.
- **Serving benchmark corrected (2026-12-24).** The numbers of 2026-12-17 (vLLM 23 and 133 tok/s,
  Ollama 23 and 30 at concurrency 1 and 8) were wrong in absolute terms: the client called
  `localhost`, Windows tried IPv6 first, and every new connection lost 2.04 s. The laptop's power mode
  was not recorded either. Rerun with `127.0.0.1`, both servers one after the other: vLLM 62.7 and
  309.7, Ollama 55.9 and 48.4. Ollama's default serves one request at a time, so it was also run with
  8 slots: 172.3 tok/s. vLLM's lead at concurrency 8 is therefore 1.8x over a tuned Ollama, not the
  4.4x the first table suggested. Stored latencies of local generation before this date (rewrites,
  test answers, repeats) contain the same 2 s per call; texts and quality metrics are not affected.
- **Serving order: Ollama first, vLLM for the measured runs** (owner's choice over vLLM first).
  Development started at once on the installed Ollama, so the WSL2/CUDA/vLLM install was never
  on the critical path. vLLM adds continuous batching for the rewrite calls, and Ollama vs vLLM
  on the same model is measured (throughput, latency p50/p95, peak VRAM at concurrency 1 and 8).
  Only one LLM server holds VRAM at a time.
- **Rewrite ablation: full grid run, primary analysis pre-registered** (owner's choice over a
  72-comparison Holm or a 3-config subset). Fixed before any result: configs `bm25`,
  `dense_bge-base`, `hybrid_weighted` × {rewrite, multi_query, hyde} vs `none`, nDCG@10, paired
  bootstrap 95% CI and randomization test (10,000 resamples), Holm over these 9 per dataset. The
  other 5 configs are exploratory (Holm over all 24 per dataset, labelled so). Prompts are tuned
  on BEIR dev only; test splits are run once.
- **The reranker scores against the original query**, on the candidate pool after rewrite (for
  `multi_query`, after RRF of the variant rankings, k = 60). `multi_query` retrieves 3 variants
  plus the original. HyDE's hypothetical abstract is the query for both legs of hybrid: dense
  embeds it with the passage prefix, BM25 gets it as query text.
- **Rewrite ablation result (2026-12-19): rewriting stays off by default.** Primary analysis
  (9 comparisons per dataset, Holm), from `docs/RESULTS.md`:
  - SciFact: no significant change in any of the 9 (all |Δ nDCG@10| ≤ 0.012).
  - NFCorpus: `bm25` + multi_query +0.023 [+0.011, +0.035]; `bm25` + HyDE −0.048
    [−0.074, −0.021]; the other 7 not significant.
  - FiQA: 6 of 9 significantly worse (all rewrite and HyDE), none better. HyDE hurts most (`hybrid_weighted` −0.118,
    0.422 → 0.304); rewrite −0.018 to −0.049; multi_query not significant.
  - Exploratory: multi_query helps only behind a reranker on FiQA (MiniLM +0.008, bge-reranker
    +0.011, Holm over 24) and HyDE helps MiniLM on SciFact (+0.014); these are small and not
    pre-registered.
  The best system without rewriting (`hybrid_weighted`) is never beaten by a significant margin,
  and every rewrite adds an LLM call (~3–4 s per query at concurrency 1 on vLLM), so `/search`
  and `/ask` keep `rewrite: none` as the default and the answer eval stays on it as
  pre-registered. *Hypothesis, not tested:* FiQA questions are already in the answers' wording,
  and a 4B model's hypothetical answers drift from financial forum text.
- **Answer eval retrieval (pre-registered): the arXiv server default** (`configs/arxiv/serve.yaml`,
  hybrid weighted, bge-base, w = 0.7, no reranker), rewrite `none`, top 5 as sources. Rewrite is
  not a factor in the answer eval; its effect is measured on BEIR only.
- **Faithfulness = supported claims / judged claims, per answer.** A claim without a valid
  citation is unsupported. Abstaining answers are left out of faithfulness and reported as the
  abstention rate. Answerable questions enter the paired CIs (hit rate, citation P/R,
  faithfulness); unanswerable ones give only the abstention rate (correct-abstention analysis is
  M4).
- **Abstention = the fixed phrase.** The prompt tells the model to reply exactly "Not enough
  evidence in the corpus." when the sources do not answer; detection ignores case, spacing and
  punctuation. A refusal in other words is not counted as abstention.
- **Faithfulness result (2026-12-24), Gemma as the judge.** Per answer, supported claims / all claims:
  Gemini Flash Lite 0.954 [0.934, 0.972] over 176 answers, the local model 0.720 [0.677, 0.762] over
  181. *Where the gap comes from (looked at afterwards):* a claim without a citation counts as
  unsupported, and the local model leaves 217 of 774 claims uncited against 24 of 560. Over cited
  claims only the means are 0.994 and 0.980. So the local model mostly fails to cite; it seldom cites
  a source that does not support it. Some uncited claims are halves of a sentence whose citation
  comes later, which the claim splitter separates.
- **How far to trust that judge.** It rejects 49 of 50 claims with a swapped source and 46 of 50 with a
  changed number or direction. On 300 real claims, weighted by stratum, `gemini-3.8-flash` agrees with
  it on 89.9% and rejects 10.0% of the claims it accepts; on a random sample of the claims nobody
  doubted it rejects 24 of 258 (9.3% [6.1%, 13.5%]). Agreement with the NLI model is at chance level,
  because both accept nearly everything. The scores above are therefore probably too high by several
  points for both generators. The comparison between them rests on the missing citations, which need
  no judge. The cross-check used 173,487 tokens, at most 66 TL.
- **Free-tier plan for Gemini calls.** Question generation, screening, claim splitting and judging
  use Gemma 4 31B, and the Gemini generator arm uses Gemini 3.5 Flash Lite, both on the free tier
  in a billing-free project. A multi-day wall clock is accepted because every call is cached and
  resumable. The paid project is used only for the judge cross-check (cap above). Gemma judges
  answers written by other models, never its own; the 3.8 Flash cross-check and the NLI check
  guard against a single-family judge.
- **Ablation rewrites are generated 8 at a time on vLLM** (owner's choice, 2026-12-17), by
  `scripts/prefill_rewrites.py`, which makes the same calls as `eval-retrieval --rewrite` and
  fills the LLM cache; the 72 runs then read every rewrite from it. Sequential generation would
  have taken ~3.7 h (1,271 queries × ~10.4 s over the three modes at concurrency 1); at
  concurrency 8 vLLM gave 5.8× the throughput in the serving benchmark. Cost: the `rewrite`
  latency stored in those runs was measured under concurrency 8 (vLLM p50 latency was 27% higher
  at c=8 than at c=1), so the report gives rewrite latency from the concurrency-1 dev
  measurement on vLLM (3.41 / 2.95 / 4.07 s per query for rewrite / multi_query / hyde) and
  marks the per-run rewrite column as measured under concurrency. Retrieval metrics do not
  depend on this.
- **Ablation retrieval latency caveat (2026-12-19).** 59 of the 72 runs ran with the machine
  otherwise idle. The last 13 (nfcorpus multi_query: the 3 dense and hybrid_rrf; fiqa: the last
  2 multi_query and the 7 HyDE runs other than bm25) were rerun after Qdrant went down with the laptop's sleep, and
  they ran while unit tests for M4 ran in another checkout, so their stage latencies may be
  slightly high. Retrieval metrics are unaffected. Under multi_query each nfcorpus run has one query that fell back to the
  original query (variants not parseable); the other modes and datasets have no fallback.

## M4 — Evidence gate and run-to-run variance (2026-12-21)

- **Calibration set: 200 new questions, never used in M3.** 100 answerable, 60 unindexed and 40
  trap, built with the M3 prompts and `max_jaccard`, from papers the M3 set does not use. The 18
  unindexed questions that screening flagged are left out of the fit, as are the items the leakage
  and fallback rules drop, so 180 remain (100 / 41 / 39).
- **Risk is retrieval-level.** Answering is an error when the gold paper is not among the 5 sources
  (answerable), or when the question should not be answered at all (unindexed, trap). Coverage is
  the share of questions answered; risk is the share of errors among them.
- **Signal chosen by AURC on the calibration set: logistic regression** over the top reranker
  score, the top1−top2 margin and the dense/BM25 top-10 overlap. AURC (lower is better): logistic
  0.345 (5-fold cross-validated), reranker 0.360, margin 0.366, agreement 0.372 (in-sample). The
  gaps are small. The reranker only scores the 5 sources; it never reorders them. The regression
  is fitted with `scipy.optimize`, so there is no new dependency.
- **The 10% target risk was not reached.** The rule is the widest coverage with calibration risk
  at most 0.10. The logistic signal has no such threshold, so by the rule written beforehand the
  gate uses its lowest-risk point: threshold 0.556, coverage 0.10, risk 0.111. Signal and threshold
  were frozen in `configs/arxiv/gate.yaml` before the test split was run.
- **Result: the gate as calibrated is not useful.** Test split, 241 questions (6 flagged apart):

  | System | Coverage | Risk | False abstention |
  |---|---|---|---|
  | local model alone | 0.739 | 0.079 | 0.145 |
  | Gemini alone | 0.718 | 0.052 | 0.145 |
  | gate, then either model | 0.062 | 0.000 (15 answers) | 0.925 |

  False abstention counts every refused answerable question, also those whose gold paper was not
  among the 5 sources, where refusing is right. All 29 refusals of each model are of that kind; with
  the gold paper present (164 questions) both answer every time.

  Both models already stay under 10% risk with their own "Not enough evidence" reply. The gate
  removes the remaining errors only by refusing 92.5% of the answerable questions.
- **Likely cause:** 44% of the calibration questions are unanswerable (80 of 180)
  against 17% of the test questions (41 of 241), so the threshold is far too strict for the test
  mix. Traps add to it: their source paper is in the index, so retrieval looks confident on them.
  The frozen gate was not retuned after the test run; the next entry is a separate, exploratory check.
- **The gate is off by default in `/ask` (owner's choice, 2026-12-24).** The server still loads
  `gate.yaml`, but a request has to send `"gate": true`. With the gate on by default, a live check
  refused "How does retrieval augmented generation reduce hallucination?", which the model answers
  with citations. A request for a gate that cannot run is a 422.
- **Exploratory (2026-12-24, designed after the test result was known): the threshold with the
  calibration set reweighted to the test mix** (`scripts/gate_reweight.py`,
  `results/arxiv/gate/exploratory_reweight.json`). Only the threshold changes, from 0.556 to 0.434;
  the rule now meets its target on the weighted calibration set (coverage 0.63, risk 0.097). On test:

  | System | Coverage | Risk | False abstention |
  |---|---|---|---|
  | local model alone | 0.739 | 0.079 | 0.145 |
  | reweighted gate, then local model | 0.598 | 0.035 | 0.290 |
  | Gemini alone | 0.718 | 0.052 | 0.145 |
  | reweighted gate, then Gemini | 0.593 | 0.028 | 0.290 |

  This fits the mismatch explanation: with the right mix the gate answers 60% of the questions, not
  6%. It is still a trade, not a win: about half the risk for twice the false abstentions. It uses
  the test set's type counts, so it needs a new test set before it can be claimed. `gate.yaml` stays
  as frozen.
- **Confirmed on new questions (2026-12-24): the reweighted gate removes wrong answers better than
  chance, at a real price** (`scripts/confirm_gate.py`, EVAL_PROTOCOL section 7, run once on 290
  questions). The local model alone gives 217 answers, 24 of them wrong. The gate takes away 43, and
  12 of those are wrong where a random pick would hold 4.8 (exact test, p = 0.0004; at most 0.0012
  after Holm). Risk falls from 0.111 to 0.069 and coverage from 0.75 to 0.60. The other 31 removed
  answers were fine: 17% of the questions whose paper was found are refused, against 1% without the
  gate. So it is an option for a reader who prefers silence to a wrong answer, not a better default.
  It still cannot see trap questions (0.79 refused with and without it).
- **Variance at concurrency 8 (local model, 3 runs, temperature 0, 247 questions):** the answer
  text differs between runs on 35.2% of the questions, the cited set on 4.9%, the abstain decision
  on 0.8%. Wording is not reproducible; the decision to answer nearly is.
- **At concurrency 1 the 3 runs are identical (2026-12-24):** 0 of 247 answers differ in text, cited
  set or abstain decision. Compared run by run, concurrency 1 and 8 differ in text on 31.0% of the
  questions, in the cited set on 4.5% and in the abstain decision on 0.7%. So on this setup the
  variation comes with concurrent requests, not with repetition: temperature 0 is reproducible here
  only when requests are sent one at a time.
- **Gemini repeats (2026-12-24): 3 runs at concurrency 1 on the paid tier, all identical.** 0 of 247
  answers differ in text, cited set or abstain decision. Against the M3 answers of 2026-12-19 (free
  tier) the same prompts give a different text on 90 of 247 questions (36.4%), a different cited set
  on 6 and a different abstain decision on 1. The day and the API tier both changed, so the cause is
  not known. Repeats made minutes apart therefore understate how much a hosted model can change over
  time. Cost: about 21 TL of the owner's 200 TL cap.

## M5 — Docker (2026-12-24)

- **The API image holds code and configs; data, caches and models are mounted.** It runs as a
  non-root user on CPU torch and is 2.4 GB. `.dockerignore` lets in only what the Dockerfile copies,
  so `.env` cannot end up in the image.
- **Serving never writes to Qdrant.** Before this, `ragscope serve` with a different corpus under the
  same collection name deleted the collection and uploaded its own. It now stops and says to run
  `ragscope index`.
- **The container loads only the configured dense model** (`--no-all-models`), because five models on
  a CPU cost memory and a cross-encoder there takes seconds per query.
- **Checked on the 200k-paper corpus:** search and `/ask` (Gemini) answer; with Qdrant stopped,
  `/health` and hybrid search return 503 while BM25 search keeps working; after Qdrant restarts the
  API recovers without a restart; a killed API process is restarted by Docker.

## M5 — Search agent (2026-12-24)

- **What it is.** A LangGraph loop in which the local 4B model calls `search`, `rerank`,
  `check_evidence` and `finish`, at most 3 searches and 6 steps. It starts only when the model abstains
  after the first search, and it only collects papers: one cross-encoder score against the original
  question picks the final 5, and the frozen `m3-v1` prompt writes the answer. vLLM 0.35.0 needs
  `--enable-auto-tool-choice --tool-call-parser qwen3_coder`; plain answers are unchanged by it (12 of
  12 identical).
- **First version broken by my own strictness.** The model passed the question to `check_evidence`,
  which takes no arguments; that counted as an error and ended 58 of 70 runs. Extra arguments are now
  ignored, and a tool is offered only while it can still help. On the same questions bad calls fell
  from 120 to 0.
- **Result on 297 new questions, run once:** the right paper is cited for 0.883 of the answerable
  questions with one search, 0.895 when the same three searches run without an LLM, and 0.904 with the
  agent. Agent against no-LLM retry: +0.008 [-0.008, +0.025], 3 wins, 1 loss, p = 0.62. **No
  difference shown**, as written down before the run: only 15 of 239 answerable questions reach the
  agent at all.
- **Why there is so little left to win.** Moving the dense weight from 0.7 to 0.5 found more papers
  (+18 of 239) than either kind of retry (+5 and +3). For 9 of the 15 questions the agent never finds
  the paper; most of these name nothing to search for ("the proposed method", "three categories").
- **Price.** Both retries answer more of the unindexed questions they should refuse (abstention 0.69
  against 0.75), and the agent adds a median of 6.2 s of model time where it runs.
- **Kept as an option** (`"agent": true` in `/ask`), off by default. Faithfulness of the agent's answers
  was not judged.
- **The server asks the local model to cite in every sentence (`cite-check`, 2026-12-25).** On 200
  questions used before, by a rule written before the check (`scripts/judge_prompts.py`, LLM judge):
  faithfulness 0.952 against 0.756 with `m3-v1`, +0.195 [+0.158, +0.234]. The gain is citations, not
  better facts: claims that cite a source are supported equally often (0.994 and 0.990), but only 34
  of 818 claims have no citation, against 233 of 870. The test on new questions
  confirmed it (entry of 2026-12-27 below). The evals already reported keep `m3-v1`, and so does Gemini,
  which was not tried with the new prompt. One side effect: the model answers some trap questions with a correction instead
  of the fixed refusal, so the abstention rate understates it there.
- **A second claim checker that is not Gemma confirms the comparisons (2026-12-26).** Gemma writes the
  questions and judges the claims, so MiniCheck (MIT, 0.8B, chosen by an exam with planted errors; it failed the first one as written and passed a second with one part dropped) judged the same stored claims again
  (`scripts/second_checker.py`). The differences between systems do not depend on the judge: Gemini
  against the local model +0.224 with Gemma and +0.225 with MiniCheck; the citation prompt against the
  first one +0.195 and +0.197 (used questions). The levels do: MiniCheck is stricter and puts Gemini at 0.879 instead of
  0.954 and the citation prompt at 0.893 instead of 0.952. In the exam it rejected 7% of claims that
  Gemma had accepted, so part of that gap may be its own false alarms; the truth is probably in between.
  Kappa stays low (0.06 to 0.19) because both accept about nine claims in ten or more.
- **Filtered searches scan exactly (2026-12-26).** Topic and date filters were compared with a full scan by
  hand on the 200K papers. Through the HNSW index the dense search missed 25% of the true top 10 among the
  52K cs.CL papers and 40% within one week. With payload indexes and an exact scan it finds all of them
  (0.995 for the week), at about 0.13 s per hybrid search. No paper outside a filter was ever returned. Search quality with a
  filter was not measured on questions.
- **Failure drill on the running server (2026-12-26).** With Qdrant stopped, dense and hybrid search and
  `/ask` give a 503 that says so, `/health` is 503 and BM25 search keeps working; after a restart of
  Qdrant the server was healthy in 2 s without being restarted. A model server that answers with an
  error, drops the connection or sends HTML gives a 503, and the next question works. Load, hybrid search
  on the laptop GPU: 17.5 searches/s for one user (p95 0.08 s), 30 for 8 users (0.30 s) and 29 for 32
  users (1.15 s). One search runs at a time, so more users only wait longer; no request failed.
- **The sentence behind a citation is chosen by shared words (2026-12-26).** On 114 claims of used questions
  the marked sentence supports the claim, by the Gemma judge, for 0.763 with the dense model and 0.798
  with shared words. The rule written before the run replaces the dense model unless it is at least as good.
  The two verdicts differ for only 8 claims (6 against 2, p = 0.29), so shared words are not shown to be
  better; they are simpler, need no model and do not hold up other searches. The minimum of 0.3 was chosen on
  the same claims and no accuracy is claimed for it.
- **SPECTER3 can be chosen, `bge-base` stays the default (2026-12-26).** On the 211 LitSearch questions that
  researchers wrote, asked once after a choice on other questions, the hybrid with SPECTER3 has recall@5 0.815
  against 0.725 with `bge-base`: +0.090 [+0.043, +0.137], p = 0.0008. On 378 used arXiv questions it is 0.931
  against 0.910 (not significant), and no BEIR dev set loses. Two limits: these 211 questions had been used before for
  other models, though never for SPECTER3; and SPECTER3 may have seen some of these papers in training. The
  default stays because the answers were measured with `bge-base`, a rule written before the result. To use it:
  `ragscope index -c configs/arxiv/optional/specter3.yaml` (about 80 minutes to encode), then
  `ragscope serve -c configs/arxiv/serve.yaml --no-all-models --also allenai/specter3-base`.
- **The server keeps Qdrant's default HNSW search without a filter (2026-12-26).** Exact search finds no more right
  papers for the hybrid (0.910 both ways on 378 used questions) and takes twice as long (87 ms against 44 ms at the
  95th percentile). Dense search alone does lose 2 points; BM25 makes up for it
  (`scripts/search_modes.py`, `docs/EVAL_PROTOCOL.md` section 10).
- **The page works while Qdrant is down (2026-12-26).** Its first request was `/health`, and the 503 stopped
  everything else, the stored examples too. Each part now loads on its own and the page says what is down.
- **The public demo needs no Qdrant (2026-12-26).** Its first plan was `bge-small` with RRF and a free Qdrant Cloud
  cluster. That search found the right paper for 0.854 of 439 used questions, against 0.907 with the server's
  default and 0.884 with BM25 alone, so it failed the limit set before. And a free cluster is suspended after one week
  without use, which a portfolio demo will see. Now the container holds the vectors of `bge-base` and multiplies
  them with numpy (`vector_store: memory`): the default search of the project, 129 ms at the 95th percentile on one
  CPU, 2.5 GiB of memory at most (`docs/DEMO.md`). Qdrant stays the store of the normal server: it scales and does not
  need the vectors in the memory of the API.
- **The tuned retriever is not used (2026-12-26).** On 997 new questions written by Gemma it finds the right paper
  for 0.942 instead of 0.929 (+0.013 [+0.004, +0.023], p = 0.0105), but it shows no gain on questions written by
  researchers, which the rule asked for. That condition was written before this test, but when the LitSearch
  result was already known; the first rule only asked for no loss there, which holds. Numbers: `docs/EVAL_PROTOCOL.md`, section 8.
- **What a review of the whole code changed (2026-12-26).** An API key with a line break was printed in an error; a
  broken reply of Gemini was asked for again without being counted; an error of the agent lost the first answer;
  `/ask` called the LLM without a single paper; the time of a filter was missing from the timings. All fixed, each
  with a test. No measured number changed.
- **`cite-check` stays the server's prompt after the test on new questions (2026-12-27).** Run once, by the rule written
  before: faithfulness 0.955 against 0.758 with `m3-v1` on 232 new questions, +0.197 [+0.161, +0.235],
  Holm-adjusted p = 0.0002, with citation recall and the refusal of unindexed questions unchanged. MiniCheck, a judge
  that is not Gemma, gives +0.207. As on the used questions, the gain is citations, not better facts (0.988 and
  0.991 of the claims with a citation are supported). The price is on trap questions: `m3-v1`
  refuses 28 of 39 and says why in 26 of them, `cite-check` refuses 15 and gives no reason in 10. Probable cause: the
  prompt says "reply exactly". Not changed, because the measured numbers would then describe another prompt. Numbers: `docs/EVAL_PROTOCOL.md`, section 8.
- **Planned and done differently, or not done (2026-12-27).** Questions that need two papers were planned for the agent
  and not done: every test question has one right paper. Prompts are versioned constants in the code, not files in
  `prompts/`. The agent calls its tools in the process, not over MCP. Rewriting and the agent were run once, not three
  times. CI was meant to stay under 2 minutes; its tests take about 7 and the search check about 13.
- **Reranker stays optional, although it helped on used arXiv questions (2026-12-27, exploratory).** `bge-reranker-base` puts the right paper in
  the top 5 for 0.937 instead of 0.910 (+0.026 [+0.005, +0.048], Holm-adjusted p = 0.061), against its result on BEIR. The
  questions were used before, the rule said that no default changes, and the answers were measured without it. On the 211
  LitSearch questions by researchers no difference is shown (0.725 both ways, [-0.057, +0.057]). The same
  day's check on LitSearch shows no difference between the dense weights 0.5 and 0.7 on questions by researchers
  (+0.019 [-0.014, +0.052]). Numbers: `docs/EVAL_PROTOCOL.md`, section 12.
- **Retrieval was compared with no retrieval at last (2026-12-27, exploratory).** Until then every number said whether an answer matched its
  sources, none whether it was right. On 240 used questions the local model is right for 0.808 with the papers and 0.067
  without. The judge had to pass a check with planted errors first. Numbers and limits: `docs/EVAL_PROTOCOL.md`, section 11.
- **BM25 reads LaTeX names as they are typed (2026-12-27).** "C3LLM" did not find C$^3$LLM, and "Rényi" found nothing. For titles that start
  with such a name the paper is now in the first 5 for 0.917 instead of 0.482, with no change on the other questions. An old BM25
  index is built again on the next start. Rule and numbers: `docs/EVAL_PROTOCOL.md`, section 13.
- **The agent rarely gets its third search (2026-12-27).** A round is a search, a rerank and a check, and its limit is 6 steps: 34 of 54
  runs stopped there. In only 1 of the affected answerable questions was the paper still missing, so the result stands.
- **M6 round 1 exploratory model and prompt comparison (2026-12-27).** Run on `prompt_final.json`'s 318 questions and frozen 5 sources
  without a judge (`docs/EVAL_PROTOCOL.md`, section 14; Holm family `m = 3`: arms 2, 3, 4). Adding `_SCOPE` to the local 4B model
  (`cite-check-scope`) did not clear the bar (`28/222` vs `30/222`, Holm `p = 0.631`). `gemini-3.5-flash-lite` (`m3-v1`, model + prompt
  comparison) cut other-paper citations to `11/222` (Holm `p = 0.0003`) but failed the uncited-sentence guardrail (`0.095` macro vs
  `0.027`). `qwen3.5:9b` (`cite-check`, Ollama Windows, `OLLAMA_CONTEXT_LENGTH=4096`, `OLLAMA_VULKAN=0`, `100% GPU`, CUDA) passed all
  round 1 eligibility rules (`18/222`, Holm `p = 0.0056`, `only_gold` `199/222`, uncited `0.003` macro, unindexed `31/31`, 5 unnecessary
  abstentions). Defaults (`qwen3.5-4b-awq` + `cite-check`) stay unchanged: round 1 is exploratory, and `qwen3.5:9b` still cannot share
  8 GB VRAM with the server's preloaded retrieval models (`DECISIONS.md`, M3), so live serving on an 8 GB laptop would require CPU
  retrieval or >8 GB VRAM. Round 2 (unseen questions + calibrated judge) and optional Arm 5 wait for approval.
- **M6 post-hoc Arm 4b (`gemini-3.5-flash-lite` + `cite-rule`, 2026-12-27).** Because Arm 4's 94 uncited sentences under `m3-v1` were
  all formatting/placement artifacts (85 colon-ending headers/intros), Arm 4b ran the same model with `cite-rule` (175 free + 143 paid
  calls; `221,565` raw tokens added to the paid ledger) outside Round 1's frozen Holm family (`m = 3`). It kept `11/222` other-paper
  citations (`-0.086 [-0.122, -0.050]`, raw `p = 0.0001`), reached `207/222` `only_gold` (`1` unnecessary abstention, `3` uncited
  answers), `12/18` gold-missing, `29/31` unindexed, and dropped uncited sentences to `0.015` macro / `0.016` micro (`6/366`), passing
  all four guardrails. Defaults remain unchanged pending Round 2 or wrap-up approval.
- **M6 round 2 confirmatory comparison and Gemini prompt promotion (2026-12-28).** Tested Arm 4b (`gemini-3.5-flash-lite` +
  `cite-rule`, paid API) against Arm 1 (`qwen3.5-4b-awq` + `cite-check`, vLLM WSL2) on 240 unseen answerable questions
  (`usable[240:480]`, previously used for ranking only; `docs/EVAL_PROTOCOL.md`, section 15). The upgraded attribution-aware Gemma 4 31B
  judge passed its 220-item zero-leakage exam (`130/140` planted errors rejected incl. `38/40` `cross_paper_splice`, `80/80` right
  accepted). Primary correctness (`m = 1`, `n = 240`): `223/240 (0.929)` vs `214/240 (0.892)`, diff `+0.0375 [+0.0083, +0.0708]`,
  `p = 0.0399` (`12` vs `3` discordant pairs); both guardrails passed (`gold_cited_given_hit` `-0.004`, `uncited_macro` `-0.034`).
  Wrong answers dropped `17 -> 2` (`11 -> 0` when gold was retrieved), extra-paper citations dropped `32/225 (14.2%) -> 6/225 (2.7%)`,
  `only_gold` rose `191 -> 216`, `gold_missing` abstention rose `9/15 -> 12/15`, and cross-server median latency was `719 ms` vs
  `2,185 ms` (`p95`: `986` vs `4,373 ms`), with `3/225` unnecessary abstentions on Arm 4b (vs `0`). Sensitivity disclosed: binary
  primary scored missing-gold abstentions as `0` and included one `gold_missing` judge FP (`answerable-2609.26460`); on
  `gold_in_sources` (`n = 225`) it is `11` vs `3` (`p = 0.0558`, CI `> 0`), and under task-aligned scoring (`correct` on gold-in,
  `none` on gold-missing) Arm 4b wins `234/240 (0.975)` vs `223/240 (0.929)` (`p = 0.0144`, `14` vs `3`). Non-deciding same-family
  `gemini-3.8-flash` cross-check (`n = 60`, `53` LLM-judged, `63,744` tokens -> `333,990 / 394,000`): `84.9%` LLM-judged agreement
  with Gemma (`86.7%` overall); Arm 4b led `11` vs `5` on the `18` matched disagreements (and flipped `answerable-2609.26460` to
  `wrong`). **Decision:** keep local `qwen3.5-4b-awq` + `cite-check` as the zero-key local default, promote `GEMINI_VERSION =
  "cite-rule"` for `cfg.backend == "gemini"` in `src/ragscope/api/app.py`, keep `PROMPT_VERSION = "m3-v1"` frozen for historical
  evals, and refresh `src/ragscope/api/static/examples.json`.
