# M2 — Demo corpus: design

Date: 2026-12-14. Branch: `m2-demo-corpus` (from `main` at 96c5fe7).

## Intent

Build the corpus that the demo and milestones M3–M5 run on: about 200k recent arXiv papers in
cs.CL, cs.LG, cs.AI and cs.IR. Index them with BM25 and all three dense models from M1. Serve a
`POST /search` endpoint that returns ranked papers with a full retrieval trace: each stage's
candidates and scores, and how fusion and reranking changed the order. Report indexing time and
per-stage query latency with real numbers. The demo has to be good enough to show live in an
interview, and Serdar must be able to explain every part.

## Goals

- `ragscope ingest --dataset arxiv` streams the Kaggle zip, filters and selects 200,000 papers, and
  writes a processed corpus plus an ingest record.
- `ragscope index -c configs/arxiv/<config>.yaml` builds the BM25 index and the Qdrant collection
  for one dense model, with metadata payloads. All three dense models are indexed:
  `BAAI/bge-small-en-v1.5`, `BAAI/bge-base-en-v1.5`, `intfloat/e5-base-v2`.
- `POST /search`, `GET /health` and `GET /config` via FastAPI. `ragscope serve` starts the server.
- Latency eval for the arXiv configs, written to `results/arxiv/` and rendered into
  `docs/RESULTS.md` by `scripts/make_report.py`.
- Tests that run on CPU in CI without downloads, Qdrant or a GPU.
- DECISIONS.md, README status and reproduce steps, and the Turkish M2 section of OGRENME_NOTLARI.md.

## Non-goals (later milestones)

- Query rewriting, generation, `/ask`, the evidence gate, agent mode (M3–M5).
- Web UI and the API in Docker Compose (M5).
- Retrieval quality metrics on arXiv. There are no relevance judgments; the answer eval set comes
  in M3. M2 reports only time and latency for arXiv.
- Throughput or concurrent-load testing. Latency is one query at a time, as in M1.

## Anti-goals

- Any number in docs that did not come from a file in `results/`.
- Changing M1 behaviour. After the pipeline refactor, re-running one M1 dev config must reproduce
  its metrics exactly.
- Extracting the 5.8 GB JSON to disk. The zip is read as a stream.

## Constraints

- RTX 4060 Laptop, 8 GB VRAM. fp16 for encoders and rerankers.
- Ask Serdar before any GPU job over about 20 minutes, with an estimate first. Encoding 200k
  abstracts with three models is estimated at 20–35 minutes in total (not measured). Before the full
  run, time each model on a 5,000-doc sample, extrapolate, and ask.
- New dependencies, approved on 2026-12-14: `fastapi` and `uvicorn` (runtime), `httpx` (dev, for
  FastAPI's `TestClient`). Pin exact versions like the rest of `pyproject.toml`.

## Approaches considered

1. **One preloaded component pool, per-request toggles (chosen).** At server start, load the BM25
   index, all three encoders and both rerankers once (about 1.1 GB VRAM in fp16). Each request
   states its retriever, dense model, fusion and reranker, and runs only those components. Every
   toggle works on every request, with no reload and no first-request spike in latency.
2. **One `Pipeline` per config file; the server picks among fixed configs.** Simpler, but it limits
   the toggles to precomputed combinations, which conflicts with the brief's "toggles for each
   component".
3. **A separate service per retriever.** More moving parts than a laptop demo needs.

## Design

### Data: `src/ragscope/data/arxiv.py`

- Source: `data/raw/archive.zip` (Kaggle `Cornell-University/arxiv` v316; SHA-256 already in
  DECISIONS.md). The CLI accepts `--source` to point elsewhere.
- Filter: keep a paper if **any** of its listed categories is cs.CL, cs.LG, cs.AI or cs.IR (511,787
  of 3,294,281 in v316, measured on 2026-12-14).
- Recency: the v1 `created` date from `versions[0]`, not `update_date`, so an old paper that was
  revised recently does not count as new. Sort by that date, newest first; break ties by arXiv id.
  Keep the first 200,000. In v316 that covers roughly spring 2025 to the snapshot date.
- Memory: avoid holding all 511k full records. A first pass that keeps only (date, id) to pick the
  200k, then a second pass that writes them out, is fine (a pass takes about 1 minute).
- Document text: title and abstract with whitespace collapsed (the raw fields contain line breaks
  and leading spaces). LaTeX is left as is.
- Processed output, gitignored: `data/processed/arxiv/corpus.jsonl`, one paper per line with
  `id`, `title`, `abstract`, `authors` (the raw string), `date` (ISO v1 date), `categories` (list) and
  `url` (`https://arxiv.org/abs/<id>`).
- Latency queries: 200 titles sampled with seed 42 from matching papers that were **not** selected
  (older than the cutoff), so no query is the title of an indexed paper. Written to
  `data/processed/arxiv/latency_queries.jsonl`.
- Ingest record: `results/arxiv/ingest.json` with the zip SHA-256, papers scanned, matched and kept,
  the selected date range, the latency-query count and seed, wall time and the environment.
- Loader: `dataset: arxiv` in a config loads the processed corpus as a `Dataset`. `Doc.text` is the
  abstract. The queries are the latency queries; qrels are empty. Metadata (authors, date,
  categories, URL) is available alongside for payloads and API responses.

### Index

- BM25: same tokenizer and settings as M1. Building it for 200k docs happens on every pipeline
  start unless cached; cache it on disk under `cache/` using bm25s's own save/load, and report the
  build time.
- Dense: `encode_corpus_cached` as in M1 (`.npy` per model). Collections `arxiv__<model slug>`, one
  per model, as in M1. Payloads carry `doc_id` plus the metadata fields above. The BEIR collections
  keep their `doc_id`-only payloads.
- `index_seconds` records BM25 build, corpus encode and Qdrant upload, as in M1.

### Configs: `configs/arxiv/`

A base config plus one file per measured configuration, mirroring the M1 test set: `bm25`,
`dense_bge-small`, `dense_bge-base`, `dense_e5-base`, `hybrid_rrf`, `hybrid_weighted`,
`hybrid_rrf_rerank_bge-reranker-base`, `hybrid_rrf_rerank_minilm-l6`. There is no arXiv dev set to
tune on, so the hybrid dense model is `bge-base-en-v1.5` and the weighted-fusion dense weight is 0.7,
both carried over from M1 (bge-base won dev on SciFact and NFCorpus, the scientific datasets; 0.7
won on all three). This transfer is a decision to record in DECISIONS.md. A `serve.yaml` sets the
server defaults: hybrid weighted, bge-base, w=0.7, no reranker (reranking hurt in M1), k=10.

### Pipeline and trace

- The pipeline gains a way to return a trace for one query: the ranked list (doc id, score, rank)
  after each stage that ran (`bm25`, `dense`, `fused`, `reranked`), and, when reranking ran, each
  returned doc's rank before and after it. The depth of each stage list is a parameter.
- Components (BM25 index, encoders, Qdrant indexes, rerankers) are loaded once and shared. A search
  takes its retrieval and rerank settings per call, so the server can honour per-request toggles,
  while `Pipeline(cfg, dataset).search(query)` keeps working for the eval runner.
- M1 check: re-run one M1 dev config (for example `configs/ablations/scifact/dev/dense_bge-base.yaml`)
  and confirm identical metrics.

### API: `src/ragscope/api/`

- `POST /search` request: `query` (required, non-empty); `retriever` (`bm25` | `dense` | `hybrid`);
  `dense_model` (one of the three); `fusion` (`rrf` | `weighted`); `rrf_k`; `dense_weight` (0–1);
  `rerank_model` (null or one of the two); `rerank_top_n`; `rewrite` (only `none` until M3; any
  other value returns 422 with a message naming M3); `k` (default 10, max 100). Defaults come from
  `serve.yaml`.
- `POST /search` response: `results` (rank, doc id, score, title, abstract, authors, date,
  categories, url); `trace` (per-stage lists and rerank moves); `timings_ms` per stage and total;
  `settings` (the resolved settings that ran).
- `GET /health`: Qdrant reachable, corpus size, which models are loaded. `GET /config`: the
  server defaults and the allowed values for each toggle.
- `ragscope serve -c configs/arxiv/serve.yaml [--host] [--port]` runs uvicorn. All components load
  at startup.

### Latency eval

- The eval runner handles a dataset without qrels: it runs the same warm-up and per-query loop,
  writes `latency_ms` (p50/p95 per stage), `index_seconds`, the environment and the query count,
  and no metrics. Output: `results/arxiv/<config>.json`.
- `make_report.py` adds an arXiv section to RESULTS.md: corpus stats from `ingest.json`, indexing
  time per stage and model, and the per-stage latency table for the eight configs. The README status
  line and reproduce steps are updated. The README headline table stays BEIR-only.

### Tests (CPU, no downloads)

- Ingest on a tiny zip built inside the test: the category filter (any listed category), newest-first
  by v1 date with the id tie-break, the cutoff count, whitespace cleanup, latency queries drawn only
  from unselected papers, and determinism under the seed.
- Trace: on the existing tiny fixture with BM25, the stage lists and the rerank before/after
  bookkeeping (reranker stubbed).
- API via `TestClient` on a BM25-only server over a fixture: response shape, `k` limit, an empty
  query rejected, and `rewrite != "none"` returning 422.
- Runner: a dataset without qrels yields latency and no metrics.
- Qdrant- and GPU-dependent tests keep their existing markers.

## Left to the builder

- Module and function names, the shape of the shared-component object, and how the trace is
  represented internally.
- The stage-list depth default in the API response (suggest the top 20 per stage).
- How bm25s persists its index (check the library docs for the pinned version).
- Wording of the RESULTS.md arXiv section.

## Done when

- `uv run pytest` and `ruff` pass, and CI is green.
- The processed corpus has exactly 200,000 papers, and `results/arxiv/ingest.json` exists.
- Three Qdrant collections hold 200,000 points each, with metadata payloads.
- `results/arxiv/` has a latency file for each of the eight configs, rendered in RESULTS.md.
- The server answers `/search` with every toggle combination listed in `/config`, checked by hand on
  a few real queries; the output of those checks is shown to Serdar.
- The re-run M1 dev config reproduces its metrics exactly.
- DECISIONS.md, README, OGRENME_NOTLARI.md (Turkish M2 section) are updated, followed by a Turkish
  milestone summary.
