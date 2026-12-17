# M2 — Demo corpus Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ingest 200k recent arXiv cs.CL/LG/AI/IR papers, index them with BM25 and three dense
models, serve `POST /search` with a full retrieval trace, and report indexing time and latency.

**Architecture:** A streaming two-pass ingest writes a processed JSONL corpus. The existing `Pipeline`
learns to (a) preload every component and (b) run one query with per-call settings, returning a
trace; the M1 `search()` stays a thin wrapper so M1 results do not change. A FastAPI app wraps one
preloaded `Pipeline`. The M1 runner and report script gain a no-qrels (latency-only) path.

**Tech Stack:** Python 3.11, bm25s, sentence-transformers, Qdrant, FastAPI + uvicorn, pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-14-m2-demo-corpus-design.md`

## Global Constraints

- Python `>=3.11,<3.12`; every dependency pinned with `==` in `pyproject.toml`; `uv.lock` committed.
- New dependencies allowed: `fastapi`, `uvicorn` (runtime), `httpx` (dev group). No others.
- Categories: `cs.CL`, `cs.LG`, `cs.AI`, `cs.IR` (any listed category matches). Keep 200,000 papers.
- Recency = `versions[0]["created"]` (v1 date), newest first, ties broken by arXiv id ascending.
- Latency queries: 200 titles, `random.Random(42)`, drawn only from matching papers NOT kept.
- Dense models: `BAAI/bge-small-en-v1.5`, `BAAI/bge-base-en-v1.5`, `intfloat/e5-base-v2`.
  Rerankers: `BAAI/bge-reranker-base`, `cross-encoder/ms-marco-MiniLM-L6-v2`.
- arXiv hybrid: `bge-base-en-v1.5`, weighted dense weight 0.7 (transferred from M1, no arXiv tuning).
- Server defaults: hybrid, weighted, bge-base, w=0.7, no reranker, k=10. API `k` max 100.
- Never extract the zip. Never write a number into docs that is not in `results/`.
- Ask Serdar before any GPU job over ~20 min, with a measured estimate first.
- Tests never skip (a skip fails, see `tests/conftest.py`); locally run the full `uv run pytest`
  with Qdrant up (start Docker Desktop if needed). CI runs `pytest -m "not gpu and not models"`
  with a Qdrant service container; new tests must pass there (no GPU, no model downloads).
  (Updated 2026-12-15 after the Task 1–5 audit.)
- Commit messages: no Claude/AI attribution lines (project rule).
- `ruff check .` and `ruff format --check .` pass before each commit.

## Review Focus

1. Request names a dense model or reranker the server did not load (or asks for `dense` on a
   BM25-only server) → 422 with a message naming the allowed values, never a 500.
2. Query whose terms are all stopwords or unknown under `hybrid` → BM25 stage is empty; response is
   200 with whatever dense found (or empty), trace shows an empty `bm25` list.
3. `trace_depth=0` or `k` larger than the candidate count → no stage lists / fewer results, no error.
4. Old-style arXiv ids (`cs/0101001`), abstracts with leading spaces and line breaks, equal v1 dates
   → correct URL, collapsed whitespace, id tie-break.
5. Corpus changes after a BM25 cache was written (ids differ) → cache ignored and rebuilt.

---

## File map

- Create `src/ragscope/data/arxiv.py` — ingest (two streaming passes over the zip) and loader.
- Modify `src/ragscope/data/dataset.py` — `Dataset.meta`.
- Modify `src/ragscope/data/beir.py` — `load_dataset("arxiv", ...)` branch.
- Modify `src/ragscope/retrieve/bm25.py` — on-disk cache.
- Modify `src/ragscope/retrieve/dense.py` — metadata payloads; `DENSE_MODELS`.
- Modify `src/ragscope/rerank/cross_encoder.py` — `RERANK_MODELS`.
- Modify `src/ragscope/config.py` — `retrieval.bm25_cache`.
- Modify `src/ragscope/pipeline.py` — preload, per-call settings, trace.
- Modify `src/ragscope/eval/runner.py`, `src/ragscope/cli.py` — latency-only runs, ingest arxiv, serve.
- Create `src/ragscope/api/app.py` — FastAPI app factory.
- Create `configs/arxiv/*.yaml` — base, 8 eval configs, `serve.yaml`.
- Modify `scripts/make_report.py` — arXiv section.
- Tests: `tests/test_arxiv.py`, `tests/test_trace.py`, `tests/test_api.py`; extend
  `tests/test_retrievers.py`, `tests/test_cli.py`, `tests/test_config.py`.
- Docs: `docs/DECISIONS.md`, `README.md`, `docs/OGRENME_NOTLARI.md`, `docs/RESULTS_NOTES.md`.

---

### Task 1: arXiv ingest and loader

**Files:**
- Create: `src/ragscope/data/arxiv.py`
- Modify: `src/ragscope/data/dataset.py`, `src/ragscope/data/beir.py`, `src/ragscope/cli.py`
- Test: `tests/test_arxiv.py`

**Interfaces:**
- Produces:
  - `CATEGORIES: frozenset[str]`, `ARXIV_DIR = Path("data/processed/arxiv")`
  - `clean(text: str) -> str` — collapse all whitespace runs to one space, strip.
  - `v1_date(record: dict) -> datetime` — `email.utils.parsedate_to_datetime(record["versions"][0]["created"])`.
  - `to_paper(record: dict) -> dict` with keys `id, title, abstract, authors, date, categories, url`
    (`date` ISO `YYYY-MM-DD`, `categories` list, `url` `https://arxiv.org/abs/<id>`).
  - `ingest_arxiv(zip_path: Path, out_dir: Path, n_keep: int = 200_000, n_queries: int = 200, seed: int = 42) -> dict`
    writes `out_dir/corpus.jsonl` (newest first) and `out_dir/latency_queries.jsonl`
    (`{"_id": "lq000", "text": <clean title>}` …), returns stats: `n_scanned, n_matched, n_kept,
    date_min, date_max, n_queries, seed, seconds`.
  - `load_arxiv(processed_dir: Path) -> Dataset` — `Doc(id, title, abstract)`, queries from
    `latency_queries.jsonl`, `qrels={}`, `meta={id: {authors, date, categories, url}}`.
  - `Dataset.meta: dict[str, dict] = field(default_factory=dict)` (new last field in `dataset.py`).
  - `load_dataset("arxiv", split)` → `load_arxiv(ARXIV_DIR)` (split ignored); `dataset_name("arxiv") == "arxiv"`.
  - CLI: `ragscope ingest --dataset arxiv [--source data/raw/archive.zip] [--results-dir results]`
    writes `<results-dir>/arxiv/ingest.json` = stats + `zip_sha256` + `source` + `environment`
    (reuse `runner._environment`).

- [ ] **Step 1: Write the failing tests** in `tests/test_arxiv.py`. Helper `_zip(tmp_path, records)`
  writes a zip with one member `arxiv-metadata-oai-snapshot.json` (one JSON record per line). Records
  (helper `_rec(id, cats, created, title="T <id>", abstract="  line one\n  line two\n")`):
  `a` cs.CL 2026-03-01; `b` "math.CO cs.LG" 2026-02-01 (non-primary match); `c` hep-ph 2026-05-01
  (no match); `d` cs.IR 2026-02-01 (same date as `b`); `cs/0101001` cs.AI 2001-01-01;
  `e` cs.AI 2020-01-01; `f` cs.LG 2019-01-01.

```python
def test_ingest_selects_newest_matching(tmp_path):
    stats = ingest_arxiv(_zip(tmp_path, RECORDS), tmp_path / "out", n_keep=3, n_queries=2, seed=42)
    papers = [json.loads(l) for l in (tmp_path / "out" / "corpus.jsonl").open(encoding="utf-8")]
    assert [p["id"] for p in papers] == ["a", "b", "d"]  # newest first, b<d by id on equal date
    assert stats["n_scanned"] == 7 and stats["n_matched"] == 6 and stats["n_kept"] == 3
    assert papers[0]["abstract"] == "line one line two"
    assert papers[1]["categories"] == ["math.CO", "cs.LG"]
    assert papers[0]["url"] == "https://arxiv.org/abs/a" and papers[0]["date"] == "2026-03-01"


def test_latency_queries_only_from_unselected(tmp_path):
    ingest_arxiv(_zip(tmp_path, RECORDS), tmp_path / "out", n_keep=3, n_queries=2, seed=42)
    qs = [
        json.loads(l) for l in (tmp_path / "out" / "latency_queries.jsonl").open(encoding="utf-8")
    ]
    assert len(qs) == 2 and [q["_id"] for q in qs] == ["lq000", "lq001"]
    assert {q["text"] for q in qs} <= {"T cs/0101001", "T e", "T f"}


def test_ingest_deterministic(
    tmp_path,
): ...  # two runs into two dirs → identical bytes for both files


def test_old_style_id_url():
    assert to_paper(_rec("cs/0101001", "cs.AI", ...))["url"] == "https://arxiv.org/abs/cs/0101001"


def test_load_arxiv(tmp_path):
    ingest_arxiv(..., n_keep=3, n_queries=2)
    ds = load_arxiv(tmp_path / "out")
    assert list(ds.docs) == ["a", "b", "d"] and ds.qrels == {}
    assert ds.docs["a"].text == "line one line two" and ds.meta["b"]["date"] == "2026-02-01"
    assert len(ds.queries) == 2


def test_cli_ingest_writes_record(tmp_path):
    ...
    # invoke `ingest --dataset arxiv --source <zip> --results-dir <tmp>` with ARXIV_DIR monkeypatched
    # to tmp; assert ingest.json has zip_sha256 (64 hex chars) and n_kept
```

  `n_queries` larger than the unselected pool raises `ValueError`.
- [ ] **Step 2: Run** `uv run pytest tests/test_arxiv.py -v` → FAIL (`ModuleNotFoundError: ragscope.data.arxiv`).
- [ ] **Step 3: Implement.** Pass 1 streams the zip member line by line and keeps only
  `(v1_date, id)` for matching records and counts all lines; sort by `(-date, id)`, keep `n_keep`;
  sample query ids with `random.Random(seed).sample(sorted(unselected_ids), n_queries)`.
  Pass 2 streams again, collects kept papers and query titles, then writes both files in the
  sorted / sampled order (UTF-8, `ensure_ascii=False`, `newline="\n"`). Hash the zip in 1 MiB chunks
  in the CLI, not in `ingest_arxiv`. Keep the BEIR `ingest` behaviour for other dataset names.
- [ ] **Step 4: Run** `uv run pytest tests/test_arxiv.py tests/test_dataset.py -v` → PASS.
- [ ] **Step 5: Commit** `feat: arXiv ingest (two streaming passes over the zip) and loader`.

### Task 2: BM25 cache, Qdrant payloads, model lists, config flag

**Files:**
- Modify: `src/ragscope/retrieve/bm25.py`, `src/ragscope/retrieve/dense.py`,
  `src/ragscope/rerank/cross_encoder.py`, `src/ragscope/config.py`
- Test: `tests/test_retrievers.py`, `tests/test_config.py`, `tests/test_qdrant.py`

**Interfaces:**
- Produces:
  - `load_or_build_bm25(docs: dict[str, Doc], cache_dir: Path | None) -> tuple[BM25Retriever, float | None]`
    — seconds spent building, or `None` when loaded from `cache_dir` (holds bm25s files + `fingerprint`;
    since the audit fix the cache is keyed on `corpus_fingerprint`, not on `ids.json`).
    `cache_dir=None` always builds and never writes.
  - `BM25Retriever.__init__(docs)` unchanged; add a private constructor path used for loading
    (`bm25s.BM25.load(cache_dir)`, ids from `ids.json`); save with
    `model.save(cache_dir, show_progress=False)`.
  - `QdrantIndex.ensure(ids, vectors, payloads: list[dict] | None = None)` — point payload is
    `{"doc_id": id} | payloads[i]`; `None` keeps today's `{"doc_id": id}`.
  - `DENSE_MODELS = list(PREFIXES)` in `dense.py`;
    `RERANK_MODELS = ["BAAI/bge-reranker-base", "cross-encoder/ms-marco-MiniLM-L6-v2"]` in `cross_encoder.py`.
  - `RetrievalConfig.bm25_cache: bool = False`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_bm25_cache_roundtrip(tmp_path):
    docs = load_beir_dir(FIXTURE, name="tiny").docs
    r1, s1 = load_or_build_bm25(docs, tmp_path)
    r2, s2 = load_or_build_bm25(docs, tmp_path)
    assert s1 is not None and s2 is None
    assert r1.search("reciprocal rank fusion", 5) == r2.search("reciprocal rank fusion", 5)


def test_bm25_cache_rebuilt_when_corpus_changes(tmp_path):
    docs = load_beir_dir(FIXTURE, name="tiny").docs
    load_or_build_bm25(docs, tmp_path)
    fewer = dict(list(docs.items())[:5])
    r, s = load_or_build_bm25(fewer, tmp_path)
    assert s is not None and set(r.search("fusion", 30)) <= set(fewer)


def test_bm25_no_cache_dir_writes_nothing(
    tmp_path, monkeypatch
): ...  # cache_dir=None; tmp_path stays empty


def test_bm25_cache_flag_defaults_off():
    assert RetrievalConfig().bm25_cache is False
```

  In `tests/test_qdrant.py` (marker `qdrant`, skip when down): `ensure(..., payloads=[{"title": "x"}, ...])`
  then a search returns points whose payload has both `doc_id` and `title`.
- [ ] **Step 2: Run** `uv run pytest tests/test_retrievers.py tests/test_config.py -v` → FAIL on the new tests.
- [ ] **Step 3: Implement** per the Interfaces block. Before coding the load path, confirm with
  bm25s 0.3.17 that a loaded model + `bm25s.tokenize(..., return_ids=False)` gives the same scores
  as the built one (the roundtrip test checks it).
- [ ] **Step 4: Run** `uv run pytest -m "not gpu and not qdrant" -v` → PASS; with Qdrant up also
  `uv run pytest tests/test_qdrant.py -v` → PASS.
- [ ] **Step 5: Commit** `feat: BM25 on-disk cache, metadata payloads in Qdrant, model lists`.

### Task 3: Pipeline — preload, per-call settings, trace

**Files:**
- Modify: `src/ragscope/pipeline.py`
- Test: `tests/test_trace.py`

**Interfaces:**
- Consumes: Task 2 (`load_or_build_bm25`, `DENSE_MODELS`, `RERANK_MODELS`, `payloads=`), Task 1 (`Dataset.meta`).
- Produces:
  - `Pipeline(cfg: PipelineConfig, dataset: Dataset, *, preload_all: bool = False)`.
    Attributes: `bm25: BM25Retriever | None`, `encoders: dict[str, DenseEncoder]`,
    `indexes: dict[str, QdrantIndex]`, `rerankers: dict[str, CrossEncoderReranker]`, `docs`, `meta`,
    `index_seconds`. `preload_all=True` loads BM25, every `DENSE_MODELS` entry and every
    `RERANK_MODELS` entry; otherwise only what `cfg` uses (today's behaviour). BM25 uses
    `cfg.cache_dir / "bm25" / name` when `cfg.retrieval.bm25_cache`, else no cache.
    `index_seconds` keys: `bm25_index`, and per dense model `corpus_encode[<slug>]`,
    `qdrant_upload[<slug>]` when more than one model is loaded; single-model keys stay
    `corpus_encode` / `qdrant_upload` so M1 files keep their shape.
  - `@dataclass SearchResult: ranking: dict[str, float]; timings: dict[str, float];
    stages: dict[str, list[tuple[str, float]]]; rerank_moves: list[dict]`
    (`{"doc_id", "before", "after"}`, 1-based ranks, for each doc in the final top `k`).
  - `Pipeline.run(query: str, retrieval: RetrievalConfig, rerank: RerankConfig, k: int, trace_depth: int = 0) -> SearchResult`
    — `stages` keys present only for stages that ran: `bm25`, `dense`, `fused` (hybrid only),
    `reranked`; each list best first, cut to `trace_depth`; `trace_depth=0` → `stages == {}`.
    Raises `ValueError` naming the loaded options when a needed component is not loaded.
  - `Pipeline.search(query) -> tuple[dict[str, float], dict[str, float]]` unchanged signature;
    implemented as `run(query, cfg.retrieval, cfg.rerank, cfg.k)`. Timing keys and their order
    unchanged (`bm25, dense_encode, dense_search, fusion, rerank, total`).

- [ ] **Step 1: Write the failing tests** (fixture, BM25 only, CPU).

```python
class StubReranker:  # reverses the top_n
    def rerank(self, query, ranking, docs, top_n):
        top = list(ranking)[:top_n]
        return merge_reranked(ranking, top, [float(i) for i in range(len(top))])

def test_trace_stages_bm25(pipeline):
    res = pipeline.run("reciprocal rank fusion", BM25, NO_RERANK, k=5, trace_depth=3)
    assert set(res.stages) == {"bm25"} and len(res.stages["bm25"]) == 3
    assert res.stages["bm25"][0][0] == "d07" and list(res.ranking)[0] == "d07"

def test_trace_depth_zero_has_no_stages(pipeline): ...  # stages == {}, ranking still filled

def test_rerank_moves(pipeline):
    pipeline.rerankers["stub"] = StubReranker()
    res = pipeline.run("fusion", BM25, RerankConfig(model="stub", top_n=4), k=4, trace_depth=4)
    before = [d for d, _ in res.stages["bm25"]]
    assert [d for d, _ in res.stages["reranked"]] == before[::-1]
    assert res.rerank_moves[0] == {"doc_id": before[3], "before": 4, "after": 1}

def test_missing_component_raises(pipeline):
    with pytest.raises(ValueError, match="bge-base"):
        pipeline.run("x", RetrievalConfig(method="dense", dense_model="BAAI/bge-base-en-v1.5"), NO_RERANK, k=5)

def test_search_matches_run(pipeline): ...  # search(q) == (run(q, cfg...).ranking, same timing keys)

def test_stopword_query_hybrid_ok(...): ...  # stub dense component returning {}; run → empty bm25 stage, no error
```

- [ ] **Step 2: Run** `uv run pytest tests/test_trace.py -v` → FAIL.
- [ ] **Step 3: Implement.** Move the body of today's `search` into `run`, parameterised by the
  `retrieval`/`rerank` arguments and the component dicts; record each stage's ranking into `stages`
  only when `trace_depth > 0`. For `rerank_moves`, `before` = rank in the ranking that went into
  the reranker.
- [ ] **Step 4: Run** `uv run pytest -m "not gpu and not qdrant" -v` → PASS (includes existing
  `test_cli.py::test_eval_retrieval_writes_result`, which pins M1 behaviour on the fixture). With
  Qdrant up: `uv run pytest tests/test_pipeline_gpu.py -v` → PASS.
- [ ] **Step 5: M1 regression check.** Copy `results/scifact/dev/dense_bge-base.json` to the
  scratchpad, run `uv run ragscope eval-retrieval -c configs/ablations/scifact/dev/dense_bge-base.yaml`,
  and compare `metrics` and `per_query` with the copy → identical. Restore the original file with
  `git checkout -- results/scifact/dev/dense_bge-base.json` (only latency/commit fields differ).
- [ ] **Step 6: Commit** `refactor: pipeline runs per-call settings, can preload all models, returns a trace`.

### Task 4: Latency-only runs

**Files:**
- Modify: `src/ragscope/eval/runner.py`, `src/ragscope/cli.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: Task 3 `Pipeline`.
- Produces: `run_config(cfg)` on a dataset with `qrels == {}` writes the same JSON minus `metrics`
  and `per_query`; path unchanged: `results/<name>/<split>/<config>.json` (arXiv → `results/arxiv/test/`).
  `eval-retrieval` prints `latency total p50/p95` instead of metrics when `metrics` is absent.

- [ ] **Step 1: Write the failing test** `test_eval_without_qrels_records_latency_only(tmp_path)`:
  copy the fixture's `corpus.jsonl`/`queries.jsonl` into `tmp_path/noqrels`, write a header-only
  `qrels.tsv` (`query-id\tcorpus-id\tscore`), run `eval-retrieval` on a config pointing at it →
  exit 0; saved JSON has no `metrics`/`per_query`, `n_queries == 10`, `latency_ms` keys `{"bm25", "total"}`.
- [ ] **Step 2: Run** `uv run pytest tests/test_cli.py -v` → FAIL.
- [ ] **Step 3: Implement** the branch in `run_config` and the CLI print.
- [ ] **Step 4: Run** `uv run pytest -m "not gpu and not qdrant" -v` → PASS.
- [ ] **Step 5: Commit** `feat: latency-only runs for corpora without relevance judgments`.

### Task 5: arXiv configs

**Files:**
- Create: `configs/arxiv/base.yaml`, `bm25.yaml`, `dense_bge-small.yaml`, `dense_bge-base.yaml`,
  `dense_e5-base.yaml`, `hybrid_rrf.yaml`, `hybrid_weighted.yaml`,
  `hybrid_rrf_rerank_bge-reranker-base.yaml`, `hybrid_rrf_rerank_minilm-l6.yaml`, `serve.yaml`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `base.yaml` = `base: ../base.yaml`, `dataset: arxiv`, `retrieval.bm25_cache: true`.
  Eval configs mirror `configs/ablations/scifact/test/*.yaml` (same `name`s, same rerank `top_n`
  defaults) but with hybrid dense model `BAAI/bge-base-en-v1.5` and `dense_weight: 0.7`; each file
  starts with a comment saying the hybrid settings are transferred from M1 dev tuning.
  `serve.yaml`: `name: serve`, hybrid, weighted, bge-base, 0.7, no rerank, `k: 10`.

- [ ] **Step 1: Write the failing test** `test_arxiv_configs_load`: every `configs/arxiv/*.yaml`
  except `base.yaml` loads; names equal the file stems; all have `dataset == "arxiv"` and
  `retrieval.bm25_cache is True`; `serve.yaml` has `k == 10` and `rerank.model is None`; the
  set of names equals the M1 `ORDER` list in `scripts/make_report.py` plus `serve`.
- [ ] **Step 2: Run** → FAIL. **Step 3:** write the YAML files. **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: arXiv demo-corpus configs (hybrid settings transferred from M1)`.

### Task 6: FastAPI app and `ragscope serve`

**Files:**
- Modify: `pyproject.toml`, `uv.lock` (`uv add fastapi uvicorn`, `uv add --dev httpx`, then pin each
  to the exact resolved version with `==`), `src/ragscope/cli.py`
- Create: `src/ragscope/api/app.py`
- Test: `tests/test_api.py`, `tests/test_cli.py` (stub test now uses `eval-answers`)

**Interfaces:**
- Consumes: Task 3 `Pipeline.run`, `SearchResult`; Task 2 `DENSE_MODELS`, `RERANK_MODELS`.
- Produces:
  - `create_app(pipeline: Pipeline, defaults: PipelineConfig) -> FastAPI`.
  - `SearchRequest` (pydantic, `extra="forbid"`): `query: str` (stripped, min length 1);
    `retriever: Literal["bm25","dense","hybrid"] | None`; `dense_model: str | None`;
    `fusion: Literal["rrf","weighted"] | None`; `rrf_k: int | None` (≥1);
    `dense_weight: float | None` (0–1); `rerank_model: str | None`; `rerank_top_n: int | None` (1–100);
    `rewrite: str = "none"` (any other value → 422, message contains `"M3"`);
    `k: int | None` (1–100); `trace_depth: int = 20` (0–100). `None` = take from `defaults`.
  - `POST /search` → `{"results": [{rank, doc_id, score, title, abstract, authors, date,
    categories, url}], "trace": {"stages": {stage: [{"rank", "doc_id", "score"}]}, "rerank_moves": [...]},
    "timings_ms": {...}, "settings": {"retriever", "dense_model", "fusion", "rrf_k", "dense_weight",
    "rerank_model", "rerank_top_n", "k", "rewrite"}}`. Metadata fields come from `pipeline.meta`;
    missing → `null` (BEIR fixture has none). `authors` longer than 300 characters is cut at the
    last ", " before 300 and gets " et al." (one v316 paper has a 60,660-character author list).
    The `reranked` trace stage is already cut to `min(trace_depth, rerank_top_n)` by `Pipeline.run`.
    A model not loaded, or a setting combination `RetrievalConfig` rejects → 422 with the allowed
    values.
  - `GET /health` → `{"status": "ok", "n_docs", "bm25": bool, "dense_models": [...],
    "rerank_models": [...], "qdrant": bool | null}` (`null` when no dense model is loaded; else
    `client.get_collections()` succeeds).
  - `GET /config` → `{"defaults": <settings dict>, "options": {"retriever": [...], "dense_model":
    [loaded], "fusion": [...], "rerank_model": [null, *loaded], "rewrite": ["none"], "k_max": 100}}`.
  - `ragscope serve -c <config> [--host 127.0.0.1] [--port 8000]` → loads dataset,
    `Pipeline(cfg, ds, preload_all=True)`, `uvicorn.run(create_app(...), host=..., port=...)`.

- [ ] **Step 1: Write the failing tests** with `TestClient(create_app(Pipeline(fixture_cfg, ds), fixture_cfg))`
  (fixture config, BM25 only, `k=10`):

```python
def test_search_default(client):
    r = client.post("/search", json={"query": "reciprocal rank fusion"})
    assert r.status_code == 200
    body = r.json()
    assert body["results"][0]["doc_id"] == "d07" and body["results"][0]["rank"] == 1
    assert len(body["results"]) <= 10 and "bm25" in body["trace"]["stages"]
    assert body["settings"]["retriever"] == "bm25" and "total" in body["timings_ms"]


def test_k_limit(client):
    assert client.post("/search", json={"query": "x", "k": 101}).status_code == 422


def test_blank_query(client):
    assert client.post("/search", json={"query": "   "}).status_code == 422


def test_rewrite_not_yet(client):
    r = client.post("/search", json={"query": "fusion", "rewrite": "hyde"})
    assert r.status_code == 422 and "M3" in r.text


def test_unloaded_dense_model(client):
    r = client.post(
        "/search",
        json={"query": "fusion", "retriever": "dense", "dense_model": "BAAI/bge-base-en-v1.5"},
    )
    assert r.status_code == 422


def test_stopword_query_empty_results(client):
    r = client.post("/search", json={"query": "the"})
    assert r.status_code == 200 and r.json()["results"] == []


def test_trace_depth_zero(client): ...  # stages == {}
def test_health_and_config(
    client,
): ...  # health: bm25 True, qdrant None; config options rewrite == ["none"]
```

- [ ] **Step 2: Run** `uv run pytest tests/test_api.py -v` → FAIL.
- [ ] **Step 3: Implement** `app.py` and the `serve` command; check the FastAPI docs (Context7) for
  the pinned version's request-validation and `TestClient` usage before writing them.
- [ ] **Step 4: Run** `uv run pytest -v` (Qdrant up, 0 skipped) and `uv run ruff check .`,
  `uv run ruff format --check .` → PASS.
- [ ] **Step 5: Commit** `feat: FastAPI /search with retrieval trace, /health, /config; ragscope serve`.

### Task 7: Real runs on the arXiv corpus

No new code. Every command in PowerShell from the repo root, Qdrant up (`docker compose up -d qdrant`).

- [ ] **Step 1: Ingest.** `uv run ragscope ingest --dataset arxiv` → `data/processed/arxiv/corpus.jsonl`
  has exactly 200,000 lines; `results/arxiv/ingest.json` exists with the SHA-256 from DECISIONS.md.
- [ ] **Step 2: Measure encode speed.** For each dense model, encode the first 5,000 docs of the
  corpus with `DenseEncoder.encode_passages` (one throwaway script in the scratchpad), print docs/s,
  extrapolate to 200,000, and tell Serdar the estimate. (2026-12-15: Serdar asked not to be waited
  for, so the run continues after reporting the estimate.)
- [ ] **Step 3: Index:** `uv run ragscope index -c configs/arxiv/<cfg>.yaml` for `bm25`,
  `dense_bge-small`, `dense_bge-base`, `dense_e5-base`. Each run writes its stage times to
  `results/arxiv/index/<cfg>.json` (kept on later cache hits). `ensure` waits until the collection
  is green (HNSW built). Check each collection: 200,000 points, status green, `indexed_vectors_count`
  close to 200,000 (`GET http://localhost:6333/collections/arxiv__<slug>`).
- [ ] **Step 4: Latency runs**, GPU otherwise idle: `uv run ragscope eval-retrieval -c` for all
  8 eval configs → 8 files in `results/arxiv/test/`.
- [ ] **Step 5: Manual API check.** `uv run ragscope serve -c configs/arxiv/serve.yaml`, then 3 real
  queries via `Invoke RestMethod` covering: default settings; `retriever=bm25`;
  `hybrid` + `rrf` + `rerank_model=BAAI/bge-reranker-base`; plus `/health` and `/config`. Save the
  outputs to the scratchpad and show Serdar the top-3 titles and `timings_ms` of each.
- [ ] **Step 6: Commit** `results/arxiv/` (ingest, index records, latency) with message
  `M2: arXiv ingest record, index times and latency results`.

### Task 8: Report and docs

**Files:**
- Modify: `scripts/make_report.py`, `docs/DECISIONS.md`, `README.md`, `docs/OGRENME_NOTLARI.md`,
  `docs/RESULTS_NOTES.md` (only if adding hand-written M2 notes; keep M1 notes untouched)

**Interfaces:**
- Produces: `arxiv_section() -> list[str]` in `make_report.py`, appended after the M1 sections as
  `# M2 — arXiv demo corpus`: corpus table from `ingest.json` (scanned, matched, kept, date range,
  query count), indexing-time table from `results/arxiv/index/*.json` (BM25 build, encode and
  upload+HNSW per model), per-stage latency p50/p95 table for the 8 configs in `CONFIG_ORDER`.
  Returns `[]` when `results/arxiv` is missing.

- [ ] **Step 1:** implement `arxiv_section`, run `uv run python scripts/make_report.py`, check that
  `docs/RESULTS.md`'s M1 part is unchanged (`git diff docs/RESULTS.md` shows only the new section)
  and that the README headline table is unchanged.
- [ ] **Step 2:** DECISIONS.md M2 entries: two-pass streaming ingest; any-category filter; v1 date
  as recency; latency queries from unselected older titles; hybrid settings transferred from M1;
  all components preloaded at server start (VRAM use measured with `nvidia-smi` while serving);
  BM25 cache opt-in for arXiv only; results path `results/arxiv/test/`; `rewrite` accepted only as
  `none` until M3. From the audit: corpus fingerprint keys every cache and collection (M1 caches
  upgraded once; BEIR collections re-uploaded once, metrics unaffected); `qdrant_upload` now
  includes the HNSW build and the green-status wait (not comparable with M1's upload-only number);
  Qdrant search returns only `doc_id`; `ragscope index` saves times; models load from the local
  HF cache first; tests never skip, CI runs Qdrant as a service, `models` marker.
- [ ] **Step 3:** README: status line (M2 done), reproduce steps for M2 (ingest, index, eval, serve),
  a `/search` example request, limitations (no quality metric on arXiv yet; latency one query at a time).
- [ ] **Step 4:** OGRENME_NOTLARI.md, Turkish M2 section: ingest, BM25 cache, Qdrant payloads,
  trace, FastAPI; for each: what, why, numbers (from `results/arxiv/`), 3 interview Q&A.
- [ ] **Step 5:** `uv run pytest` (0 skipped), ruff → PASS. Commit
  `docs: M2 report section, decisions, README, learning notes`. Push the branch; CI green.
- [ ] **Step 6:** Turkish milestone summary to Serdar (built, key numbers, what to study, next: M3).
