# Reproduce the measurements

Windows PowerShell, from the repo root. Needs [uv](https://docs.astral.sh/uv/) and Docker Desktop.

```powershell
uv sync
docker compose up -d qdrant
uv run pytest
```

M1 retrieval ablations (BEIR SciFact, NFCorpus, FiQA-2018). The configs are committed; the
`make_configs.py` steps re-derive them, and the test configs depend on dev results by design.

```powershell
foreach ($d in 'scifact','nfcorpus','fiqa') { uv run ragscope ingest --dataset $d }
uv run python scripts/make_configs.py dev
Get-ChildItem configs\ablations\*\dev\*.yaml -Exclude hybrid_weighted_* | ForEach-Object { uv run ragscope eval-retrieval -c $_.FullName }
uv run python scripts/make_configs.py dev-weights
Get-ChildItem configs\ablations\*\dev\hybrid_weighted_*.yaml | ForEach-Object { uv run ragscope eval-retrieval -c $_.FullName }
uv run python scripts/make_configs.py test
Get-ChildItem configs\ablations\*\test\*.yaml | ForEach-Object { uv run ragscope eval-retrieval -c $_.FullName }
uv run python scripts/make_report.py
```

M2 arXiv demo corpus. Needs the Kaggle `Cornell-University/arxiv` zip (version 316, see
`docs/DECISIONS.md`) at `data/raw/archive.zip`; it is read from the zip and never extracted.
Qdrant must be running before `index`, `eval-retrieval` and `serve`.

```powershell
docker compose up -d qdrant
uv run ragscope ingest --dataset arxiv
Get-ChildItem configs\arxiv\bm25.yaml,configs\arxiv\dense_*.yaml | ForEach-Object { uv run ragscope index -c $_.FullName }
$configs = Get-ChildItem configs\arxiv\bm25.yaml,configs\arxiv\dense_*.yaml,configs\arxiv\hybrid_*.yaml
Remove-Item -Recurse results\arxiv\test,results\arxiv\cold  # the committed results, written again below
$configs | ForEach-Object { uv run ragscope eval-retrieval -c $_.FullName }
Move-Item results\arxiv\test results\arxiv\cold
$configs | ForEach-Object { uv run ragscope eval-retrieval -c $_.FullName }
uv run python scripts/make_report.py
uv run ragscope serve -c configs\arxiv\serve.yaml
```

The first `eval-retrieval` pass right after indexing captures the cold-cache numbers (`results\arxiv\cold`), and the second pass writes the warm steady-state numbers (`results\arxiv\test`).

`serve` loads every model before it listens (2067 MiB of 8188 MiB used on the whole GPU, Windows
desktop included, with all 3 dense models and both rerankers loaded;
`results/arxiv/serve_vram.json`). Defaults: hybrid, weighted fusion, bge-base, dense weight 0.5, no
reranker, k=10. Any field can be overridden per request; `trace_depth` sets how many docs each stage
lists in the trace.

```powershell
$body = '{"query": "retrieval augmented generation evaluation", "k": 5, "rerank_model": "BAAI/bge-reranker-base", "trace_depth": 10}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/search -ContentType 'application/json' -Body $body
```

The response has the ranked papers (title, authors, date, categories, URL), a per-stage trace,
per-stage milliseconds and the settings actually used. `GET /health` and `GET /config` describe the
server. A model the server did not load gets a 422 that lists the allowed values.

M3 query rewriting and cited answers. Needs a Gemini API key in `.env` (`GEMINI_API_KEY`, free tier) for the answer
set and the judge. Only `cross-check` needs a paid key (`GEMINI_PAID_API_KEY`). The measured rewrite and answer runs use `qwen3.5-4b-awq` on vLLM in WSL2
(settings in `docs/DECISIONS.md`); [Ollama](https://ollama.com) with `qwen3.5:4b` also works for
development. How the answer set is built and scored:
[docs/EVAL_PROTOCOL.md](EVAL_PROTOCOL.md).

```powershell
uv run ragscope eval-retrieval -c configs\ablations\scifact\test\bm25.yaml --rewrite hyde --llm-config configs\llm\vllm.yaml
uv run ragscope build-answer-set -c configs\arxiv\answer_eval.yaml
uv run ragscope eval-answers -c configs\arxiv\answer_eval.yaml --generator local
uv run ragscope eval-answers -c configs\arxiv\answer_eval.yaml --generator gemini
uv run ragscope judge-answers -c configs\arxiv\answer_eval.yaml --generator local
uv run ragscope judge-answers -c configs\arxiv\answer_eval.yaml --generator gemini
uv run python scripts/judge_probe.py
uv run ragscope cross-check -c configs\arxiv\answer_eval.yaml
uv run python scripts/make_report.py
```

`/ask` takes the `/search` fields plus `rewrite`, `generator` and `k_context` (default 5), and
answers from the top `k_context` papers with `[n]` citations, or replies "Not enough evidence in
the corpus." Local models use `cite-check` and Gemini uses `cite-rule` (optional SPECTER3 dense
model config: `configs/arxiv/optional/specter3.yaml`):

```powershell
uv run ragscope serve -c configs\arxiv\serve.yaml  # keep this running; use a second terminal for the rest
$body = '{"query": "How does HyDE change dense retrieval?", "rewrite": "none", "k_context": 5}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType 'application/json' -Body $body
```

M4 evidence gate and run-to-run variance. The gate scores the retrieved evidence before the LLM is
called and abstains when the score is below a threshold fixed on a separate calibration set. Run
`eval-answers` with `--repeat 1`, `2` and `3`; `variance` then compares the repeats.

```powershell
uv run ragscope build-answer-set -c configs\arxiv\calib_set.yaml
uv run ragscope calibrate-gate -c configs\arxiv\answer_eval.yaml
uv run ragscope eval-gate -c configs\arxiv\answer_eval.yaml --generator local
uv run ragscope eval-answers -c configs\arxiv\answer_eval.yaml --generator local --repeat 1 --workers 8
uv run ragscope variance -c configs\arxiv\answer_eval.yaml --generator local --workers 8
```

**The gate is a negative result.** Alone, the local model answers 74% of the test questions with 7.9%
retrieval-level risk. With the gate in front it answers 6% (15 of 241) and refuses 92.5% of the
answerable questions. Details: `docs/DECISIONS.md`, M4.

**Batching changes the wording, rarely the decision.** At temperature 0 and concurrency 1, three
runs of the local model over 247 questions are identical. At concurrency 8 the text differs on 35.2%
of the questions, the cited papers on 4.9% and the abstain decision on 0.8%. Three same-day Gemini
runs at concurrency 1 are identical too.

Because it refuses so many answerable questions, the gate is off by default in `/ask`. `serve` loads `configs/arxiv/gate.yaml` when the
file exists; send `"gate": true` to use it:

```powershell
$body = '{"query": "How does HyDE change dense retrieval?", "gate": true}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType 'application/json' -Body $body
```

With the gate on, the response adds `evidence_score` and a `gate` block (`signal`, `threshold`,
`passed`, `calibrated`), and `abstain_reason` says whether the `gate` or the `model` abstained.
`truncated` is true when the answer reached the length limit of the model, so its end may be missing.

Docker. For a quick try without Qdrant, a GPU or an API key, run the 5,000-paper sample profile
(`docker compose up --build sample`). Once the 200,000-paper arXiv corpus is ingested and indexed
(M2 above), Qdrant and the API start together on http://localhost:8000:

```powershell
docker compose up --build
```

The self-contained public demo build is documented in [docs/DEMO.md](DEMO.md), and the MCP server
(`ragscope mcp`) is documented in [docs/MCP.md](MCP.md).

The container runs on the CPU and loads only the default dense model, without a reranker; use
`ragscope serve` on the GPU for the others. It downloads that model on the first start and keeps it
in a volume. Serving only reads Qdrant: if the collection was not built from this corpus, the server
says so and stops. `/ask` uses Ollama or vLLM on the host, or Gemini when `GEMINI_API_KEY` is in
`.env`.

Agent. It needs a local generator that can call tools: Ollama, or vLLM started with
`--enable-auto-tool-choice --tool-call-parser qwen3_coder`. The reply lists its steps in `agent`.

```powershell
$body = '{"query": "How does HyDE change dense retrieval?", "agent": true}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType 'application/json' -Body $body
uv run ragscope build-answer-set -c configs\arxiv\confirm_set.yaml
uv run python scripts/eval_agent.py --split confirm
```

M6 model and prompt comparison. Round 1 (exploratory, `docs/EVAL_PROTOCOL.md`, section 14) uses
`scripts/compare_models.py`; Round 2 (confirmatory on 240 unseen answerable questions, section 15)
uses `scripts/compare_models_round2.py`.

## Hardware

Windows 11 laptop, NVIDIA RTX 4060 Laptop GPU (8 GB VRAM). Retrieval and `/ask` run locally; no paid API
is needed for retrieval or `/ask` with the local model. The M3 answer evaluation uses the
Gemini API (free tier) to write questions, judge claims and answer as a second generator; a
small paid budget covers the judge cross-check, the repeated Gemini runs, M6 Arm 4b's paid
remainder, and M6 Round 2 (Arm 4b + `gemini-3.8-flash` cross-check).
