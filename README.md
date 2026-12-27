# ragscope — a RAG system that measures itself

RAG over the titles and abstracts of 200k arXiv papers on one 8 GB laptop GPU, with search, cited answers and a trace of every
step. Most RAG demos are built once and never measured. Here each retrieval component is measured on
public benchmarks with paired bootstrap confidence intervals, randomization tests and Holm
correction, and results that came out negative are reported as such.

![A question, the cited answer, the sentence behind a citation and the retrieval trace](docs/figures/demo.gif)

The page in a container with 1 CPU. The answer comes from Gemini Flash Lite here; a local model works too.

## What was measured

| Question | Result |
|---|---|
| Does hybrid search beat BM25? | Yes, on all 3 BEIR sets (table below) |
| Do BEIR settings carry over to arXiv? | No. The dense weight tuned on BEIR (0.7) finds the right paper in the top 5 for 82% of 239 new questions, a weight of 0.5 for 89%. An LLM wrote these questions from the abstracts, which favours BM25; with exact search the gap is smaller (85% to 89%) |
| Is there a better search model? | Yes, as an option. On 211 questions written by researchers (LitSearch), the right paper is in the top 5 for 72.5% with the default `bge-base` hybrid and for 81.5% with SPECTER3 (+0.090 [+0.043, +0.137]). `bge-base` stays the default: the answers were measured with it, and on our arXiv questions the gain is not significant |
| Does query rewriting help? (pre-registered) | No. It never beats the best system without it, and it hurts on FiQA |
| How good are the cited answers? (247 questions) | The right paper is among the 5 sources for 82% of the answerable questions; citation precision over the answers given is 0.91 with the local 4B model and 0.94 with Gemini Flash Lite (0.85 for the local model when its 12 refusals that also cite are counted) |
| Do the sources support the answers? (LLM judge, the model that also wrote the questions) | On average per answer, 95% of the claims with Gemini and 72% with the local model. Almost all of the gap is claims the local model leaves without a citation: 28% of its claims against 4% |
| Can a better prompt close that gap? | It removes most missing citations. Asked to cite in every sentence, the local model goes from 76% to 96% claims with a supporting citation (LLM judge, on average per answer) on 232 new questions. The gain is more citations, not better facts: claims that do cite a source are supported equally often (99% by this lenient judge, 88 to 89% by a stricter one). The price is on trap questions: the old prompt refuses 28 of 39 and says why in 26 of them, the new one refuses 15 and gives no reason in 10 |
| Does fine-tuning the dense model (LoRA) help? | Not enough to use it. On 997 new LLM-written questions the right paper is in the top 5 for 94.2% instead of 92.9% (p = 0.0105), but the same LLM wrote the training questions, and on questions written by researchers no gain is shown (-0.014 [-0.052, +0.024]) |
| Does an agent that searches again help? | Not shown. On 239 new questions the right paper is cited for 88% with one search, 90% with a no-LLM retry and 90% with the agent (5 more questions than one search, p = 0.06; agent against retry p = 0.62). Both retries also answer slightly more questions they should refuse |
| Does an evidence gate before the LLM help? | Not as first calibrated: it refused 92.5% of the answerable questions. Recalibrated, it removes answers without the right source better than chance on new questions with the same mix of question types (p = 0.0004) but refuses 30% of the answerable ones (14% without the gate), so it stays off by default |
| Is temperature 0 reproducible? | One request at a time: 3 identical runs. At concurrency 8: the text differs on 35% of the questions |
| What does an answer cost? | About $0.0006 with Gemini Flash Lite: on average 1,444 tokens in and 53 out over the 247 test questions, at $0.30 and $2.50 per million (December 2026). The local model needs no API |
| vLLM or Ollama? (8 requests at once) | vLLM 310 tokens/s; Ollama 48 as installed and 172 with 8 parallel slots. One request at a time they are close (63 and 56). They run different 4-bit builds of the model |

<!-- RESULTS:START -->
| Dataset | BM25 nDCG@10 | Best config | Best nDCG@10 | Δ vs BM25 (95% CI) |
|---|---|---|---|---|
| SciFact | 0.686 | hybrid_weighted | 0.761 | +0.075 [+0.047, +0.103] |
| NFCorpus | 0.321 | hybrid_weighted | 0.382 | +0.061 [+0.044, +0.078] |
| FiQA-2018 | 0.251 | hybrid_weighted | 0.422 | +0.171 [+0.150, +0.192] |
<!-- RESULTS:END -->

> **Status:** the parts below are built and tested, and the final test on 1,080 new questions is done
> ([protocol and results](docs/EVAL_PROTOCOL.md), section 8). Every number comes from a run whose output file is in
> `results/`. Full tables: [docs/RESULTS.md](docs/RESULTS.md). Why things are the way they are:
> [docs/DECISIONS.md](docs/DECISIONS.md). How the answers are scored:
> [docs/EVAL_PROTOCOL.md](docs/EVAL_PROTOCOL.md).

## What is in it

- **Search and cited answers** over HTTP (FastAPI): `POST /search`, `POST /ask`. Every component can be
  switched per request, and the reply carries a trace of each stage.
- **A web page** at `/`: question box, clickable citations, the trace, and next to the toggles the
  measured score of the chosen settings.
- **A search agent** (LangGraph, tool calls on the local 4B model): `"agent": true` lets a model that
  found no answer search again. Off by default, see the table.
- **An MCP server** (`ragscope mcp`), so an MCP client can search the papers and ask questions:
  [docs/MCP.md](docs/MCP.md).
- **Docker Compose** for Qdrant and the API.
- **A quality check in CI:** each push reruns BM25, dense and hybrid search on SciFact and fails when a
  score drops below the committed result.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> RW[Query rewrite<br/>none / rewrite / multi-query / HyDE]
    RW --> BM25[BM25<br/>bm25s]
    RW --> DENSE[Dense<br/>sentence-transformers + Qdrant]
    BM25 --> FUSE[Hybrid fusion<br/>RRF / weighted]
    DENSE --> FUSE
    FUSE --> RR[Cross-encoder rerank]
    RR --> GATE{Evidence gate<br/>optional}
    GATE -- weak --> ABS[Abstain]
    GATE -- strong --> GEN[Cited answer<br/>vLLM / Ollama / Gemini]
    GEN --> OUT[Answer + citations + trace]
    GEN -- no evidence --> AG[Agent, optional<br/>search again, max 3]
    AG --> GEN
```

## Reproduce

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
[docs/EVAL_PROTOCOL.md](docs/EVAL_PROTOCOL.md).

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
the corpus.":

```powershell
uv run ragscope serve -c configs\arxiv\serve.yaml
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

That is why the gate is off by default in `/ask`. `serve` loads `configs/arxiv/gate.yaml` when the
file exists; send `"gate": true` to use it:

```powershell
$body = '{"query": "How does HyDE change dense retrieval?", "gate": true}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType 'application/json' -Body $body
```

With the gate on, the response adds `evidence_score` and a `gate` block (`signal`, `threshold`,
`passed`, `calibrated`), and `abstain_reason` says whether the `gate` or the `model` abstained.
`truncated` is true when the answer reached the length limit of the model, so its end may be missing.

Docker. Once the arXiv corpus is ingested and indexed (M2 above), Qdrant and the API start together
on http://localhost:8000:

```powershell
docker compose up --build
```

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

## Hardware

Windows 11 laptop, NVIDIA RTX 4060 Laptop GPU (8 GB VRAM). Retrieval and `/ask` run locally; no paid API
is needed for retrieval or `/ask` with the local model. The M3 answer evaluation uses the
Gemini API (free tier) to write questions, judge claims and answer as a second generator; a
small paid budget covers the judge cross-check and the repeated Gemini runs.

## Limitations

- **Small test sets.** 300–648 queries per dataset, so confidence intervals are wide; see the CIs
  in `docs/RESULTS.md` before reading much into small differences.
- **Coarse fusion-weight grid.** The weighted-fusion dense weight was picked from 0.3 / 0.5 / 0.7
  on dev splits; 0.7 won on all three, which is the edge of the grid, so the optimum may be higher.
  The grid was fixed before any test run and was not widened afterwards.
- **SciFact has no dev split;** its train split was used for tuning.
- **Approximate dense search.** Qdrant uses HNSW; the numbers include any loss versus exact search.
- **Titles and abstracts only.** The full text of the papers is not searched.
- **One right paper per question.** Questions that need two papers were planned and not done.
- **Rerankers are untuned:** top 50 of hybrid RRF, max length 512, off-the-shelf models. On BEIR they lowered
  nDCG@10 in all six runs; on arXiv only their speed was measured.
- **Latency is a laptop measurement,** one query at a time on an RTX 4060 Laptop GPU, including
  Python overhead. It compares stages with each other; it is not a serving benchmark.
- **The answers were measured with the old fusion weight and the old prompt.** The dense weight was
  tuned on BEIR (0.7) and is worse on arXiv; the server now uses 0.5 and, for the local model, a prompt
  that asks for a citation in every sentence. The answer, gate and judge results above ran with 0.7
  (`configs/arxiv/eval_frozen.yaml`) and the first prompt (`m3-v1`), except the prompt and agent rows of the
  first table, which used 0.5.
- **arXiv latency is one query at a time.** The server runs one search at a time on the GPU, so
  this is not a throughput or concurrent-load benchmark.
- **The answer eval set is LLM-written.** Gemma 4 31B writes the questions from abstracts; a
  token-overlap rule drops copied questions. Some say
  "this research" or "the proposed method" without naming the paper.
- **Faithfulness is an LLM judge's score, and a lenient one.** Gemma judges the claims. It rejected 95
  of 100 planted errors, but a stronger Gemini model rejects 10% of the claims it accepts, so the
  true shares are probably lower for both generators.
- **Thinking is off** on every LLM (Gemma, Qwen3.5), to keep replies inside `max_tokens`.
- **Ollama (GGUF) and vLLM (AWQ) run different 4-bit builds** of the same model, so their outputs
  are not expected to match exactly.
- **The evidence gate sees retrieval only.** It cannot catch a trap question whose source paper is in
  the index, or a wrong answer built on the right paper. It was calibrated with rewrite `none`, hybrid
  retrieval with dense weight 0.7 and 5 sources. The server's default weight is now 0.5, so `calibrated` in the
  response is false unless a request sets 0.7.
- **The calibration mix differs from the test mix:** 44% of the calibration questions are
  unanswerable against 17% of the test questions, so the gate's threshold is too strict there.
- **One run per config.** Retrieval here is deterministic: re-running all 12 dev configs gave
  identical metrics. The answer stage is repeated 3 times per setting to measure run-to-run variance (M4).

## How this was built

Development was AI-assisted (Claude Code). The design, the experiments and the analysis are mine.

## License

MIT, see [LICENSE](LICENSE). The arXiv metadata is CC0; the models keep their own licenses.
