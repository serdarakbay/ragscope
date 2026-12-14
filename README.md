# ragscope — a RAG system that measures itself

Most RAG demos are built once and never measured. ragscope is a modular retrieval-augmented
generation pipeline where every component (query rewriting, BM25, dense retrieval, hybrid fusion,
cross-encoder reranking, an evidence gate, cited generation, an agent mode) can be switched on and
off, and each component's contribution is measured on public benchmarks with paired bootstrap
confidence intervals, randomization tests and Holm correction. When the retrieved evidence is weak,
it abstains instead of guessing.

> **Status:** M0 (setup) is done. No experiments have run yet. Every number below is TBD until it
> comes from a run whose output file is in `results/`.

## Headline results

<!-- RESULTS:START -->
| Dataset | BM25 nDCG@10 | Best config | Best nDCG@10 | Δ vs BM25 (95% CI) |
|---|---|---|---|---|
| SciFact | TBD | TBD | TBD | TBD |
| NFCorpus | TBD | TBD | TBD | TBD |
| FiQA-2018 | TBD | TBD | TBD | TBD |
<!-- RESULTS:END -->

## Architecture

```mermaid
flowchart LR
    Q[Question] --> RW[Query rewrite<br/>none / rewrite / multi-query / HyDE]
    RW --> BM25[BM25<br/>bm25s]
    RW --> DENSE[Dense<br/>sentence-transformers + Qdrant]
    BM25 --> FUSE[Hybrid fusion<br/>RRF / weighted]
    DENSE --> FUSE
    FUSE --> RR[Cross-encoder rerank]
    RR --> GATE{Evidence gate}
    GATE -- weak --> ABS[Abstain]
    GATE -- strong --> GEN[Cited answer<br/>vLLM / Ollama]
    GEN --> OUT[Answer + citations + trace]
```

## Reproduce

Windows PowerShell, from the repo root. Needs [uv](https://docs.astral.sh/uv/) and Docker Desktop.

```powershell
uv sync
docker compose up -d qdrant
uv run pytest
```

Retrieval experiments arrive in M1.

## Hardware

Windows 11 laptop, NVIDIA RTX 4060 Laptop GPU (8 GB VRAM). Everything runs locally; no paid API
is needed (an optional Gemini key is used only as an LLM judge in evaluation).

## Limitations

TBD — filled in as results come in.

## How this was built

Development was AI-assisted (Claude Code). The design, the experiments and the analysis are mine.
