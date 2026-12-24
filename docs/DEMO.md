# Public demo

One container (Google Cloud Run or similar) with the corpus, the BM25 index and the small dense model
inside, a Qdrant Cloud cluster for the vectors, and Gemini for the answers.

## Limits

`configs/demo/limits.yaml`: 10 questions per visitor and 200 in total per day, 20 searches per visitor
per minute. Rewriting, the gate and the agent are off. The counters live in the process, so run **one
instance at most**. They keep the demo usable; what caps the cost is a Gemini key from a project
without billing.

## Measured on 2026-12-24 (local container, 1 CPU, 2 GB)

Ready 36 s after a cold start, 1.6 GB of memory in use, search 23 to 47 ms once warm, no out-of-memory
kill. The image is 3.4 GB.

## Steps

1. Build the images:

   ```powershell
   docker build -t ragscope-api .
   docker build -t ragscope-demo -f Dockerfile.demo --build-context corpus=data/processed/arxiv --build-context bm25=cache/bm25/arxiv .
   ```

2. Fill the Qdrant Cloud cluster once, from the machine that has the corpus. `ragscope index` writes to
   the address in `QDRANT_URL`:

   ```powershell
   $env:QDRANT_URL = "https://<cluster>.cloud.qdrant.io:6333"
   $env:QDRANT_API_KEY = Read-Host "Qdrant key"
   uv run ragscope index -c configs\demo\serve.yaml
   ```

3. Deploy `ragscope-demo` with `QDRANT_URL`, `QDRANT_API_KEY` (a read-only key) and `GEMINI_API_KEY` as
   secrets, at most 1 instance.
4. Store the example answers: `uv run python scripts/make_examples.py --url <demo address>`, rebuild.

The demo's settings (`bge-small`, RRF) are not the ones the README measures; the page says so.
