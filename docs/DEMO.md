# Public demo

One container (Google Cloud Run or similar) with the corpus, the BM25 index and the small dense model
inside, a Qdrant Cloud cluster for the vectors, and Gemini for the answers.

## Limits

`configs/demo/limits.yaml`: 10 questions per visitor and 200 in total per day, 20 searches per visitor
per minute, 8 questions at the same time. An IPv6 visitor is a whole /64. Rewriting, the gate and the
agent are off. The counters live in the process, so run **one instance at most**. They start again at
zero when that instance restarts or goes idle, so they keep the demo usable but do not cap the cost.

The cost cap has to be at the provider. A free Gemini key may not serve users in the EEA, Switzerland
or the UK, so a public demo needs a paid key, from a Google project of its own. Set a monthly spend cap
on the Gemini API and one on Cloud Run. Spend is recorded up to 24 hours late, so a cap can be passed
by about a day of use. `configs/demo/generator.yaml` stops the server itself after about 100 TL of
tokens, but that count also starts again with the instance.

When Gemini or Qdrant fails, visitors get a general message; the reason is in the server log.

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
   secrets, at most 1 instance, with the spend caps above in place.
4. Check the limits from two networks with a forged `X-Forwarded-For` header: each needs a quota of its
   own. `trusted_proxies: 1` fits the direct `run.app` address; a load balancer in front adds one.
   Try one search with a topic filter: Qdrant Cloud refuses it if the payload indexes are missing.
5. Store the example answers: `uv run python scripts/make_examples.py --url <demo address>`, rebuild.

The demo's settings (`bge-small`, RRF) are not the ones the README measures; the page says so.
The stored examples were made before citations opened a sentence; step 5 replaces them.
