# Public demo

One container (Google Cloud Run or similar) with everything the search needs: the corpus, the BM25 index,
`bge-base` and the vectors of the corpus, which it searches exactly. Gemini writes the answers. There is no
Qdrant: a free Qdrant Cloud cluster is suspended after one week without use, and few people may visit.

## Limits

`configs/demo/limits.yaml`: 10 questions per visitor and 200 in total per day, 20 searches per visitor
per minute, 8 questions at the same time. An IPv6 visitor is a whole /64. Rewriting, the gate and the
agent are off. The counters live in the process, so run **one instance at most**. They start again at
zero when that instance restarts or goes idle, so they keep the demo usable but do not cap the cost.

The cost cap has to be at the provider. A free Gemini key may not serve users in the EEA, Switzerland
or the UK, so a public demo needs a paid key, from a Google project of its own. Set a monthly spend cap
on the Gemini API and one on Cloud Run. Spend is recorded up to 24 hours late, so a cap can be passed
by about a day of use. `configs/demo/generator.yaml` stops the server itself after about 100 TL (~$2 USD) of
tokens, but that count also starts again with the instance.

When Gemini fails, visitors get a general message; the reason is in the server log.

## Measured on 2026-12-26 (local container, 1 CPU, 4 GB)

Ready after 10 s with the files in the disk cache and after 13 to 15 s without; once, right after the image was
built and the disk still busy, 88 s. A first start on another machine also has to fetch the image. The process
needs at most 2.5 GiB; during a cold start the file cache fills the rest of the 4 GB and is given back, and
nothing was killed. 2 GB is not enough. One search at a time: 103 ms at the median and 129 ms at the 95th
percentile, 195 ms with the topic filter cs.CL; 8 visitors at once wait 0.8 s. The image takes 4.5 GB on
disk. It uses one thread: with the libraries' own choice a search took 700 ms. `/ask` was not part of this
test; tried on 2026-12-27 in the same container, three new questions took 3.4 to 4.2 s with Gemini, the one outside the
corpus was refused, and the 11th question of a visitor got a 429 while another visitor could still search. The rule
for it is in `docs/EVAL_PROTOCOL.md`, section 9.

## Steps

1. Build the images on the machine that has the encoded corpus (`ragscope index`):

   ```powershell
   uv run python scripts/pack_demo.py
   docker build -t ragscope-api .
   docker build -t ragscope-demo -f Dockerfile.demo --build-context corpus=data/processed/arxiv --build-context bm25=cache/bm25/arxiv --build-context vectors=cache/demo_vectors .
   ```

2. Deploy `ragscope-demo` with 1 CPU, 4 GB, `GEMINI_API_KEY` as a secret and at most 1 instance, with the
   spend caps above in place.
3. Check the limits from two networks with a forged `X-Forwarded-For` header: each needs a quota of its
   own. `trusted_proxies: 1` fits the direct `run.app` address; a load balancer in front adds one.
4. Store the example answers: `uv run python scripts/make_examples.py --url <demo address>`, rebuild.

The search is the project's default one; the answers come from Gemini (`cite-rule`, measured in Round 2), not from the local 4B model, and
the page says so. The stored examples were refreshed on 2026-12-28 under `cite-rule`; repeat step 4 when the search, the prompt or
the model changes.
