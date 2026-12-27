# Findings and limitations

Every question that was measured, with its answer. The README shows the main ones. Tables:
[RESULTS.md](RESULTS.md); rules: [EVAL_PROTOCOL.md](EVAL_PROTOCOL.md).

| Question | Result |
|---|---|
| Does retrieval help at all? | Yes, for questions about specific papers. The same local model answers 80.8% of 240 used questions right with the 5 abstracts and 6.7% without (+0.742 [+0.683, +0.796]). Without them it is wrong for 64% and says it does not know for 30%. Gemini Flash Lite without them: 3.8% right, 28% wrong, 68% no answer. LLM judge, checked first with planted errors (95 of 100 found, 50 of 50 right answers accepted). The questions were written from the abstracts, which favours retrieval; when search missed the paper, 0 of 18 answers were right |
| Does hybrid search beat BM25? | Yes, on all 3 BEIR sets, with the settings tuned for them (weight 0.7; `e5-base` on FiQA). The search that ships (`bge-base`, 0.5) gets nDCG@10 0.747, 0.380 and 0.387; on FiQA that is below dense search alone (0.407) |
| Do BEIR settings carry over to arXiv? | No. The dense weight tuned on BEIR (0.7) finds the right paper in the top 5 for 82% of 239 new questions, a weight of 0.5 for 89%. An LLM wrote these questions from the abstracts, which favours BM25; with exact search the gap is smaller (85% to 89%). On 211 questions written by researchers (LitSearch) no difference is shown: 72.5% with 0.5 and 70.6% with 0.7, +0.019 [-0.014, +0.052] |
| Do rerankers help? | It depends on the data. On BEIR both lowered nDCG@10 on every set. On 378 used arXiv questions `bge-reranker-base` finds the right paper in the top 5 for 93.7% instead of 91.0% (+0.026 [+0.005, +0.048], Holm p = 0.061) and puts it higher (MRR@10 0.895 instead of 0.837), for about 0.2 s per question; MiniLM shows no difference (91.8%). On 211 LitSearch questions written by researchers no difference is shown for the larger one (72.5% both ways, [-0.057, +0.057]). Exploratory, and the answers were not measured with it, so it stays off |
| Is there a better search model? | Yes, as an option. On 211 questions written by researchers (LitSearch), the right paper is in the top 5 for 72.5% with the default `bge-base` hybrid and for 81.5% with SPECTER3 (+0.090 [+0.043, +0.137]). `bge-base` stays the default: the answers were measured with it, and on our arXiv questions the gain is not significant |
| Does query rewriting help? (pre-registered) | No. It never beats the best system without it, and it hurts on FiQA |
| How good are the cited answers? (247 questions) | The right paper is among the 5 sources for 82% of the answerable questions; citation precision over the answers given is 0.91 with the local 4B model and 0.94 with Gemini Flash Lite (0.85 for the local model when its 12 refusals that also cite are counted) |
| Do the sources support the answers? (LLM judge, the model that also wrote the questions) | On average per answer, 95% of the claims with Gemini and 72% with the local model. Almost all of the gap is claims the local model leaves without a citation: 28% of its claims against 4% |
| Can a better prompt close that gap? | It removes most missing citations. Asked to cite in every sentence, the local model (Gemini keeps the old prompt) goes from 76% to 96% claims with a supporting citation (LLM judge, on average per answer) on 232 new questions. The gain is more citations, not better facts: claims that do cite a source are supported equally often (99% by this lenient judge, 88 to 89% by a stricter one). The price is on trap questions: the old prompt refuses 28 of 39 and says why in 26 of them, the new one refuses 15 and gives no reason in 10 |
| Does fine-tuning the dense model (LoRA) help? | Not enough to use it. On 997 new LLM-written questions the right paper is in the top 5 for 94.2% instead of 92.9% (p = 0.0105), but the same LLM wrote the training questions, and on questions written by researchers no gain is shown (-0.014 [-0.052, +0.024]) |
| Does an agent that searches again help? | Not shown. On 239 new questions the right paper is cited for 88% with one search, 90% with a no-LLM retry and 90% with the agent (5 more questions than one search, p = 0.06; agent against retry p = 0.62). Both retries also answer slightly more questions they should refuse |
| Does an evidence gate before the LLM help? | Not as first calibrated: it refused 92.5% of the answerable questions. Recalibrated, it removes answers without the right source better than chance on new questions with the same mix of question types (p = 0.0004) but refuses 30% of the answerable ones (14% without the gate), so it stays off by default |
| Is temperature 0 reproducible? | One request at a time: 3 identical runs. At concurrency 8: the text differs on 35% of the questions |
| What does an answer cost? | About $0.0006 with Gemini Flash Lite: on average 1,444 tokens in and 53 out over the 247 test questions, at $0.30 and $2.50 per million (December 2026). The local model needs no API |
| vLLM or Ollama? (8 requests at once) | vLLM 310 tokens/s; Ollama 48 as installed and 172 with 8 parallel slots. One request at a time they are close (63 and 56). They run different 4-bit builds of the model |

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
  nDCG@10 in all six runs; on used arXiv questions the larger one helped (table above).
- **Latency is a laptop measurement,** one query at a time on an RTX 4060 Laptop GPU, including
  Python overhead. It compares stages with each other; it is not a serving benchmark.
- **The answers were measured with the old fusion weight and the old prompt.** The dense weight was
  tuned on BEIR (0.7) and is worse on arXiv; the server now uses 0.5 and, for the local model, a prompt
  that asks for a citation in every sentence. The answer, gate and judge results above ran with 0.7
  (`configs/arxiv/eval_frozen.yaml`) and the first prompt (`m3-v1`), except the retrieval, prompt and agent rows of
  the first table, which used 0.5; the retrieval row also used the new prompt.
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
