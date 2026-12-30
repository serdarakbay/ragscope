# ragscope — a RAG system that measures itself

Ask a question about recent AI papers and get an answer that cites them. ragscope searches the titles and
abstracts of 200,000 arXiv papers on one 8 GB laptop GPU. Every part of it was tested, with confidence
intervals and with rules written before the final tests, and the parts that did not help are reported too.

![A question, the cited answer, the sentence behind a citation and the retrieval trace](docs/figures/demo.gif)

*The page in a container with one CPU. The answer comes from Gemini Flash Lite here; a local model works too.*

## Try it

A sample of 5,000 papers is in the repository. It needs Docker, but no GPU, no database and no key:

```sh
docker compose up --build sample
```

Then open http://localhost:8000. Search and the stored examples work at once. New answers need a
`GEMINI_API_KEY` in `.env`, or [Ollama](https://ollama.com) with `qwen3.5:4b`. Port 8000 must be free. The first start builds
the image and downloads the search model (6 to 7 minutes on our laptop); later starts take about half a minute.
The scores below were measured on all 200,000 papers and do not hold for the sample.

## What was found

| Idea | Measured effect | Decision |
|---|---|---|
| Give the model the papers at all | Right answers: 81% with them, 7% without (same model, 240 used questions about specific papers, exploratory, graded by an LLM) | The point of the project |
| Combine keyword and vector search | Better than BM25 on 3 of 3 public benchmarks, and slightly better than the best vector search alone, with settings tuned for them | Used |
| Take the benchmark's best setting | Right paper in the top 5 for 82% of 239 new arXiv questions, against 89% with an equal weight | Changed to equal weight |
| Rerank the first 50 papers | Lower scores on the public benchmarks. On 378 arXiv questions used before (exploratory), the larger reranker finds 93.7% instead of 91.0%, for 0.2 s more (p = 0.06 after correction). On 211 questions by researchers no difference is shown | Optional, off |
| Rewrite the question first | Never beats the best system without it, hurts on one benchmark | Not used |
| Ask the local model to cite in every sentence | Claims with a supporting citation: 76% to 96% (232 new questions) | Used |
| Compare Gemini Flash Lite with the local 4B model | 240 unseen questions: 92.9% vs 89.2% right (p = 0.0399; 0.0645 with one doubtful verdict corrected), wrong answers 17 to 2, extra-paper citations 14.2% to 2.7%, lower API median latency than local GPU (3/225 unnecessary refusals) | Local 4B stays default; Gemini uses the stricter citation prompt |
| Fine-tune the search model (LoRA) | 92.9% to 94.2% on 997 new questions, no gain shown on questions by researchers | Not used |
| Let an agent search again | 90% of the right papers cited, no difference shown from a retry without an LLM (p = 0.62) | Optional, off |

Three results worth a closer look:

**Settings from benchmarks did not transfer.** On the public BEIR sets the vector search deserved a weight of
0.7. On 239 new questions about arXiv papers 0.5 found the right paper more often: +0.075 [+0.038, +0.113], or +0.042
[+0.013, +0.075] when both search exactly instead of through Qdrant's approximate index (ad-hoc exact-scan check alongside `confirm_fusion.json`, not saved as a separate JSON file). An LLM wrote those questions; on 211 questions by researchers the difference is not shown (+0.019 [-0.014, +0.052]).

**A better score was not a better answer.** The citation prompt of the local 4B model raised the share of supported claims by 0.197
[+0.161, +0.235]. Nearly all of it is citations that were missing before: 257 of 1,102 claims had none, now 37 of
1,045. Claims with a citation were supported just as often before. It also has a price: on trap questions
the model now refuses less often, and often without saying why.

**A significant gain was not shipped.** The fine-tuned search model won on 997 new questions (p = 0.0105). But the
same LLM had written the training and the test questions, and on 211 questions written by researchers the gain
disappeared (-0.014 [-0.052, +0.024]). On those questions a ready-made model, SPECTER3, does find more: 81.5% against 72.5%.
It can be chosen, but is not the default.

**How good is it today?** On 240 unseen answerable questions graded blind by a calibrated LLM judge (Round 2,
different slice and attribution-aware judge than the earlier 81% exploratory check), the local 4B model answers **89.2%**
right (17 wrong, 0/225 unnecessary refusals) and Gemini Flash Lite answers **92.9%** right (2 wrong, none of them when the
paper was found, 3/225 unnecessary refusals; about $0.0006 per answer). The difference has p = 0.0399, but it is borderline:
the judge accepted one Gemini answer although the right paper was not among its sources, and with that verdict corrected
p = 0.0645 (the 95% interval stays above 0; [details](docs/EVAL_PROTOCOL.md)). On the earlier 240-question set, the local model
cited the right paper for 92.5% and refused 77% of 31 unindexed questions; without retrieval the local model was right for 7%
(wrong for 64%) and Gemini Flash Lite was right for 4% (mostly abstaining). The questions ask about specific papers, so this does
not say how much search helps in general.

All questions and answers: [docs/FINDINGS.md](docs/FINDINGS.md). All tables: [docs/RESULTS.md](docs/RESULTS.md). What still
goes wrong: [docs/FAILURES.md](docs/FAILURES.md).

The public benchmarks below (nDCG@10 scores the first ten results; 1 is perfect) use the settings tuned for them: weight 0.7,
and another vector model (`e5-base`) on FiQA. The search that ships, tuned for arXiv, gets 0.747, 0.380 and 0.387 there; on
FiQA that is below vector search alone (0.407).

<!-- RESULTS:START -->
| Dataset | BM25 nDCG@10 | Best config | Best nDCG@10 | Δ vs BM25 (95% CI) |
|---|---|---|---|---|
| SciFact | 0.686 | hybrid_weighted | 0.761 | +0.075 [+0.047, +0.103] |
| NFCorpus | 0.321 | hybrid_weighted | 0.382 | +0.061 [+0.044, +0.078] |
| FiQA-2018 | 0.251 | hybrid_weighted | 0.422 | +0.171 [+0.150, +0.192] |
<!-- RESULTS:END -->

## What is in it

- **Search and cited answers** over HTTP (FastAPI), with a trace of each stage in every reply.
- **A web page** with clickable citations, and the measured score next to each setting.
- **Three ways to write the answer:** vLLM or Ollama locally (default, private, no API key), or the Gemini API (higher measured accuracy and lower API median latency than the local 4B GPU server, about $0.0006 per answer).
- **A search agent** (LangGraph) and **an evidence gate** that can stop a weak question. Both are off by default.
- **An MCP server**, so that an MCP client can use the search: [docs/MCP.md](docs/MCP.md).
- **CI** that reruns the search on a benchmark and fails when a score drops.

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

## How it was measured

- Paired bootstrap confidence intervals, randomization tests, and Holm correction for several tests.
- Rules and thresholds were written down before the final tests, and each final test ran once:
  [docs/EVAL_PROTOCOL.md](docs/EVAL_PROTOCOL.md).
- An LLM (Gemma) judges whether a source supports a claim. It was checked with planted errors (95 of 100
  found), a stronger model and a second checker. The levels depend on the judge; on the difference between the two
  prompts, two judges agree (+0.197 and +0.207).

## Limits

- Only titles and abstracts are searched, not the full papers.
- Most arXiv questions were written by an LLM, the same one that judges the claims. Each has one right paper.
- The judge is lenient: a stricter one accepts 88 to 89% of the cited claims, not 98 to 99%.
- When the right paper is not found, the local model often answers from similar papers: it refused 6 of 18 times on the earlier set and 9 of 15 in Round 2 (Gemini: 12 of 15).

More: [docs/FINDINGS.md](docs/FINDINGS.md).

## Run everything

```sh
uv sync
docker compose up -d qdrant
uv run pytest
```

Building the 200,000-paper index and repeating the main measurements: [docs/REPRODUCE.md](docs/REPRODUCE.md). The later
tests are scripts named in [docs/EVAL_PROTOCOL.md](docs/EVAL_PROTOCOL.md). Why things are the way they are: [docs/DECISIONS.md](docs/DECISIONS.md).

## License

MIT, see [LICENSE](LICENSE). The arXiv metadata is CC0; the models keep their own licenses.
