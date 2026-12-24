# M5 — Agent mode: design (draft)

Status: **draft, waiting for the owner's decisions** (section "Open decisions"). No code before that.
Brief: `RAGSCOPE_PROMPT.md` §2 (agent mode), §4 (LangGraph row), §6 (`agent: bool`), §7.5.

## Intent

Today `/ask` searches once. If the right paper is not in the top 5, the answer is lost. The agent may
look at what it found, search again with other words, and then answer or abstain. The question to
answer with numbers: **does a second or third search find papers the first one missed, and is that
worth the extra calls and seconds?**

What we already know sets the expectations:
- On the M3 test split the gold paper is in the top 5 for 164 of 200 answerable questions (hit rate
  0.82). The agent can win at most the other 36.
- Blind query rewriting did not help on BEIR (M3). The agent differs in one way: it rewrites only
  after seeing weak results. That may not be enough, and a negative result is a valid result.

## Goals

1. An agent built with LangGraph and function calling, bounded to a fixed number of searches.
2. `/ask` with `agent: true`; the trace shows each step (tool, arguments, result).
3. Agent vs single pass on the M3 test split: quality, abstention, tool calls, latency.

## Non-goals

Chat memory, several agents, web search, streaming, tools that write anything.

## Anti-goals (failure even if it "works")

- An agent that wins because its answer prompt is different. Only the search loop may differ.
- Prompt changes after seeing test results.
- A loop that can run without a limit.

## Approaches

| | How | For | Against |
|---|---|---|---|
| **A. Tool-calling loop (recommended)** | the LLM picks the next tool call; code enforces the limits; the answer comes from the existing `/ask` prompt | what the brief asks for; the model's choices are visible and countable | a 4B model may call tools badly; that must be counted |
| B. Fixed graph | search, check, rewrite, search; the LLM only writes the new query | simple and predictable | no tool choice, so hard to call an agent |
| C. The model also writes the answer inside the loop | one conversation from question to answer | fewest parts | the answer prompt changes too, so a difference cannot be explained |

## Design (approach A)

```
question -> agent (LLM + tools) -> tools -> agent -> ... -> answer (the M3 prompt) or abstain
```

- **Tools:** `search(query, mode)` returns titles and short abstracts; `rerank(query)` reorders the
  papers found so far; `check_evidence()` returns the evidence score of the current best 5;
  `finish()` ends the search.
- **Limits, enforced in code:** at most 3 searches and 6 tool calls. At the limit the agent goes to
  the answer step with what it has. LangGraph's `recursion_limit` stays as a second safety net.
- **Final context:** the best 5 papers over all searches, by one cross-encoder score against the
  original question. The answer step is `answer_question` with the frozen `m3-v1` prompt.
- **Bad tool calls** (unknown tool, broken arguments): returned to the model once as an error, then
  the run falls back to the single-pass result. Counted as fallbacks and reported.
- **LLM client:** the clients get one new method that sends messages with tool definitions. LangGraph
  nodes are plain functions, so no LangChain chat model is used. Calls go through the disk cache.
- **New dependency:** `langgraph` (1.3.6 today; it brings `langchain-core`). To check at build time:
  the vLLM flags that turn on tool calls for Qwen3.5, and that they do not change M3 outputs.

## Evaluation (to be fixed before the test run)

- Prompts and limits are tuned on the 50 dev questions only, then frozen.
- **Control:** single pass with the same cross-encoder choosing the final 5. Without it, a gain could
  come from the reranker and not from the agent. The M3 single pass is reported as well.
- **Primary:** citation recall on the 200 answerable questions, agent minus control, paired bootstrap
  95% CI and randomization test.
- **Secondary:** hit rate; abstention on unindexed and trap questions (more searching may tempt the
  model to answer them); faithfulness; searches and tool calls per question; fallbacks; latency
  p50/p95.
- The M3 test split has been used for several comparisons already. The report says so.

## Open decisions

1. **Which model drives the agent?** The local 4B model (recommended: free, matches the project's
   claim, shows whether a small model can do it), Gemini Flash Lite, or both.
2. **In-process tools or MCP?** The brief's addition says the agent calls ragscope through the MCP
   server. Recommended: the same Python functions behind both, called in-process for the evaluation,
   because the MCP server has no evidence check and a second process adds latency that is not the
   agent's.
3. **What decides "weak evidence"?** The frozen gate refuses 92.5% of answerable questions, so it
   cannot be the stop rule. Recommended: `check_evidence` shows the score to the model and the model
   decides; nothing is blocked by the threshold.
