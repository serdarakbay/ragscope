# M5 — Agent mode: design (draft)

Status: **revised after a design review (2026-12-24); the owner asked for the review's changes.** No
code yet.
Brief: `RAGSCOPE_PROMPT.md` §2 (agent mode), §4 (LangGraph row), §6 (`agent: bool`), §7.5.

## Intent

Today `/ask` searches once. If the right paper is not in the top 5, the answer is lost. The agent may
look at what it found, search again with other words, and then answer or abstain. The question to
answer with numbers: **does a second or third search find papers the first one missed, and is that
worth the extra calls and seconds?**

What we already know sets the expectations:
- On the M3 test split the gold paper is in the top 5 for 164 of 200 answerable questions (hit rate
  0.82). The agent can win at most the other 36.
- Of the 36 missed papers, BM25 alone ranks 26 in its top 5 (checked on 2026-12-24 with the test
  questions, so exploratory). Many misses are a fusion problem, not a wording problem. The fusion
  weight is therefore re-checked on arXiv first; the agent is measured on whatever is left.
- The local model refused 29 of those 36 questions, and 0 of the 164 whose paper was found. Its own refusal is a good signal that
  another search is worth trying.
- Blind query rewriting did not help on BEIR (M3). The agent rewrites only after seeing weak
  results. That may not be enough, and a negative result is a valid result.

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
question -> single pass -> answered? yes -> done
                            no  -> agent (LLM + tools) <-> tools -> answer (the M3 prompt) or abstain
```

- **Start:** the agent runs only when the single pass abstains. Answers already given stay as they
  are, and only about a quarter of the questions pay for the loop.

- **Tools:** `search(query, mode)` returns titles and about 300 characters of each abstract (three
  full searches would come close to the 8192-token context); `rerank(query)` reorders the papers
  found so far; `check_evidence()`; `finish()` ends the search.
- **`check_evidence`** returns the best cross-encoder score against the original question, a
  weak / medium / strong band fixed on calibration data, and whether the last search added new
  papers. The M4 logistic score is not used: it needs the BM25 and dense lists of one search and is
  undefined for a pool of several. The band informs the model and blocks nothing.
- **Limits, enforced in code:** at most 3 searches and 6 tool calls. At the limit the agent goes to
  the answer step with what it has. LangGraph's `recursion_limit` stays as a second safety net.
- **Final context:** the best 5 papers over all searches, by one cross-encoder score against the
  original question. The answer step is `answer_question` with the frozen `m3-v1` prompt.
- **Tool calls are forced and checked:** `tool_choice: required` (`finish` makes that possible). An
  unknown tool or broken arguments go back to the model once with an error that says what was wrong;
  after that the run keeps the single-pass result. A repeated query or a search that adds nothing is
  reported to the model as such. All of these are counted.
- **LLM client:** one new method sends messages with tool definitions; its cache key covers messages,
  tools and tool choice and leaves the existing keys unchanged. LangGraph nodes are plain functions,
  so no LangChain chat model is used.
- **Shared code first:** search, rerank and evidence live today inside `create_app` closures that
  raise HTTP errors. They move to a plain `service.py` used by the API, the agent and the evaluation;
  the API keeps the lock and the status codes. This is its own change, before the agent.
- **Trace per step:** tool, arguments, new papers, tokens, milliseconds, stop reason. The web page
  shows it.
- **New dependency:** `langgraph` (1.3.6 today; it brings `langchain-core`). To check at build time:
  the vLLM flags that turn on tool calls for Qwen3.5, and that they do not change M3 outputs.

## Evaluation (to be fixed before the test run)

- **Questions:** a new test set, written the same way from papers no other set uses. The M3 test
  split has been used for several comparisons and its misses have now been read. Tuning uses the 50
  dev questions and the 100 answerable calibration questions (the dev slice alone has only 3 misses),
  then everything is frozen.
- **Three systems:** (a) the single pass; (b) **the same search budget without an LLM:** when the
  single pass abstains, BM25, dense and hybrid searches of the original question are pooled and the
  same cross-encoder picks the final 5; (c) the agent.
- **Primary:** citation recall on the answerable questions, c minus b, paired bootstrap 95% CI and
  randomization test. A gain over (a) alone could come from the larger pool, not from the agent.
- **Guardrail, reported next to the primary:** abstention on unindexed and trap questions.
- **Power:** if (b) already recovers most misses, few are left for the agent and the test may not be
  able to show a difference. Wins, losses and the recovery rate on what (b) missed are reported.
- **Secondary:** hit rate; faithfulness; searches and tool calls per question; fallbacks; latency
  p50/p95.
- A failure table: paper never found, found but not in the final 5, in the final 5 but not cited.

## Decisions (recommended, taken with the review)

1. **The local 4B model drives the agent.** Free, and it shows whether a small model can do it. Gemini
   Flash Lite as a second arm only if the local result is unclear, with the cost shown first.
2. **In-process tools for the evaluation.** The MCP server uses the same functions; one test checks
   that both give the same result.
3. **The model's own refusal starts the loop,** `check_evidence` advises, code limits stop it.
