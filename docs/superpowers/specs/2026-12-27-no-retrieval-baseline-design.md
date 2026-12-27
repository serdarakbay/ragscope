# Does retrieval help? The same model with and without the papers

**Status: approved on 2026-12-27; this text was committed before any answer or verdict existed.**

## Why

Everything measured so far says whether an answer matches its sources and whether the right paper is found. Nothing
says whether the answer is *right*, or whether the model would have known it without a search. This measures both.

## What is compared

240 answerable questions of the final prompt test (`results/arxiv/prompt_final.json`), used before, so the result is
**exploratory**. Each was written by Gemma from one abstract, which favours retrieval; the result only holds for
questions about specific papers in the index.

| Arm | Model | Sees |
|---|---|---|
| RAG | local Qwen3.5 4B (stored `cite-check` answers, nothing new) | question and 5 abstracts |
| No retrieval | the same model | question only |
| Stronger model, no retrieval (reported only) | Gemini 3.5 Flash Lite | question only |

Prompt without retrieval, fixed here: "Answer the question about a research paper from your own knowledge, in at most
three sentences. If you do not know the answer, reply exactly: I do not know." Temperature 0, one request at a time.

## Scoring

Gemma 4 31B gets the question, the abstract the question was written from, and one answer, and replies with one word:

- `correct`: gives the main fact the abstract gives for this question and contradicts nothing in it;
- `wrong`: gives another answer, or contradicts the abstract;
- `none`: gives no answer.

Citation marks are removed, the arms are mixed in seeded random order, and the judge is not told which arm it sees.
Faithfulness is not used: an answer without sources would fail it by definition.

## Check of the judge first

On questions of the confirmation set, not on the 240:

- 100 answers that must be `wrong`: 50 stored answers with one number or direction changed (`judge_probe.alter`), and
  50 answers that belong to another question;
- 50 that must be `correct`: written by Flash Lite with the right abstract in front of it.

It passes with at least 90 of 100 and 45 of 50. If it fails, the experiment stops and **no score is published**, only
the failure. The judge prompt may be changed before this check, on dev questions, and not after it.

*Trial on 32 dev items (2026-12-27, before the check):* all 16 stored answers were judged `correct` and all 6 answers of another
question were not. Of 10 changed answers 5 were called `correct`. In 3 of them only the number of a list item had been
changed ("1." to "3."), which is no error; the change now skips those numbers. In the other 2 a side detail had been
reversed, so the judge prompt now asks to compare every number, name and direction.

*Second trial (all 36 usable dev answers, same day):* 22 of 24 changed answers were called `wrong`, and so were 5 of the 36 stored
ones. So the sharper prompt is stricter with answers that mix in details of other papers, which only answers with
retrieval can do: it errs against retrieval. It is kept, and nothing is changed from here on.

## Rule

- **Primary:** share of `correct`, RAG minus no retrieval with the same model, over all 240 (`wrong`, `none` and unreadable
  count as not correct). Paired bootstrap 95% CI and randomization test. "Retrieval helps" only if the CI is above 0.
- **Reported next to it:** `wrong` and `none` for each arm; the 18 questions whose paper was not among the 5 sources; vague
  questions apart (those matching `the (proposed|presented|suggested|new|introduced) (method|approach|model|framework|system)|this (study|paper|work|research)`),
  because nobody can answer those without the paper; the stronger model.
- 240 questions give an interval of roughly plus or minus 7 points.
- Run once. Any outcome is reported, also "no difference".

## Cost

No paid API. New answers: 240 on the laptop GPU, 290 on the free Flash Lite tier (500 a day). Judge: 870 short calls on
the free Gemma tier, about 40 minutes at its limits, hours if it is as busy as on 2026-12-26.

## Left out

Other retrievers, other local models, partial credit, unindexed and trap questions.
