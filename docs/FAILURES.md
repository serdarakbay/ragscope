# Where the answers go wrong

This page looks at the answers of the local model (Qwen3.5-4B) with the prompt the server uses for it
(`cite-check`), hybrid search with a dense weight of 0.5, and 5 sources per question. There are 445
questions: 300 answerable, 90 about papers that are not in the index, and 55 traps (questions with
one false detail).

**Read the numbers with care.** An LLM wrote the questions from paper abstracts, and the same questions
were used to choose the prompt. The mix of question types was set by hand. So the table shows where
this system fails, not how often it would fail for real users.

## What the rules find

Fixed rules on the stored answers made this table. Two rows use the verdicts of an LLM judge.

| What happened | Count | Share |
|---|---|---|
| Answerable, answered from a different paper | 11 of 300 | 3.7% |
| Not in the index, answered from a different paper | 16 of 66 | 24.2% |
| Not in the index, but screening found a paper that may answer it; answered | 14 of 24 | 58.3% |
| Trap, answered as if the false detail were true (LLM judge) | 7 of 55 | 12.7% |
| Paper missing from the 5 sources, refused | 11 of 300 | 3.7% |
| Paper among the 5 sources, but not cited | 0 of 278 | 0%, at most about 1.3% |
| Paper among the 5 sources, but refused | 0 of 278 | 0%, at most about 1.3% |
| Claim without a citation | 34 of 818 claims | 4.2% |
| Claim its cited source does not support (LLM judge) | 9 of 818 claims | 1.1% |

- **When search finds the paper, the model cites it,** in all 278 cases. The answer can still have flaws.
  "At most" is the upper end of the 95% interval.
- **When the paper is missing, the model refuses only half the time.** Search missed the paper for 22 of 300 questions.
  The model refused 11 of them, which is right, and answered 11 from other papers. For 7 of the 22 the
  paper was at rank 6 to 10; for 15 it was not in the first 10. On the final test it refused 6 of 18.
- **"A different paper" does not mean "wrong".** Another paper can answer the same question. The rules
  cannot see that. This is also why the 24 screened questions have their own row.
- **The traps get no conclusion here.** There are only 7, and some of the verdicts are doubtful: one
  of the questions contains leftover text from the prompt that wrote it.
- **A missing citation is not a false fact.** The judge counts a claim without a source as unsupported
  without looking at its content. The claims come from 200 answerable questions that were answered.

Every case is in `results/arxiv/failures.json`. `scripts/failures.py rules` makes it again.

## Four examples

A fixed seed picked one case from each of four rows.

**Answered from a different paper** (`answerable-2607.27487`). *"What are the primary challenges
associated with identifying anomalies in clinical data that tracks patients over time?"* The question
comes from the abstract of INCLAIR, which names sparse evidence, histories of unequal length and
costly explanations. INCLAIR was not in the first 10 results. The model answered from five other
papers on the topic. The question names no paper, so nothing told the model that one was missing.

**Not in the index, answered** (`unindexed-2202.10706`). *"What new method was developed to analyze
statistical independence within cyclic relational models?"* The paper behind it introduces relational
σ-separation and is not in the index. The model described E-separation for stochastic differential
equations and two more methods from related papers. None of them is about relational models.

**A citation that does not support the claim** (`answerable-2507.12547`). The answer says that the
"Just-in-Time" framework supports "the HSC". HSC comes from another of the five sources. The cited
abstract describes Just-in-Time but never mentions HSC. The model joined two papers in one sentence.

**Paper missing, refused** (`answerable-2510.03969`). *"What is the purpose of the C$^3$LLM framework in
the context of evaluating large language models?"* The paper is in the index and its abstract contains
the name, but it was not in the first 10 results. The refusal is right; the search is what failed.
(Later fixed by LaTeX/accent normalization in BM25; see `docs/EVAL_PROTOCOL.md`, section 13, where
hit@5 on LaTeX names rose from 0.482 to 0.917.)

## Causes the rules cannot see

An LLM assigned these causes from the question, the abstract behind it, the sources and the answer
(`scripts/failures.py causes`, Gemini 3.5 Flash-Lite, which wrote neither the questions nor the answers).
They describe the cases; they do not measure anything. The model was not told what the rules found, 30
right answers were mixed in as controls, and it answered twice with the causes in reverse order. A cause
counts only if both answers agree, which happened for 59 of 64 cases. One of the 30 controls got a cause.

| Cause | Answerable, different paper (11) | Not in the index (16) | Trap (7) |
|---|---|---|---|
| Similar paper mistaken for the asked one | 9 | 16 | 2 |
| Another paper answers it equally well | 1 | 0 | 0 |
| Unclear, or nothing went wrong | 0 | 0 | 4 |
| The two answers disagree | 1 | 0 | 1 |

A second LLM read the 27 cases without these labels. For the 16 questions about papers that are not in the
index the two agree: none of the answers fits the question, because a similar paper was taken for the asked
one. For the 11 answerable questions they do not: the second reader found 5 answers fine as asked, 4
arguable and only 2 wrong, mostly because the question names no paper ("the proposed framework"). So
the clear failure is the first group. For 4 of the 7 traps the first model sees no clear error,
another reason to draw no conclusion from them.

## What was tried

The largest group is one pattern: the paper behind the question is missing and the model answers from
others (27 cases, rows 1 and 2). Two attempts did not solve it. The `cite-check` prompt tells the model to
compare every detail of the question with the sources, but it refuses 75.8% of the questions in row 2,
the same as the first prompt. The evidence gate removes wrong answers, but on its own test it refused
30% of the answerable questions, so it is off by default.

Then three signals competed for a warning above the answer (`scripts/source_check.py`, rule written
first). A signal had to warn for at least half of the 27 and for at most 3% of the 278 right answers:

| Signal | Warned, different paper (27) | Warned, right paper (278) |
|---|---|---|
| The local model says yes or no: does this abstract answer exactly this question? | 2 | 0 |
| The local model lists the details of the question and marks what is missing | 14 | 200 |
| Score of Qwen3-Reranker for the question and the best cited paper | 14 | 8 |

So the model that takes a similar paper for the asked one does not notice it when asked again. The
reranker score passed and was tried once on 297 reused questions with its cut frozen: it warned for 10
of 23 answers from a different paper and for 2 of 213 right ones. That is few false alarms, but less than
the half the rule asks for, so **the page shows no warning**. Instead it names the papers an answer is
based on, above the answer, so that a reader can see that it is about another paper.

In M6, adding a scope rule (`cite-check-scope`) to the local 4B model showed no clear drop in
extra-paper citations (`28/222` vs `30/222`, exploratory). A larger local model (`qwen3.5:9b`)
helped (`18/222`), but cannot share 8 GB VRAM with preloaded retrieval models. On 240 unseen
answerable questions in Round 2 (confirmatory), local 4B (`cite-check`) still had `17` wrong
answers (`11/225` when the paper was retrieved, `32/225` extra-paper citations, `9/15`
gold-missing refusals), while Gemini Flash Lite (`cite-rule`) cut wrong answers to `2` (`0/225`
when retrieved), cut extra-paper citations to `6/225`, and refused `12/15` missing-gold
questions (at the cost of `3/225` unnecessary refusals and an API key). Local 4B remains the
default; Gemini now uses `cite-rule`.
