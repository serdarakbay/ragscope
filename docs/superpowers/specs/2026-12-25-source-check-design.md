# Warn when the asked paper may be missing

Status: approved by the owner on 2026-12-25. Follows from `docs/FAILURES.md`. This version replaces the
first one (refuse after a yes/no check), which was never run.

## Problem

In 27 of 445 used questions the paper behind the question was not among the sources and the local model
answered from other papers (11 of 300 answerable, 16 of 66 unindexed). Two readings by LLMs agree that
the 16 do not answer the question asked. Of the 11, one of them found 5 fine and 4 arguable. So removing
such answers would remove useful ones too: the page keeps the answer and warns above it.

Already done, without any check: the page names the papers an answer is based on.

## Signals that compete

1. **check**: the local model gets the question and each cited abstract and says yes or no: does this
   abstract answer exactly this question? Warn if it says no to every cited abstract.
2. **details**: for each cited abstract the local model lists up to four specific things the question asks
   about and marks each as present or missing. Warn if every cited abstract misses at least one.
3. **reranker**: the best score of `Qwen/Qwen3-Reranker-0.6B` for the question and a cited paper. Warn
   below a cut, the highest that warns for at most 8 of the 278 right answers.

For comparison only: the score of the older reranker that is stored already. On these questions it warns
for 9 of the 27 at 8 of the 278.

## Rule (written before the first run)

1. **Used questions** (the 445, prompt `cite-check`): a signal passes if it warns for at least 14 of the 27
   answers from a different paper and for at most 8 of the 278 answers that cite the right paper (3%).
   Among those that pass, the one with the most of the 27 wins; on a tie, the one with fewer false alarms.
   If none passes, the work ends here and `docs/FAILURES.md` gets the negative result. No second wording.
2. **The winner once on the 297 questions of the confirmation set,** answered again with `cite-check`, the
   cut frozen. They were used before for other choices, so this is called "reused questions". It must warn
   for at least half of the answers from a different paper and at most 3% of the right ones, and for more of
   the first than of the second (exact two-sided binomial test, p below 0.05).
3. Only then the page shows the warning, for the local model only. Gemini would need its own measurement.

Reported apart: flagged unindexed questions, traps, added seconds. The word is "a different paper", never
"wrong answer".

## Result (2026-12-25): no warning

Used questions: check 2 of 27 and 0 of 278, details 14 and 200, reranker 14 and 8 (cut 4.75). Only the
reranker passed. Reused questions, once: 10 of 23 answers from a different paper (43%, below half) and 2 of
213 right ones. The rule is not met, so the page gets no warning (`docs/FAILURES.md`).
