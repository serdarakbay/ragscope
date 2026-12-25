# A second check: does the cited paper answer this question?

Status: approved by the owner on 2026-12-25. Follows from `docs/FAILURES.md`.

## Problem

In 27 of 445 used questions the paper behind the question was not among the sources and the local model
answered from other papers (11 of 300 answerable, 16 of 66 unindexed). The prompt already asks it to
compare the question with the sources. The evidence gate refuses too much.

## Check

After an answer that cites something, the same local model gets the question and each cited abstract, one
at a time, and says yes or no: does this abstract answer exactly this question? If it says no to every
cited abstract, the answer is replaced by the refusal. One wording, no threshold.

## Rule (written before the first run)

1. **Used questions** (the 445, prompt `cite-check`): it must remove at least half of the 27 answers from
   a different paper and at most 3% of the answers to answerable questions that cite the right paper. If
   not, the work ends here and the negative result goes into `docs/FAILURES.md`. No second wording.
2. **One run on the 297 confirmation questions,** answered again with `cite-check`. They were used before
   for other choices, so this is called "reused questions", not a confirmation. Reported: answers from a
   different paper removed, right answers lost, exact McNemar test on right against wrong decisions, added
   seconds per question. With about 20 such errors only a large effect can show.
3. It becomes the server's default only if step 2 removes more wrong answers than right ones with p below
   0.05 and loses at most 3% of the right ones. Compare: the reweighted gate removed 12 wrong and 31 right
   answers.

"A different paper" may still answer the question, so some of the removed answers may have been fine.
