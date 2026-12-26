# M5: show the sentence behind a citation

Status: proposed, waiting for the owner's choice of the look.

## Goal

A reader clicks `[1]` in an answer and sees at once which sentence of the abstract it leans on, instead
of reading the whole abstract. The mark says "closest sentence", not "proof": similarity is not support.

## How

- The server splits the answer into sentences (`eval/coverage.py`) and each cited abstract too. For every
  pair of answer sentence and cited source it takes the abstract sentence whose vector is nearest,
  with the dense model that is loaded anyway. No LLM call, no new model.
- `/ask` returns `evidence`: a list of `{sentence, n, start, end, score}`; `sentence` is the index of the
  answer sentence, `start` and `end` are positions in the abstract of source `n`. Existing fields stay.
- Below a minimum score nothing is marked and the page says that no single sentence matches. The minimum
  is chosen on questions used before.
- BM25-only servers have no dense model: they return no `evidence` and the page behaves as today.
- The time appears in `timings_ms` as `evidence`.

## Does it point at the right sentence? (changed on 2026-12-25, before any run)

`scripts/evidence_quality.py`. 60 used questions by a fixed seed, one cited sentence of each stored
`cite-check` answer. The Gemma judge first says whether the whole abstract supports it; only those that
pass are used. Then it judges every sentence of the abstract on its own, with the title. So one set of
labels scores every way of choosing:

1. nearest sentence by the dense model (what the page does),
2. most shared words (no model),
3. a random sentence, exact from the labels.

Claims that the title alone supports are left out, because any sentence would pass. Claims that no single
sentence supports are counted apart: they need more than one.

- **Rule:** the page keeps the dense model if it is at least as good as shared words; otherwise the
  simpler way replaces it. If the two differ by less than 5 points, 60 more questions are added once.
- **Minimum score:** the lowest cut at which 90% of the marks shown on one half of the questions are right,
  reported on the other half together with the share of claims that still get a mark. If no cut reaches
  90%, 0.6 stays and no accuracy is claimed.
- It is agreement with the Gemma judge, not correctness, and it is said that way.

### First 60 questions (2026-12-25)

58 claims were accepted; for 3 the title alone was enough, which leaves 55. The marked sentence supports the
claim for 0.782 with the dense model, 0.818 with shared words and 0.130 for a random sentence. For 7
claims no single sentence is enough; without them it is 0.896 and 0.938. The two ways differ by 2 claims
(4 against 2), less than 5 points, so 60 more questions are added, once, as the rule says.

### With the 60 more questions (2026-12-26, final)

117 accepted claims, 3 of them supported by the title alone, which leaves 114. The marked sentence supports
the claim for 0.763 with the dense model, 0.798 with shared words and 0.120 for a random sentence; for 19
claims no single sentence is enough, without them it is 0.916 and 0.958. By the rule shared words replace
the dense model. The difference is small: the two verdicts differ for 8 claims, 6 for shared words and 2 for
the dense model (exact McNemar p = 0.29, computed afterwards), so this does not show that shared words are
better. A dense cut of 0.891 reached 90% on the first half (26 of 28) but only 0.767 on the other half, with
30 of 57 claims marked. It did not hold, so no accuracy is claimed for the minimum score.

### What the page does now (2026-12-26)

The page shows the sentence with the most shared words and says so; "How" above describes the first version.
Differences from it: no dense model, so BM25-only servers return `evidence` too, and `score` is the share of
the claim's words that the sentence has. Below 0.3 the citation stays a plain link to the paper. With 0.3, 112
of the 114 claims get a mark and 0.813 of those are right, but 0.3 was chosen on these same claims, so that
is not a measured accuracy. Known limits: words of three letters or fewer (RAG, QA) and word endings are
ignored, and an answer in another language than the abstract mostly gets no mark.

## Not in this step

Marking several sentences, marking in the PDF, repairing or removing weak claims.
