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

## Does it point at the right sentence?

Measured on claims the judge already accepted for their source (`results/arxiv/prompt_judge.json`), so a
right sentence, or several, should exist. A seeded sample of 200 claims; the Gemma judge gets the title and
only the marked sentence and says whether it supports the claim. Compared on the same claims:

1. nearest sentence by the dense model (the proposal),
2. most shared words (no model),
3. a random sentence of the abstract (the floor).

Primary: supported share of 1 against 2, paired randomization test. If 1 is not better, the simpler 2 is
used. The share is shown in the README next to the feature. A claim that needs two sentences counts as
not supported, so the share is a lower bound.

## Not in this step

Marking several sentences, marking in the PDF, repairing or removing weak claims.
