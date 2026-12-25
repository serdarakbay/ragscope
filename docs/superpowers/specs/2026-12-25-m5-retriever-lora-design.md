# M5: LoRA on the dense retriever

Status: pilot approved by the owner on 2026-12-25. The full run needs a new approval.

## Why the retriever and not the generator

- One prompt rule already lifted the local generator to 0.952 faithfulness and 0.96 citation coverage
  (`2026-12-24-m5-lora-design.md`). A LoRA has little left to add there. That plan is on hold.
- Dense search is the weaker half of the hybrid: hit@5 on 139 used arXiv questions is 0.777 for
  `bge-base-en-v1.5`, 0.849 for BM25 and 0.942 for both together. On the 239 confirmation questions
  the hybrid finds 0.891.
- Retrieval needs no generator and no judge to be measured, so the final test can be large.

## Pilot (rule written before the first run)

- **Data:** the answerable questions of `train_set.jsonl` with the abstract each was written from.
  Their papers are in no other question set. A tenth of the papers is held out as a sanity check.
- **Hard negatives:** 4 per question, 2 from the top 20 of BM25 and 2 from the top 20 of the untuned
  model. Left out: papers behind any evaluation question, and near-copies of the right abstract
  (cosine over 0.95).
- **Training:** LoRA rank 32 on `bge-base-en-v1.5`, in-batch plus hard negatives, 5 epochs, one
  setting, no search over settings. Runs on the local GPU.
- **Measurement:** the whole corpus (200K) is encoded again and searched exactly for both models.
  The fusion weight is chosen for each model on the 139 questions (highest hit@5, then MRR@10, then
  nearest to 0.5), and both hybrids are compared on the 239.
- **Go** if hit@5 of the tuned hybrid is at least 0.02 above today's on the 239. Otherwise stop and
  report the result. All of these questions were used before, so the numbers are no test result.

## Pilot result (2026-12-25): go, narrowly

661 training questions, exact search over the whole corpus, weight 0.5 chosen for both models
(`results/arxiv/retriever_pilot.json`). On the 239 questions:

| | hit@5 | MRR@10 |
|---|---|---|
| Dense alone, untuned | 0.782 | 0.711 |
| Dense alone, tuned | 0.883 | 0.830 |
| BM25 | 0.854 | 0.802 |
| Hybrid, untuned | 0.891 | 0.842 |
| Hybrid, tuned | 0.916 | 0.874 |

The dense model gains a lot, the hybrid little: +0.025 hit@5 [0.000, +0.054], 9 papers found only by
the tuned hybrid and 3 only by the untuned one. That passes the rule (0.02), but the interval touches
0, so it is a reason for the larger test and not evidence of a gain.

Seen on the side: untuned dense search finds 0.813 on the 139 questions when it is exact, against 0.777
through the Qdrant index. The hybrid is the same both ways (0.942 and 0.891).

## BEIR check (2026-12-25): failed

nDCG@10 on the dev splits, exact search, hybrid at weight 0.5 (`scripts/check_beir.py`). The rule was
to stop if dense or hybrid loses more than 0.02 on any set.

| Set | Dense, untuned to tuned | Hybrid, untuned to tuned |
|---|---|---|
| SciFact | 0.771 to 0.751 (-0.019) | 0.775 to 0.763 (-0.012) |
| NFCorpus | 0.344 to 0.330 (-0.014) | 0.350 to 0.340 (-0.010) |
| FiQA | 0.421 to 0.386 (**-0.035**) | 0.399 to 0.378 (**-0.021**) |

Every 95% CI is below 0. The model got better at finding abstracts for questions written the way the
training questions were, and worse at everything else. So the pilot model does not go to the final test.

## Second and last attempt: a weaker adapter (rule written before the run, 2026-12-25)

Made after seeing the failure above, and reported as such. No new training: the weights are set
between the base model (0) and the tuned one (1).

1. Try strength 0.7, 0.6, 0.5, 0.4, 0.3 on the BEIR dev splits, from the top, and take the first where
   neither dense nor hybrid loses more than 0.015 nDCG@10 on any set. The margin under 0.02 is for
   the choice itself.
2. Only that model encodes the arXiv corpus. Same gate as the pilot: hybrid hit@5 at least 0.02 above
   the untuned hybrid on the 239 questions, weight chosen on the 139.
3. If both hold: the final test on the 1,000 new questions and the BEIR test splits (no loss over 0.02),
   each once. If not: the untuned model stays, the result is reported, no third attempt.

### Result (2026-12-25): both gates passed at strength 0.7

BEIR dev, nDCG@10 change (`results/arxiv/retriever_scaled_beir.json`); 0.7 was the first strength tried:

| Set | Dense | Hybrid |
|---|---|---|
| SciFact | -0.002 | -0.003 |
| NFCorpus | -0.007 | -0.006 |
| FiQA | -0.011 | -0.013 |

The 239 arXiv questions, weight 0.5 chosen for both (`results/arxiv/retriever_scaled.json`):

| | hit@5 | MRR@10 |
|---|---|---|
| Dense alone, untuned | 0.782 | 0.711 |
| Dense alone, strength 0.7 | 0.891 | 0.842 |
| Hybrid, untuned | 0.891 | 0.842 |
| Hybrid, strength 0.7 | 0.916 | 0.870 |

Hybrid +0.025 [0.000, +0.050], 8 papers found only by the tuned hybrid, 2 only by the untuned one: the
same gain as at full strength, with a smaller loss on FiQA (dense -0.011 instead of -0.035, hybrid
-0.013 instead of -0.021). So the final test takes place (`docs/EVAL_PROTOCOL.md`, section 8).

## LitSearch: does the gain survive questions by other people? (rule written before the run, 2026-12-25)

One LLM wrote the training questions and the test questions, so the gain could be its style. LitSearch
(https://arxiv.org/abs/2407.18940, ODC-By) has 64,183 ACL and ICLR papers and 597 literature
questions: 246 written by the papers' authors, 351 rewritten by GPT-4 from citations.

- **Systems:** as in the final test: exact search, title and abstract, hybrid at weight 0.5, the
  untuned model against the tuned one at strength 0.7. Nothing is tuned here.
- **Metric:** the benchmark's own: recall@5 for specific questions, recall@20 for broad ones.
- **Primary:** the 211 specific questions written by authors, recall@5 of the hybrid, paired bootstrap
  95% CI and randomization test. The other groups and dense search alone are reported next to it.
- **Reading, fixed now:** CI above 0: the gain carries over to other writers. CI includes 0: not shown.
  CI below 0: the gain is tied to the question style.
- **Effect on the default:** the same limit as for BEIR. If the hybrid loses more than 0.02 on the
  primary, the tuned model does not become the default, whatever the 1,000 questions say. A gain here
  does not replace the final test. This only adds a condition to `docs/EVAL_PROTOCOL.md`, section 8.
- **Leakage:** LitSearch questions whose paper has the title of a training paper are left out.

### LitSearch result (2026-12-25): the gain is not shown for other writers

Recall@5 (specific) and recall@20 (broad), `results/arxiv/retriever_litsearch.json`. No question had to
be left out. BM25 finds 0.630 of the author-written specific questions; the paper reports 0.626, so the
setup matches.

| Questions | n | Dense, untuned to tuned | Hybrid, untuned to tuned | Hybrid difference [95% CI] |
|---|---|---|---|---|
| **Authors, specific (primary)** | 211 | 0.630 to 0.630 | 0.725 to 0.711 | **-0.014 [-0.052, +0.024]**, p = 0.64 |
| Authors, broad | 35 | 0.600 to 0.543 | 0.543 to 0.629 | +0.086 [0.000, +0.200] |
| GPT-4, specific | 231 | 0.522 to 0.485 | 0.571 to 0.561 | -0.011 [-0.048, +0.026] |
| GPT-4, broad | 120 | 0.555 to 0.513 | 0.573 to 0.544 | -0.029 [-0.087, +0.025] |

By the reading fixed above: **not shown**. The loss is inside the limit of 0.02, so the final test still
takes place. But the dense model gained 0.11 hit@5 on the 239 arXiv questions and nothing here. The
two tests differ in the writer of the questions and in the corpus, so this does not prove which of the
two the gain is tied to; it does mean that a gain on the 1,000 Gemma questions may not be claimed for
questions by people.

## If the pilot passes (needs approval)

More training questions, the index rebuilt, and one final test on about 1,000 new questions: tuned
against untuned hybrid, hit@5, paired bootstrap 95% CI and randomization test. The tuned model becomes
the default only if the CI is above 0, the Holm-adjusted p is below 0.05 (`docs/EVAL_PROTOCOL.md`,
section 8) and no BEIR set loses more than 0.02 nDCG@10.

## Known limits

Gemma wrote the training and the test questions from abstracts, so part of a gain may be her style.
The BEIR sets are the check outside that style. Some misses cannot be fixed: the question names
nothing to search for.
