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

## If the pilot passes (needs approval)

More training questions, the index rebuilt, and one final test on about 1,000 new questions: tuned
against untuned hybrid, hit@5, paired bootstrap 95% CI and randomization test. The tuned model becomes
the default only if the CI is above 0 and no BEIR set loses more than 0.02 nDCG@10.

## Known limits

Gemma wrote the training and the test questions from abstracts, so part of a gain may be her style.
The BEIR sets are the check outside that style. Some misses cannot be fixed: the question names
nothing to search for.
