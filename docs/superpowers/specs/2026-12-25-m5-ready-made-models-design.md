# M5: two ready-made models for the search

Status: approved by the owner on 2026-12-25.

## Why

The tuned `bge-base` gained nothing on questions by other writers. A diagnosis of the untuned hybrid on
the 211 specific LitSearch questions written by authors (recall@5 0.725) found 58 misses: for 42 the
right paper is in the top 100 of BM25 or dense search, for 16 it is not. Other fusion weights gain
nothing. So the room is in ordering the candidates, and some in a better first stage.

## Systems

| | First stage | Order |
|---|---|---|
| today | BM25 + `bge-base-en-v1.5`, weight 0.5 | as fused |
| specter3 | BM25 + `allenai/specter3-base` (0.6B, Apache-2.0), weight 0.5 | as fused |
| today+rerank | as today | `Qwen/Qwen3-Reranker-0.6B` (Apache-2.0) over the top 50 |
| specter3+rerank | as specter3 | the same reranker over the top 50 |

Both models get the instruction from the SPECTER3 card: "Given a query, find relevant scientific papers
using their title and abstract." Exact search. No other setting is tried.

## Rule (written before the first run)

1. **Choose** on the 351 LitSearch questions rewritten by GPT-4: the system with the highest recall@5 on
   the 231 specific ones. It must beat today by at least 0.03 there and lose no more than 0.02 recall@20
   on the 120 broad ones. If none does, today's system stays and the work ends here.
2. **Guard** for that system only: the 378 used arXiv questions (hit@5) and the BEIR dev splits
   (nDCG@10). It may lose no more than 0.02 on any of them.
3. **Confirm once** on the 211 specific questions written by authors: recall@5 against today, paired
   bootstrap 95% CI and randomization test. "Search is better for questions by people" may be said only
   if the CI is above 0.
4. Before it becomes a default: latency and memory next to the local generator, shown to the owner.
   Changed on 2026-12-26, before the guard's result: it becomes an option, not the default
   (`docs/EVAL_PROTOCOL.md`, section 8).

## Step 1 result (2026-12-25): SPECTER3

The LitSearch questions rewritten by GPT-4 (`results/arxiv/models_choose.json`); today's hybrid finds 0.571
of the specific and 0.573 of the broad ones.

| System | Specific, recall@5 (231) | Broad, recall@20 (120) |
|---|---|---|
| **specter3** | **0.636, +0.065 [+0.024, +0.108]** | 0.639, +0.067 [0.000, +0.136] |
| today+rerank | 0.604, +0.032 [-0.013, +0.078] | 0.640, +0.067 [+0.028, +0.113] |
| specter3+rerank | 0.621, +0.050 [+0.002, +0.100] | 0.706, +0.134 [+0.072, +0.199] |

By the rule `specter3` goes on. The reranker helps most on broad questions; it was not what the rule asks
for and is not pursued here.

## What must be said with the result

- The 211 questions were looked at before: today's system was measured and 25 of its misses were read.
  The new models were not run on them before step 3, but they are not untouched.
- LitSearch papers (ACL, ICLR) may be in SPECTER3's training data as papers; its authors used LitSearch
  as a test set only, according to their report as read by an agent; not checked by hand.
