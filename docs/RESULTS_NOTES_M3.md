## Findings (M3 rewriting, written by hand from the tables below)

1. **Negative result: rewriting did not beat the best system without it.** `hybrid_weighted`
   without rewriting is not significantly improved by any mode on any dataset. Rewriting stays
   off by default.
2. **SciFact: no effect.** None of the 9 primary comparisons is significant.
3. **NFCorpus: one gain and one loss in the primary set, both on BM25.** multi_query +0.023 [+0.011, +0.035],
   HyDE −0.048 [−0.074, −0.021].
4. **FiQA: rewriting hurts.** 6 of the 9 primary comparisons are significantly worse (every
   rewrite and every HyDE run) and none is better. The largest drop is HyDE on
   `hybrid_weighted`, 0.422 to 0.304.
5. **Exploratory only:** behind a cross-encoder, multi_query gives small gains on FiQA (+0.008
   MiniLM, +0.011 bge-reranker) and HyDE on SciFact (+0.014 MiniLM). These configs were not in
   the pre-registered primary set.

*Hypothesis, not tested here:* the rewriter is a 4B model, and its invented passages may drift
away from the wording of financial forum answers.
