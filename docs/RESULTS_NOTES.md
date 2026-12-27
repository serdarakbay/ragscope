## Findings (M1, written by hand from the tables below)

1. **Dense beats BM25 on all three datasets**, by the most on FiQA (+0.15 nDCG@10), where questions
   and answers use different words. The base-size models are significantly better than BM25
   everywhere after Holm correction; bge-small is not on SciFact or NFCorpus.
2. **Weighted hybrid fusion is the best configuration on all three datasets** (dense weight 0.7,
   picked on dev). RRF gives equal weight to both lists, so on FiQA, where BM25 is far weaker than
   dense, RRF (0.378) ends up below dense alone (0.40). Against the best dense model alone the gain is
   small (+0.008 to +0.021) but holds on all three, in a test done afterwards (table below).
3. **Negative result: cross-encoder reranking hurt.** Reranking the top 50 of hybrid RRF lowered
   nDCG@10 on every dataset with both models. Significant after Holm: MiniLM-L6 on SciFact
   (−0.045), bge-reranker-base on NFCorpus (−0.042) and FiQA (−0.030); the other three drops are
   not significant. We checked that this is not a numerical artifact: fp16 and fp32 scores rank
   candidates almost identically (Spearman ≥ 0.999), and switching from sigmoid scores to raw
   logits removed score ties but changed no metric.
   *Hypothesis, not tested here:* both rerankers are trained on MS MARCO web queries, while these
   datasets are scientific claims, nutrition/medical and financial QA; and the hybrid first stage
   is already strong. A standard check would be reranking BM25's top 100 (the usual BEIR setup) to
   compare with published numbers.
4. **Latency.** Stable picture: BM25 < 1 ms per query; dense retrieval about 25–45 ms (query
   encoding plus a Qdrant HTTP call); reranking adds about 60 ms (MiniLM-L6) or about 220 ms
   (bge-reranker-base) for 50 candidates. Differences of about 10 ms between dense models are not
   meaningful on this laptop (GPU power states, Windows scheduling).
5. **Reproducibility.** Re-running all 12 dev configs reproduced every metric exactly.
