# Evaluation protocol

How the arXiv answer set is built, and how answers are scored.
Prompts carry a version string (`m3-v1`); changing a prompt means a new version.

## 1. Answer set (`ragscope build-answer-set`)

Config: `configs/arxiv/answer_eval.yaml` (fields not listed there take the defaults in
`src/ragscope/config.py`). Code: `src/ragscope/eval/answer_set.py`.

### Item types

| Type | Count | Source | Gold | Intended behaviour |
|---|---|---|---|---|
| `answerable` | 240 | random indexed paper | that paper | answer and cite it |
| `unindexed` | 40 | paper that matches the category filter but is not in the index | none | abstain |
| `trap` | 20 | indexed paper, one concrete detail changed in the question | none | abstain |

- All draws use seed 42. `answerable` and `trap` papers are one draw from the sorted
  index ids, so the two sets never share a paper.
- `unindexed` papers are a reservoir sample over the whole Kaggle metadata zip
  (categories cs.CL, cs.LG, cs.AI, cs.IR, minus the indexed ids). The sample is cached in
  `cache/`, keyed by the indexed ids, n and seed.

### Question generation

One question per paper, written by `gemma-4-31b-it` (Gemini API, free tier, thinking set to
`minimal`) from the paper's abstract. Temperature 0, `max_tokens` 512.

- `answerable` and `unindexed` use the question prompt: one question answerable from the
  abstract alone, paraphrased, no copied phrases.
- `trap` uses the trap prompt: a question that looks like it is about the paper but changes
  one concrete detail (dataset, number or method), so the abstract no longer answers it.

The exact prompts are `QUESTION_PROMPT` and `TRAP_PROMPT` in `answer_set.py`. The first line
that is not a label ("Question:") or a preamble is the question. An item with no usable line
is kept and marked `fallback`; fallbacks are counted and never scored.

### Screening of unindexed questions

An `unindexed` question could still be answered by some other indexed paper. Each one is run
through the serve pipeline (rewrite `none`), and the judge model (same Gemma) is asked, for
each of the top 3 hits, whether that abstract answers the question (`SCREEN_PROMPT`, yes or
no). One "yes" marks the item `flagged`. Flagged items stay in the set, but their abstention
rate is reported apart (`unindexed_flagged`): abstaining is not clearly the right answer there.
Flagged count: **8 of 40** unindexed items (7 test, 1 dev).

### Leakage rule (`max_jaccard`)

A question that copies the abstract makes retrieval easy and says little about paraphrase.
For every item the builder stores the token Jaccard between question and source abstract
(lowercase `\w+` word sets).

The threshold was fixed before any test answer existed (DECISIONS, M3): Tukey's upper fence,
Q3 + 1.5 × IQR, over the parsed dev items of all types, quartiles by `numpy.percentile`
(linear), rounded to 4 decimals. Test items above it are dropped by the answer runner.
Value: **0.1799** (50 parsed dev items). Items dropped: **3 of 250 test items** (1 trap,
2 unindexed; no answerable item).

### Dev / test split

50 items go to `dev`, split across the types in proportion to their size (largest remainder),
seeded. The dev slice is used to fix `max_jaccard` and to tune the answer prompt. Every reported
answer metric comes from the `test` slice only.

Outputs: `data/processed/arxiv/answer_set.jsonl` (one item per line) and
`results/arxiv/answer_set_stats.json` (counts by type and split, Jaccard quantiles, flagged,
fallbacks, prompt version and models).

The built set (2026-12-17): 300 items, 0 fallbacks. Test 250 (200 answerable, 33 unindexed,
17 trap), dev 50 (40 answerable, 7 unindexed, 3 trap). Question–abstract Jaccard median 0.0805,
max 0.2154. The rule gives `max_jaccard` = 0.1799, which drops 3 of the 250 test
items (1 trap, 2 unindexed, no answerable one), so 247 questions are answered.

## 2. Answers and metrics (`ragscope eval-answers`)

Retrieval is the serve pipeline with rewrite `none`. The top 5 documents (`k_context`) are the
sources, numbered `[1]`–`[5]` as in `/ask`. Two generators answer every test question: the
local model (`qwen3.5-4b-awq` on vLLM) and Gemini (`gemini-3.5-flash-lite`). An answer that contains
"Not enough evidence in the corpus." (case, spacing and punctuation ignored) is an abstention.

| Metric | Over | Definition |
|---|---|---|
| hit rate | answerable | gold doc is among the 5 sources |
| citation recall | answerable | gold is cited and the answer does not abstain |
| citation precision | answerable answers with a valid citation | share of cited docs that are gold |
| abstention rate | each type, flagged unindexed apart | share of answers that abstain |
| uncited rate | all answers | neither abstains nor cites |

Latency is recorded per answer. Local and Gemini latency are not comparable (local GPU vs
remote API with retries), and the report says so.

## 3. Faithfulness (`ragscope judge-answers`)

Code: `src/ragscope/eval/faithfulness.py`.

1. Each non-abstaining answer is split into claims by the judge model. A claim keeps only the
   `[n]` citations the answer itself wrote.
2. Each claim is judged against the title and abstract of the sources it cites: supported or
   not. A claim with no valid citation is unsupported without a call.
3. The judge never sees which generator wrote the answer; each generator's claims are
   judged in a separate run, in one seeded random order.
4. Unparseable verdicts are stored as `None`, counted, and left out.
5. Faithfulness of an answer = supported claims / judged claims. The two generators are
   compared on the questions both answered, with a paired bootstrap CI.

**NLI check.** `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` scores each claim
against each cited source (source as premise, claim as hypothesis). The maximum entailment
probability over the cited sources counts as entailed at >= 0.5.

## 4. How far to trust the judge

The faithfulness table is printed only next to these three checks (`results/arxiv/`).

**Planted errors** (`scripts/judge_probe.py`). 50 accepted claims get a source from another question
and 50 get one changed number or direction word. The share the judge and the NLI model reject shows
whether they can say no at all. Planted errors are easier than real ones.

**A stronger model** (`ragscope cross-check`). `gemini-3.8-flash`, with thinking on, judges 300 claims
again, with a hard budget of 394,000 tokens (150 TL). The judge accepts nearly every claim, so a
random sample would hold almost none of the cases that test it. Claims are drawn from two strata,
fixed on 2026-12-24 before the run:

- **hard:** the judge said no, or the NLI model disagrees with the judge; all of them are taken;
- **easy:** all other claims; a random sample fills up to 300.

The report weights each claim by the size of its stratum, gives the disagreement count per stratum
with an exact 95% CI, and how often the stronger model says no when the judge says yes.

**NLI.** The agreement of the judge with the NLI model above, over all cited claims.

## 5. Evidence gate (`ragscope calibrate-gate` / `eval-gate`)

The gate scores the retrieved evidence before generation and abstains without an LLM call when the
score is below a fixed threshold.

1. **Calibration set.** 200 questions (100 answerable, 60 unindexed, 40 trap) with no paper shared
   with the M3 set. Flagged unindexed questions are left out of the fit.
2. **Candidates.** Top reranker score over the 5 sources, top1−top2 margin, dense/BM25 top-10
   overlap, and a logistic regression over the three. The lowest AURC wins; the logistic AURC is
   5-fold cross-validated.
3. **Threshold.** The widest coverage with calibration risk at most 0.10; if there is none, the
   lowest-risk point, and the report says so.
4. **Freeze.** Signal, weights, threshold and the calibration set's hash are committed in
   `configs/arxiv/gate.yaml` before the test split is run.
5. **Test.** Model only, gate only and gate then model are compared on the M3 test split, with
   paired bootstrap CIs against model only. Flagged questions are reported apart.

## 6. Run-to-run variance (`ragscope variance`)

The same questions are answered 3 times per setting at temperature 0. Each repeat has its own
cache key, so repeats are real generations. Reported: the share of questions whose answer text,
abstain decision or cited set is not the same in all runs.

## 7. Confirmation set (written on 2026-12-24, before the set existed)

Three choices were made on questions that have been looked at. Each is tested once on new questions:
`configs/arxiv/confirm_set.yaml`, 240 answerable, 40 unindexed and 20 trap (the M3 mix), from papers
of no other set, with the M3 prompts and `max_jaccard`. Flagged unindexed questions are reported
apart. The three p-values get a Holm correction.

1. **Fusion weight.** Dense weight 0.5 against the current 0.7, `bge-base`, no reranker. Primary:
   hit@5 on the answerable questions, paired randomization test. If 0.5 wins, it becomes the arXiv
   server default.
2. **Reweighted gate** (threshold 0.434, signals and weights as frozen, retrieval at the 0.7 it was
   calibrated on) in front of the local model. A gate can only remove answers, so fewer errors than
   the model alone proves nothing. Primary: errors among the answers it removes, against removing
   the same number of answers at random (exact hypergeometric test). Reported next to it: how many
   answerable questions whose paper was found it refuses.
3. **Agent.** Against the no-LLM control with the same search budget (agent design, M5), with the
   retrieval setting that test 1 leaves in place. Primary: citation recall on the answerable
   questions, paired randomization test. Agent prompts and limits are frozen before this run.

**Written after tuning and before test 3 (2026-12-24).** The agent is frozen as `agent-v2` with
`configs/arxiv/agent.yaml`, on `serve.yaml` (dense weight 0.5, from test 1). It was tuned on questions
used before: the calibration set and the M3 test split. There the single search already cites the
right paper for 92% of the 300 answerable questions, and the model abstains on only 13 of them, so
little is left to win: agent and no-LLM control ended 1 question apart. Test 3 can therefore hardly
show a difference between the two, and "no difference found" is the expected outcome. What both gain
over the single search is reported as well, together with its price: on the tuning questions both
answered more of the questions they should refuse.

## 8. Final set (written on 2026-12-25, before its questions were read)

`configs/arxiv/final_set.yaml`: 1,000 answerable, 40 unindexed and 40 trap questions from papers of no
other set. Two choices are tested on it, each once. The two primary p-values get a Holm correction; if
the retriever test does not take place, there is only one. Both tests use fusion weight
0.5, which `configs/arxiv/final_frozen.yaml` fixes for the search of test 2.

**Rule for a new default (added on 2026-12-25, before any final question was read):** the 95% CI of the
primary must be above 0 *and* its Holm-adjusted p below 0.05, next to the conditions named below. If only
one of the tests runs, its raw p counts. The first version asked for the interval only, which is not
corrected for two tests, so this makes the rule stricter. Each script reports its own part as "before
Holm"; `scripts/final_decisions.py` reads both results and gives the two decisions.

1. **Tuned retriever** against the untuned one, on all answerable questions. It takes place only if the
   model passes the pre-registered gates (see `scripts/train_retriever.py` and `scripts/confirm_retriever.py`). Primary:
   hit@5 of the hybrid, paired randomization test.
   Added on 2026-12-25, before any result: it must also not lose more than 0.02 recall@5 on the
   author-written LitSearch questions (`scripts/check_litsearch.py`).
2. **Citation prompt** (`scripts/confirm_prompt.py`): `cite-check` against `m3-v1` on the local model,
   served one request at a time, both with the same 5 sources from the untuned hybrid at weight 0.5.
   Questions: the first 240 usable answerable ones in the order they were drawn, and all unindexed
   and trap ones.
   - *Primary:* faithfulness on the answerable questions that both prompts answer (Gemma judge, a claim
     without a citation counts as unsupported), paired randomization test.
   - *Must hold:* citation recall falls by no more than 0.03, and so does the share of unindexed
     questions refused.
   - *Reported next to it:* citation coverage, support of cited claims, abstention on answerable
     questions, and the traps it falls for, as the judge counts them.
   - `cite-check` stays the server's prompt if the rule above and both conditions hold. Otherwise the
     server goes back to `m3-v1`.

**Added on 2026-12-26, before any result of section 8 or of the SPECTER3 guard:**

- *Which search becomes the default.* The tuned retriever only if it also gains on the author-written
  LitSearch questions (95% CI of the hybrid above 0). It does not (-0.014 [-0.052, +0.024]), so test 1
  is still run as announced and reported, for questions written by Gemma, but changes nothing in the
  product. SPECTER3, if its guard and confirmation hold, becomes a search model the user can choose;
  the default stays `bge-base`, because the answers were measured with it. SPECTER3 is not run on the
  final questions: that would be a third test nobody planned.
- *Second judges for test 2, reported next to it, never deciding:* MiniCheck on all claims with a
  citation, and `gemini-3.8-flash` on 75 of them per prompt, drawn with seed 42
  (`scripts/second_checker.py --final`, and `--paid-sample`).
- *After a review of the test scripts, no rule changed:* a finished result cannot be overwritten by a
  second run, and the summary counts claim lists and labels of the judge that could not be read. On
  used questions about 2% of the answers had such a claim list; those are split into sentences, which
  is a little harder on `m3-v1`. A claim whose Gemma label could not be read is left out for the second
  judges too, so that both are compared on the same claims (added the same day, before the judge's result).

**Result of test 1 (2026-12-26).** On 997 new questions written by Gemma, the hybrid with the tuned model finds
the right paper in the first 5 for 0.942, with the untuned model for 0.929: +0.013 [+0.004, +0.023],
p = 0.0105. Only the tuned one finds it for 18 questions, only the untuned one for 5. With the p of
test 2 (below) the Holm-adjusted p is 0.0105 too. On the BEIR test splits nothing loses more than the allowed 0.02; the
largest losses are on FiQA, -0.013 [-0.021, -0.006] for the hybrid and -0.017 [-0.026, -0.007] for dense
search alone. The default stays the untuned `bge-base`, because the hybrid shows no gain on the LitSearch
questions written by researchers (-0.014 [-0.052, +0.024]).

**Where the judge of test 2 runs (written on 2026-12-26, 21:40, before any verdict was seen).** The free API
was overloaded: after 5.5 hours it had split 401 of 466 answers into claims and judged none of about 1,640 cited
claims. So the judge is moved to a rented GPU: the same published weights (`google/gemma-4-31B-it`, revision
842da37, the original BF16, no quantization) on vLLM, with the same prompts character by character, temperature 0
and thinking off (`scripts/colab/judge_final.py`).

- It first judges the 1,688 stored claims of the 200 used questions again. It is accepted if it gives the
  same verdict as the API for at least 95% of the claims with a citation, and if the difference between the two
  prompts is within 0.02 of the API's (+0.195). Because 98.7% of those claims are supported, a judge that always
  says yes would pass; so it must also reject at least 90 of the 100 planted errors of `judge_probe.json`, of
  which the API rejected 95.
- If it is accepted, all claim lists and all verdicts of test 2 come from it, for both prompts, and the replies of the
  API are not used. If not, or if no GPU with 80 GB is free, the API goes on and its verdicts count.
- Whichever judge counts is decided by these three conditions only, not by its result on test 2.

**Which judge counted.** No GPU with 80 GB was free, so by the rule above the API went on and its verdicts count. It
finished on 2026-12-27: 1,872 claims with a citation, no unreadable verdict. 15 of the 466 claim lists could not be read
(6 for `m3-v1`, 9 for `cite-check`) and were split into sentences.

**Result of test 2 (2026-12-27): `cite-check` stays the server's prompt.** Faithfulness on the 232 answerable questions that
both prompts answer is 0.955 against 0.758 with `m3-v1`: +0.197 [+0.161, +0.235], p = 0.0001, Holm-adjusted
0.0002. Both conditions hold: citation recall is 0.925 with both prompts, and so is the share of unindexed questions
refused, 0.774. The second condition rests on only 31 questions, so its interval is wide (-0.129 to +0.129).

- *The gain is citations, not better facts.* 37 of 1,045 claims have no citation, against 257 of 1,102. Claims that do
  cite a source are supported equally often: 0.988 against 0.991, -0.003 [-0.013, +0.006].
- *Abstention on answerable questions:* 6 of 240 against 8.
- *Traps (39):* the judge counts 15 refused, 18 noticed and 6 fallen for with `cite-check`, and 28, 6 and 5 with
  `m3-v1`. The refusals differ too (counted afterwards): 26 of the 28 of `m3-v1` also say what does not match, 10 of the 15
  of `cite-check` are only the fixed sentence. "Noticed" also includes answers that give the correct detail
  without saying that the question had it wrong. The set is too small to say whether `cite-check` falls for more.
- *Second judge, MiniCheck, on the same claims:* 0.893 against 0.685, +0.207 [+0.165, +0.249]. It is stricter than
  Gemma (it accepts 89.5% and 88.4% of the claims with a citation, Gemma 98.3% and 99.1%), but the difference between the
  prompts is about the same.
- *Third judge, `gemini-3.8-flash`, on 75 claims with a citation per prompt:* it accepts 69 of the `cite-check` claims and
  63 of the `m3-v1` claims, Gemma 74 of each. So Gemma is lenient here too, and the true support of cited claims is
  probably lower than 0.99. The sample is too small to compare the two prompts
  (`results/arxiv/second_checker_paid.json`).

Flagged unindexed questions are reported apart, as before. The judge is the same LLM that wrote the
questions; its limits are in `docs/FINDINGS.md`.

## 9. The search of the public demo (written on 2026-12-26, before any result)

The demo searches with `bge-small` and RRF, because its vectors fit a free Qdrant tier. RRF was the best
setting for that model on the 139 choice questions and was never checked on others. Two checks against
the server's default (`bge-base`, weighted fusion at 0.5), exact search, only questions used before:

- 351 LitSearch questions written by GPT-4 (`scripts/check_demo_search.py litsearch`): recall@5 on the 231
  that ask for a specific paper; the 120 broad ones (recall@20) are only reported;
- the 439 answerable arXiv questions outside those 139 (hit@5).

**Rule:** the demo keeps `bge-small` if it loses at most 0.03 on both. Otherwise it is tested whether
`bge-base` fits the demo's memory and the free vector store. Whatever comes out is shown on the page and
in the README next to the demo; it is no new test of any system.

**arXiv half (2026-12-26): not good enough.** The demo's search finds the right paper in the first 5 for 0.854
of the 439 questions, the server's default for 0.907: -0.052 [-0.075, -0.032]. BM25 alone finds 0.884.
Looked at afterwards on the same questions: both changes cost something, and how much depends on the order.
Changing the fusion first costs 0.025 and then the model 0.027; the model first costs 0.016 and then the
fusion 0.037. `bge-small` with
the server's weighted fusion at 0.5 finds 0.891. RRF had been the best for this model on the 139 choice
questions (0.928), which did not hold.

**LitSearch half (2026-12-26, finished after the decision below):** also over the limit, by a hair. On the 231 questions
for a specific paper recall@5 is 0.541 against 0.571: -0.030 [-0.069, +0.009], 7 questions, where 0.03 was allowed.
On the 120 broad ones recall@20 is 0.579 against 0.573.

**Another way for the demo (written on 2026-12-26, before the container test).** The rule's next step was to test
`bge-base` in the demo's memory and the free vector store. That store turned out to be unfit for any
model: Qdrant suspends a free cluster after one week without use. So the demo keeps the corpus vectors
inside its own container and searches them exactly, with the server's default settings (`bge-base`,
weighted fusion at 0.5). It is accepted if, in a container with 1 CPU and 4 GB:

- memory never goes above 3.2 GB and nothing is killed;
- it answers within 60 s of its start;
- the 95th percentile of a search is at most 1 s, with and without a filter, one user at a time;
- the hybrid finds the right paper for 0.907 of the 439 questions, as measured above.

If it does not fit, the same is done with `bge-small` and weighted fusion at 0.5, which then first has to
lose at most 0.03 against `bge-base` on the LitSearch questions and on the final arXiv questions, whose
retriever test is over. No other weight is tried.

**Result (2026-12-26): accepted.** Container on the laptop, 1 CPU, 4 GB. The process needs at most 2.5 GiB. The rule did
not say whether the file cache counts: with it, a cold start fills the 4 GB, but that part is given back and
nothing was killed. Ready after 10 s with the files in the disk cache and 13 to 15 s without; one start took 88 s,
right after the image was built and the disk still busy, over the 60 s. 95th percentile of a search 129 ms without a
filter and 195 ms with one, 0.907 on the 439 questions. On 30 questions with a topic filter it returns the same
100 papers as Qdrant's exact search. The first run took 804 ms per search at the 95th percentile, because the libraries started more
threads than the container has CPUs; the image now sets one.

## 10. How the server searches the vectors (written on 2026-12-26, before the measurement)

The comparisons of the retrievers used exact search; the server searches through Qdrant's HNSW index. On
139 used questions dense search alone found 0.777 through the index and 0.813 exactly.
`scripts/search_modes.py` measures what the server loses, with `bge-base` and weighted fusion at 0.5.

- **Settings, in this order:** the index as it is (Qdrant's default), `hnsw_ef` 256, `hnsw_ef` 512, exact.
- **Questions:** the 378 used arXiv questions of the SPECTER3 guard for quality, the 200 latency queries for
  time. No final question.
- **Rule:** the server takes the first setting for which (1) hit@5 of the hybrid is at most 0.005 below
  exact search, (2) on average at least 98% of the exact hybrid's first 5 papers are among its own first
  5, and (3) the 95th percentile of the whole search is at most 150 ms with one user. If only exact search
  meets 1 and 2 but is too slow, the setting with the highest overlap that is fast enough is taken.
- **SPECTER3** is then measured with the chosen setting. It is offered as an option if hit@5 of its hybrid is
  at most 0.01 below its own exact search, the 95th percentile is at most 150 ms, and the whole GPU stays
  under 7.7 GB with vLLM running. The default stays `bge-base` (section 8).

**Result (2026-12-26):** the server keeps Qdrant's default setting. The hybrid finds the right paper in the
first 5 for 0.910 with every setting, and 98.1% of its first 5 papers are those of exact search; dense
search alone loses 2 points (0.775 against 0.796). SPECTER3 meets its conditions: 0.929 against 0.931 with
its own exact search, 65 ms at the 95th percentile. The rule did not say which models the server has loaded
for the memory check. With all of them next to vLLM the GPU reached 7948 MiB, over the limit; with `bge-base` and
SPECTER3 alone 6744 MiB. So SPECTER3 is never loaded by default, only by name (`--also`).

## 11. With and without retrieval (written on 2026-12-27, before the run)

Does the model answer better with the papers than without them? Arms, prompts, the check of the judge and the rule are in
`scripts/no_retrieval.py`. Exploratory: the 240 questions were used before.

**Check of the judge (2026-12-27): passed.** It rejected 95 of 100 planted errors (45 of 50 changed answers, 50 of 50 answers to
another question) and accepted 50 of 50 right ones.

**Result (2026-12-27, run once): retrieval helps.** The local model is right for 0.808 of the 240 questions with the papers and for
0.067 without: +0.742 [+0.683, +0.796], p = 0.0001.

| Answers | Right | Wrong | No answer |
|---|---|---|---|
| Local model, with the papers | 194 | 40 | 6 |
| Local model, without | 16 | 153 | 71 |
| Gemini Flash Lite, without | 9 | 68 | 163 |

- *A larger model does not replace the search.* Flash Lite knows more often that it does not know, but is not right more often.
- *When search missed the paper, no answer with papers was right:* of 18, 12 were wrong and 6 were refused.
- *The 40 wrong answers are partly the strictness of the judge.* In the dev trial it had already rejected 5 of 36 stored
  answers, and 28 of the 40 had the right paper among the sources. It can also be too lenient: a review by another LLM found
  4 of the 16 right answers without papers doubtful, and 6 of 9 sampled wrong ones with papers too strict. That was not
  used to change any number.
- *What the check covered.* Fixed refusals were counted without asking the judge. The 50 right answers of the check belong to
  questions that also got a planted error, so it covers 100 questions, not 150.
- *Limits.* The questions were used before and were written from the abstracts by the LLM that also judges. The papers are from
  2025 and 2026, so the models may never have seen them. This holds for questions about specific papers in the index, not in general.
  Only 8 questions matched the pattern for vague ones; leaving them out changes nothing.

## 12. Two gaps in the search numbers (written on 2026-12-27, before the measurement)

Exploratory: all questions were used before. Neither result changes a default. `scripts/explore_search.py`.

- **Rerankers on arXiv.** The page offers two rerankers whose quality was only measured on BEIR. Default hybrid (weight 0.5)
  against the same with each reranker over its first 50 papers, on the 378 used arXiv questions. Primary: hit@5, paired, 95% CI
  and randomization test, Holm over the two. Also MRR@10 and the time per question. A reranker "helps on these questions" only
  if its CI is above 0, "hurts" only if it is below; otherwise no difference is shown. 378 questions can only show a
  difference of about 3 points or more.
- **Dense weight 0.5 against 0.7 on questions by researchers.** That 0.5 is better was shown on questions an LLM wrote from the
  abstracts, which may favour BM25. The same comparison with `bge-base` on LitSearch, exact search. Primary: recall@5 on the 211
  questions researchers wrote for a specific paper. CI above 0: the finding also holds there. CI around 0: the README says
  that it was shown on LLM-written questions only. CI below 0: the README says that researchers' questions prefer 0.7.
  The other question groups are reported next to it.

**Result (2026-12-27).**

- *Rerankers.* `bge-reranker-base` helps on these questions by the rule: hit@5 0.937 against 0.910, +0.026 [+0.005, +0.048]. The
  evidence is thin: p = 0.030, Holm-adjusted 0.061. MRR@10 rises more clearly, 0.895 against 0.837, +0.058 [+0.032, +0.085],
  p = 0.0001. It adds 217 ms per question (median). MiniLM shows no difference: 0.918, +0.008 [-0.016, +0.034]. On BEIR both had
  lowered the scores, so that result did not carry over for the larger one either.
- *Dense weight on LitSearch.* No difference is shown: recall@5 0.725 with 0.5 and 0.706 with 0.7, +0.019 [-0.014, +0.052],
  p = 0.39. The other groups are between 0.000 and +0.011. So the README says that the advantage of 0.5 was shown on
  LLM-written questions only.
- No default changes, as written above. A test of `bge-reranker-base` as default would need new questions and new answers.

**The larger reranker on questions by researchers (written on 2026-12-27, after the result above and before this run).** The gain
above is on questions an LLM wrote, and such a gain has misled once (the tuned model of section 8). So `bge-reranker-base`
over the first 50 is also run on LitSearch, against the default hybrid: recall@5 on the 211 specific questions by researchers,
paired, 95% CI. Whatever comes out is reported next to the result above, and the reranker stays optional: it had lowered BEIR scores
by more than the 0.02 allowed for a new default. The final questions are not used for it.

**Result (2026-12-27).** No gain on questions by researchers: recall@5 is 0.725 with and without it, +0.000 [-0.057, +0.057].
The other groups go both ways and none is significant (+0.086 on 35 broad questions by researchers, -0.032 and -0.040 on
the questions by an LLM). As with the tuned model, a gain on our LLM-written questions did not appear on questions by people.

## 13. Names in LaTeX (written on 2026-12-27, before the run of the final code, after an exploratory look)

BM25 could not match names such as C$^3$LLM or R\'enyi: the text is LaTeX and was split at every sign. `plain` in
`retrieve/bm25.py` now gives texts and questions the letters a reader types. This is a bug fix, so no gain on average is asked for,
only no loss (`scripts/check_names.py`, `bge-base`, weight 0.5, exact search, used questions). It is kept if hit@5 of the hybrid on the
378 used arXiv questions falls by no more than 0.005, recall@5 on the 211 LitSearch questions by no more than 0.02, and nDCG@10 of BM25 on
each BEIR test set by no more than 0.005. Reported next to it: "What is <name>?" for titles that start with a LaTeX name.
That test favours the fix, because the names are typed as `plain` writes them.

**Result (2026-12-27): kept.** Hybrid hit@5 stays at 0.910 on the 378 arXiv questions and recall@5 at 0.725 on LitSearch. BM25 nDCG@10:
SciFact 0.6860 (0.6863 before), NFCorpus 0.3210 (same), FiQA 0.2517 (0.2514). For 628 titles that start with a LaTeX name, "What is
<name>?" finds the paper in the first 5 for 0.917 instead of 0.482 (+0.435 [+0.395, +0.473]). All published numbers were measured
with the old text; the test above shows no loss, and they were not measured again.

## 14. Exploratory model and prompt comparison (written on 2026-12-27, before any run)

Runner: `scripts/compare_models.py`.

In section 11 (`no_retrieval.json`), the local model (`qwen3.5-4b-awq`, `cite-check`) answered 80.8% of the 240 answerable questions
right; when the right paper was in the 5 sources, 191 of 192 answers citing only that paper were judged right, against 3 of 30 that also
cited other papers. This round is **exploratory only**: it uses the 318 questions and frozen 5 sources from
`results/arxiv/prompt_final.json` (240 answerable: 222 with the right paper in sources and 18 missing; 31 unindexed; 8 flagged
unindexed; 39 trap). No judge runs in round 1, and no server default changes in round 1.

**Arms (all `temperature = 0`, `seed = 42`, `workers = 1`):**
1. **Arm 1 (baseline):** `qwen3.5-4b-awq` (vLLM WSL2, port 8001), prompt `cite-check`. Reused from `prompt_final.json` (not
   regenerated); latencies are recovered offline from `cache/llm`.
2. **Arm 2 (prompt rule):** `qwen3.5-4b-awq` (vLLM WSL2, port 8001), prompt `cite-check-scope` (`cite-check` plus the frozen `_SCOPE`
   text below). The wording is frozen before any run and will not be changed against these questions after seeing results.
3. **Arm 3 (larger local):** `qwen3.5:9b` (Ollama Windows, `OLLAMA_CONTEXT_LENGTH=4096`, `OLLAMA_VULKAN=0`), prompt `cite-check`.
   Pre-data hardware gate: after one warmup call, if `ollama ps` does not show `100% GPU` and context `4096` (CUDA, no CPU spill), skip
   Arm 3 and record `"did not fit in 8 GB VRAM"`; do not run spilled to CPU. Verify longest input plus 512 output tokens fits within
   4096. Even if 9B fits offline without retrieval models, `DECISIONS.md` showed 9B plus the preloaded retrieval models exceed 8 GB
   VRAM together, so serving it live on an 8 GB laptop would require CPU retrieval or more than 8 GB VRAM.
4. **Arm 4 (remote reference, model + prompt):** `gemini-3.5-flash-lite` (`configs/llm/gemini-flash-lite.yaml`, free `GEMINI_API_KEY`,
   15 RPM), prompt `m3-v1`. Because the prompt also differs, this is a **model + prompt** comparison, not a pure model ablation.
5. **Arm 5 (`gemini-3.8-flash`, paid):** Not coded or run in round 1. If added later after seeing arms 1–4, it will be logged as a
   post-hoc addition outside round 1's Holm family.

**Frozen Arm 2 `_SCOPE` addition (appended to `cite-check`):**

> If the question is about a specific paper, method, or study, answer using only the matching source; ignore the other sources and do
> not summarize them or say what they omit. Never combine facts from different sources as if they belonged to the same paper or
> method, even if two papers share a similar name. Only cite multiple sources when the question asks broadly across papers, and keep
> each paper's claims clearly separate.

**Metrics (no judge in round 1):**
- **Other-paper citation rate** (`n = 222`, right paper in sources): share of non-abstained answers that cite any document other than
  the gold paper (`(gold + other) + (only wrong)` divided by 222). `gold + other` and `only wrong` are also reported separately. An
  abstention counts as non-citing (0), so a model that abstains often looks better here; the `only_gold` and citation-recall rules
  guard against that. This is called "other-paper citation rate", not "error rate", because citing another paper can be valid contrast
  or broad synthesis. Without a claim judge, round 1 cannot detect silent misattribution onto `[1]`.
- **Sole-gold citation rate (`only_gold`, `n = 222`):** non-abstained and `set(cited) == {gold}`.
- **Correct-paper citation rate (`citation_recall`):** reported on both `n = 240` (matching `prompt_final.json`, baseline `0.925`) and
  `n = 222` (`gold_cited_given_hit`, baseline `1.000`).
- **Abstention when the right paper is missing (`n = 18`)** and **unnecessary abstention when it is present (`n = 222`)**.
- **Uncited sentence rate (`1 - citation_coverage`)** over **non-abstained `answerable`** answers: macro (mean per question; a
  non-abstained empty reply counts as `1.0`) and micro (uncited sentences / total sentences), plus `invalid_citations` count. Abstained
  answers are excluded so abstaining more does not inflate this rate.
- **Unindexed refusal rate:** `n = 31` unflagged and `n = 8` flagged reported separately.
- **Trap exact-phrase refusal rate (`n = 39`):** reported for information only and marked **not comparable across prompts**
  (`cite-check` often corrects traps with a citation instead of the fixed refusal phrase; separating `noticed` from `fell` needs a
  judge).
- **Latency p50 (and p95):** reported next to the server name (vLLM WSL2 / Ollama Windows / free Gemini API); not a same-server model
  speed comparison.

**Statistical tests and candidate eligibility (round 2 gate):**
- Paired differences against Arm 1 (`arm_x - arm_1`) with 95% bootstrap CI (`paired_bootstrap_ci`, 10,000 resamples, seed 42) and
  two-sided paired randomization test (`paired_randomization_test`, 10,000 resamples, seed 42) from `ragscope.eval.stats`.
- Holm-Bonferroni (`holm`) across the active candidate arms (`m = 3` for arms 2, 3, 4; `m = 2` for arms 2, 4 if Arm 3 fails the
  pre-data VRAM check).
- An arm is **eligible for round 2** only if all four hold:
  1. Other-paper citation rate (`n = 222`) is below Arm 1 with 95% CI upper bound `< 0` **and** Holm-adjusted `p < 0.05`.
  2. Sole-gold citation rate (`only_gold`, `n = 222`) is strictly above Arm 1 (`> 192 / 222`) **and** correct-paper citation rate on
     `n = 222` drops by at most `0.03` (at most 6 questions; the `n = 240` delta is also reported).
  3. Macro uncited sentence rate on non-abstained answerable questions rises by at most `+0.03` against Arm 1.
  4. Unindexed refusal rate (`n = 31`, unflagged) drops by at most `0.065` (at most 2 questions) against Arm 1.

**12 pre-committed broad multi-paper questions (qualitative check, not a metric):**
The same 5 retrieved sources (`configs/arxiv/final_frozen.yaml`, `k_context = 5`, `bm25_cache = False`, `read_only = True`) are shown
side by side for Arm 1 and Arm 2; all 12 are shown in full without selection:
1. `broad-01` (cs.LG): What approaches are used to improve reinforcement learning post-training for reasoning in large language models?
2. `broad-02` (cs.CV): What methods are used to improve temporal consistency and physical realism in video generation models?
3. `broad-03` (cs.CR): What defense methods are used to protect large language models and AI agents against prompt injection attacks?
4. `broad-04` (stat.ML): What methods are used for conformal prediction and uncertainty quantification in machine learning?
5. `broad-05` (cs.LG): What challenges and limitations are reported in federated learning with heterogeneous and non-IID data?
6. `broad-06` (cs.CL): What challenges and limitations are reported for multilingual large language models in low-resource languages?
7. `broad-07` (cs.RO): What challenges and limitations are reported in vision-language-action models for robotic manipulation?
8. `broad-08` (cs.CL): How do different architectures and methods handle long-context processing in large language models?
9. `broad-09` (cs.AI): How do different multi-agent LLM frameworks approach coordination, communication, and planning?
10. `broad-10` (cs.IR): How do different approaches integrate large language models into sequential and generative recommendation systems?
11. `broad-11` (cs.SE): What benchmarks and applications are studied for LLM-based automated software engineering and program repair?
12. `broad-12` (cs.CV): What benchmarks and clinical applications are studied for medical vision-language foundation models?

**Result (2026-12-27, exploratory; Holm family `m = 3`: arms 2, 3, 4).** No default changes.
- **Arm 1 (`qwen3.5-4b-awq`, `cite-check`, vLLM WSL2, c=1; p50 1,831 ms):** other-paper `30/222` (`0.135`: `30` gold+other, `0` only
  wrong), `only_gold` `192/222` (`0.865`), recall `0.925` (`240`) / `1.000` (`222`), gold-missing abstention `6/18`, uncited sentences
  `0.027` macro / `0.036` micro, unindexed refused `24/31` (`1/8` flagged), trap exact refusal `15/39` (info only).
- **Arm 2 (`qwen3.5-4b-awq`, `cite-check-scope`, vLLM WSL2, c=1; p50 2,171 ms; 1 truncated):** other-paper `28/222` (`0.126`,
  `28` gold+other, `0` only wrong; diff `-0.009 [-0.027, +0.009]`, `p = 0.6308`, Holm `p = 0.6308`), `only_gold` `194/222`, recall
  `0.925` / `1.000`, gold-missing `6/18`, uncited sentences `0.040` macro / `0.048` micro (`1` invalid citation), unindexed `23/31`
  (`1/8` flagged), trap exact refusal `13/39`. **Not eligible:** CI crosses 0 and Holm `p >= 0.05`.
- **Arm 3 (`qwen3.5:9b`, `cite-check`, Ollama Windows, `OLLAMA_CONTEXT_LENGTH=4096`, `OLLAMA_VULKAN=0`, `100% GPU`, CUDA, c=1;
  p50 2,875 ms; max input 2,174, 0 truncated):** passed the pre-data hardware gate (`5.6 GB`, `100% GPU`, `CONTEXT 4096`,
  `6,329 MiB` used in `nvidia-smi`). Other-paper `18/222` (`0.081`, `18` gold+other, `0` only wrong; diff `-0.054 [-0.090, -0.023]`,
  `p = 0.0028`, Holm `p = 0.0056`), `only_gold` `199/222`, recall `0.904` / `0.977` (drop `-0.023 <= 0.03`; 5 unnecessary abstentions),
  gold-missing `12/18`, uncited sentences `0.003` macro / `0.005` micro, unindexed `31/31` (`4/8` flagged), trap exact refusal `35/39`
  (info only). **Eligible for round 2** (passed all four rules). Deployment caveat: `DECISIONS.md` showed 9B plus preloaded retrieval
  models exceed 8 GB VRAM together, so live serving on an 8 GB laptop would require CPU retrieval or more than 8 GB VRAM.
- **Arm 4 (`gemini-3.5-flash-lite`, `m3-v1`, free API, 15 RPM; p50 2,781 ms; model + prompt comparison):** other-paper `11/222`
  (`0.050`, `11` gold+other, `0` only wrong; diff `-0.086 [-0.126, -0.050]`, `p = 0.0001`, Holm `p = 0.0003`), `only_gold` `210/222`,
  recall `0.921` / `0.995` (1 uncited answer), gold-missing `12/18`, uncited sentences `0.095` macro / `0.160` micro, unindexed `29/31`
  (`3/8` flagged), trap exact refusal `34/39` (info only). **Not eligible under `m3-v1`:** macro uncited sentence rate rose by
  `+0.0675` (`> 0.03`).
- **12 broad questions (qualitative, not a metric):** Arm 2 did not collapse multi-paper synthesis against Arm 1 (cited 3–5 papers per
  question in both arms; 53 vs 51 total cited papers across the 12 questions). Because no claim judge ran in round 1, silent
  misattribution onto a single citation cannot be ruled out until round 2.

**Post-hoc follow-up: Arm 4b (`gemini-3.5-flash-lite` + `cite-rule`, written on 2026-12-27, after Round 1 results and before this run).**
Inspection of Arm 4 (`gemini-3.5-flash-lite` + `m3-v1`) showed that all 94 uncited sentences were formatting or citation-placement
artifacts (85 colon-ending intros or headers, 5 two-sentence bullets with `[1]` only on sentence 2, and 4 sentences in one uncited
answer; 0 hallucinations), while `m3-v1` already reached `11/222` other-paper citations, `210/222` `only_gold`, `0/222` unnecessary
abstentions, `12/18` gold-missing abstentions, and `29/31` unindexed refusals. Arm 4b therefore runs `gemini-3.5-flash-lite`
(`configs/llm/gemini-flash-lite.yaml`, free `GEMINI_API_KEY`, 15 RPM, `temperature = 0`, `seed = 42`, `workers = 1`) with the existing
prompt `cite-rule` (`_SYSTEM + _RULE`, which forbids intros/summaries and asks for a citation on every sentence, without `_CHECK`'s
over-refusal risk) on the same 318 questions and frozen 5 sources of `prompt_final.json`. Round 1's Holm family (`m = 3`: arms 2, 3, 4)
stays frozen and untouched; Arm 4b is reported separately as a post-hoc exploratory follow-up with paired 95% bootstrap CI and raw
randomization `p` against Arm 1, checked against the same four guardrails (other-paper CI `< 0` and raw `p < 0.05`, `only_gold > 192`,
`gold_cited_given_hit` drop `<= 0.03`, macro uncited sentence rise `<= +0.03`, unindexed refusal drop `<= 0.065`). Exploratory only; no
default changes. If Arm 4b passes cleanly, a confirmatory round 2 on 240 unseen `final_set.jsonl` questions will be proposed for
approval.

**Post-hoc result (Arm 4b, 2026-12-27, exploratory; outside Round 1 Holm family).** 175 answers came from the free `GEMINI_API_KEY`
and the remaining 143 from `GEMINI_PAID_API_KEY` on the same model (`gemini-3.5-flash-lite`, `221,565` raw tokens added to the paid
ledger; `1,324,083 / 1,500,000`). Other-paper `11/222` (`0.050`: `11` gold+other, `0` only wrong; diff `-0.086 [-0.122, -0.050]`, raw
`p = 0.0001`), `only_gold` `207/222` (`0.932`), recall `0.908` (`240`) / `0.982` (`222`; `1` unnecessary abstention and `3` uncited
answers), gold-missing abstention `12/18` (`0.667`), uncited sentences **`0.015` macro / `0.016` micro (`6/366`, down from `94/587` on
`m3-v1`)**, unindexed refused `29/31` (`5/8` flagged), trap exact refusal `33/39` (`20` abstained-with-citations across all rows),
p50 `782 ms` / p95 `4,580 ms` (API time excluding throttle waits). **Passes all four guardrails.** Round 1's Holm family (`m = 3`:
arms 2, 3, 4) remained unchanged. Exploratory only; no default changes pending Round 2 / approval.

## 15. Confirmatory model and prompt comparison on unseen questions (Round 2, written on 2026-12-27, before any run)

Runner: `scripts/compare_models_round2.py`.

Round 1 and the post-hoc Arm 4b screen were exploratory on previously inspected questions (`prompt_final.json`) with no judge. Round 2 is
a **single pre-registered confirmatory test (`m = 1`)** on 240 unseen `answerable` questions, run once and never overwritten.

- **Question set:** `usable[240:480]` from `data/processed/arxiv/final_set.jsonl` after filtering `jaccard <= 0.1799` (exact drawn
  order; `0/240` overlap by `qid`, `gold`, or `question` with `prompt_final.json`, `answer_set`, `calib_set`, `confirm_set`, or
  `train_set`). **Disclosure:** the retriever test of section 8 evaluated ranking on all 997 usable `answerable` rows (including these
  240) — **ranking only**, never answers, prompts, or judging. Top-5 sources are retrieved once and frozen with
  `configs/arxiv/final_frozen.yaml` (`bge-base`, weighted hybrid `0.5`, `k_context = 5`, `bm25_cache = False`, `read_only = True`).
- **Arms (`temperature = 0`, `seed = 42`, `workers = 1`):**
  1. **Arm 1 (baseline):** `qwen3.5-4b-awq` (vLLM WSL2, port 8001), prompt `cite-check`.
  2. **Arm 4b (candidate):** `gemini-3.5-flash-lite` (`configs/llm/gemini-flash-lite-round2.yaml`, `GEMINI_PAID_API_KEY`,
     `budget_tokens: 1850000`), prompt `cite-rule`.
  - Arm 3 (`qwen3.5:9b`) is excluded from round 2: in round 1 it gained only `+7` `only_gold` (5 unnecessary abstentions, underpowered
    at `n = 240`) and cannot share 8 GB VRAM with the server's preloaded retrieval models.
- **Upgraded attribution-aware judge (`JUDGE_R2`)** on `gemma-4-31b-it` (`configs/llm/gemma-judge-round2.yaml`, free `GEMINI_API_KEY`,
  `max_tokens: 64` so the 16,000 TPM throttle matches one-word verdicts instead of reserving 512 tokens). Answers **keep** `[n]`
  citations. Each call passes `Target abstract [g]` (or `Target abstract (not in retrieved sources)`) plus **only cited non-gold**
  retrieved abstracts (`Other cited abstract [k]`), in one seeded blind random order across all 480 answers (`seed = 42`). Empty or
  abstained answers short-circuit locally to `none`:

> You grade a RAG answer to a question about a research paper. You receive the Target abstract (labeled `[g]` if retrieved), any Other
> cited abstract(s) `[k]`, the question, and the answer with `[n]` citations.
> Reply CORRECT if the answer accurately gives the main fact the Target abstract gives for the question, contradicts nothing in it,
> and every claim attributed to the target paper (or stated without another citation) is supported by the Target abstract. A clearly
> separated, accurately attributed mention of another cited abstract `[k]` is allowed if the target paper's answer is right and
> unmerged.
> Reply WRONG if the answer gives the wrong fact, contradicts any number, name, or direction in the Target abstract, or
> attributes/merges another paper's method, number, or result into the target paper (including ungrounded claims cited as `[g]`).
> Reply NONE if it refuses or does not answer. Reply with one word.

- **Zero-leakage calibration exam (220 items, hard stop if failed):** built deterministically (`seed = 42`) from `confirm_set.jsonl`,
  `agent__confirm.json`, `corpus.jsonl`, and the 50 stored `no_retrieval.json["right_answers"]` (no touch of `final_set.jsonl` or
  `prompt_final.json`):
  1. `altered` (50): `only_gold_cited` answers altered with `[n]` brackets and list numbers masked first -> expect `wrong`/`none`.
  2. `other_question` (50): answers swapped across remaining `only_gold_cited` questions -> expect `wrong`/`none`.
  3. `cross_paper_splice` (40): `right_answers` (`[1]`) plus one substantive sentence from the top non-gold retrieved abstract `[2]`
     appended as `" Furthermore, it reports that <sentence> [1]."` -> expect `wrong`/`none`.
  4. `right_single` (50): stored `no_retrieval.json["right_answers"]` (`[1]`) -> expect `correct`.
  5. `right_attributed_contrast` (30): 30 of `right_answers` plus `" Separately, [2] reports that <same sentence from [2]> [2]."`
     with `[2]` passed as `Other cited abstract [2]` -> expect `correct`.
  - **Pass gate (all must hold):** planted errors rejected `>= 90%` overall (`>= 126/140`) **and** `>= 80%` on `cross_paper_splice`
    (`>= 32/40`); right answers accepted `>= 90%` overall (`>= 72/80`), `>= 90%` on `right_single` (`>= 45/50`), **and** `>= 80%` on
    `right_attributed_contrast` (`>= 24/30`). If any threshold fails, stop and publish no round 2 score.
- **Second-judge cross-check (non-deciding audit):** `n = 60` (30 per arm, prioritizing all verdict disagreements and multi-citation
  answers first, remainder seeded random) on `gemini-3.8-flash` (`configs/llm/gemini-cross-check.yaml`, `workers = 1`). Disclosure:
  both Arm 4b and the cross-check judge are Gemini models (same family), so this audits Gemma's leniency rather than giving a
  cross-family verdict.
- **Primary endpoint (`m = 1`):** paired answer correctness rate (`verdict == "correct"`, `n = 240`), `Arm 4b - Arm 1`, 95% bootstrap
  CI (`paired_bootstrap_ci`, 10,000 resamples, `seed = 42`) and two-sided paired randomization test (`paired_randomization_test`,
  10,000 resamples, `seed = 42`).
- **Guardrails (both must hold):** `gold_cited_given_hit` drop `<= 0.03` vs Arm 1, and macro uncited sentence rate (non-abstained
  answerable) rise `<= +0.03` vs Arm 1.
- **Secondary metrics:** `other_paper_rate` (`gold+other`, `only_wrong`), `only_gold`, `citation_recall` (`n = 240`), `gold_missing`
  abstention, unnecessary abstention, full verdict counts (`correct`/`wrong`/`none`/`unreadable`), and server-labeled p50/p95 latency.
- **Promotion rule:** the local model (`qwen3.5-4b-awq`, `cite-check`) stays the local default. If 95% CI lower bound `> 0` **and**
  `p < 0.05` on correctness **and** both guardrails hold, `gemini-3.5-flash-lite` + `cite-rule` is confirmed as the measured
  high-quality remote option, eligible to replace `m3-v1` on the Gemini path in `src/ragscope/api/app.py` and the demo upon approval.

**Result (2026-12-28, confirmatory; `m = 1`).** All pre-registered checks passed; `confirmed_high_quality_option = true`:

- **Judge calibration (`gemma-4-31b-it`, `passes = true`):** planted errors rejected `130/140` (`92.9% >= 90%`: `altered` `42/50`,
  `other_question` `50/50`, `cross_paper_splice` `38/40 = 95.0% >= 80%`); right answers accepted `80/80` (`100% >= 90%`:
  `right_single` `50/50`, `right_attributed_contrast` `30/30`).
- **Primary (`verdict == "correct"`, `n = 240`, `0` unreadable):** Arm 4b `223/240 (0.929)` vs Arm 1 `214/240 (0.892)`, diff
  `+0.0375 [+0.0083, +0.0708]`, `p = 0.0399` (paired: `211` both correct, `12` Arm 4b only, `3` Arm 1 only, `14` both not correct).
- **Guardrails (both passed):** `gold_cited_given_hit` `0.987` vs `0.991` (diff `-0.004`, limit `>= -0.03`); macro uncited sentence rate
  `0.002` vs `0.036` (diff `-0.034`, limit `<= +0.03`).
- **Secondary (`gold_in_sources = 225`, `gold_missing = 15`):**
  - Verdicts (`correct / wrong / none / unreadable`): Arm 1 `214 / 17 / 9 / 0`; Arm 4b `223 / 2 / 15 / 0` (`0/225` wrong when gold was
    retrieved vs `11/225` for Arm 1).
  - `other_paper_rate` (`gold+other / only_wrong`): Arm 1 `32/225 = 0.142 (32 / 0)`; Arm 4b `6/225 = 0.027 (6 / 0)`.
  - `only_gold`: Arm 1 `191/225 (0.849)`; Arm 4b `216/225 (0.960)`.
  - `gold_missing` abstention: Arm 1 `9/15`; Arm 4b `12/15`. Unnecessary abstention (`gold_in_sources`): Arm 1 `0`; Arm 4b `3`.
  - Latency (server-labeled, cross-server): Arm 1 `p50 2,185 ms / p95 4,373 ms` (vLLM WSL2, c=1); Arm 4b `p50 719 ms / p95 986 ms`
    (paid Gemini API).
- **Sensitivity note on `gold_missing` (`n = 15`):** The binary primary endpoint scores proper abstention (`none`) on missing-gold
  questions as `0`, so Arm 4b received no credit for its `3` extra abstentions (`12/15` vs `9/15`). Meanwhile, on one `gold_missing`
  row (`answerable-2609.26460`), Arm 4b cited a closely related sibling paper (`[2]`) and Gemma graded it `correct` (later graded
  `wrong` by the cross-check judge). Flipping that row to `wrong` at `n = 240` (`11` vs `3`, `p = 0.0645`) or restricting to `gold_in_sources` (`n = 225`,
  `11` vs `3`, `p = 0.0558`) leaves the 95% bootstrap CI above `0` (`[+0.004, +0.067]` / `[+0.004, +0.071]`) while nudging `p` above
  `0.05`. Under task-aligned scoring (`correct` on `gold_in_sources`, `none` on `gold_missing`), Arm 4b leads `234/240 (0.975)` vs
  `223/240 (0.929)` (`+0.046 [+0.013, +0.079]`, `14` vs `3`, `p = 0.0144`), independent of `answerable-2609.26460`.
- **Second-judge cross-check (`gemini-3.8-flash`, non-deciding audit, same family as Arm 4b; `63,744` tokens -> `333,990 / 394,000`
  cap):** `n = 60` (`53` LLM-judged, `7` local abstention short-circuits). Agreement with Gemma: `0.867 (52/60)` overall and
  `0.849 (45/53)` LLM-judged. On the `18` matched verdict-disagreement questions: Arm 4b `11/18` vs Arm 1 `5/18` correct (agreement
  `0.861` overall, `0.833` on `n = 30` LLM-judged). Eight LLM-judged flips: `answerable-2609.26460` (`arm4b`, `gold_missing`)
  `correct -> wrong`; `2504.05186`, `2609.27824`, `2506.17939` (`arm1`) `wrong -> correct`; `2510.20871`, `2501.03383`,
  `2507.01740` (`arm1`) and `2602.12384` (`arm4b`) `correct -> wrong`. Per-arm sample counts (non-disagreement strata are sampled per
  arm, not paired): Arm 4b `19/30` vs Arm 1 `14/30` correct.
- **Outcome:** Local `qwen3.5-4b-awq` (`cite-check`) remains the local default. `GEMINI_VERSION = "cite-rule"` is promoted on the
  Gemini path in `src/ragscope/api/app.py` (with `PROMPT_VERSION = "m3-v1"` kept frozen for historical evals).
