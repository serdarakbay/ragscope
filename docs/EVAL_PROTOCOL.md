# M3 answer evaluation protocol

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
   model passes the gates in `docs/superpowers/specs/2026-12-25-m5-retriever-lora-design.md`. Primary:
   hit@5 of the hybrid, paired randomization test.
   Added on 2026-12-25, before any result: it must also not lose more than 0.02 recall@5 on the
   author-written LitSearch questions (`scripts/check_litsearch.py`, rule in the design doc).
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
`docs/superpowers/specs/2026-12-27-no-retrieval-baseline-design.md`. Exploratory: the 240 questions were used before.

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
