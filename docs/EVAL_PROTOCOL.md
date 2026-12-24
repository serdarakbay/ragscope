# M3 answer evaluation protocol

How the arXiv answer set is built, how answers are scored, and how the owner labels are
collected. Every number written as **TBD** is filled from `results/` once the runs finish.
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

**Cross-check.** A sample of 300 judged claims is judged again by `gemini-3.8-flash`
(thinking on), with a hard token budget of 394,000 tokens (150 TL cap). The run stops cleanly
when the budget runs out and records the tokens it spent.

The faithfulness table is printed only when the owner labels (section 4) exist, so the judge
is never reported without an agreement number.

## 4. Owner labels (`ragscope export-labels` / `import-labels`)

The owner labels a blind CSV, `labels/labels.csv`. Rows are shuffled (seeded) and hold no judge
labels, generator or model names; `labels/key.json` maps each opaque `row_id` back to its item.

- 60 `claim` rows: a judged claim and the text of the sources it cites.
- No `question` rows (the code supports them; dropped on 2026-12-24 to save labelling time), so no
  person has checked the questions themselves.

**Sampling (changed on 2026-12-24, before any label or cross-check existed).** The judge accepts
nearly every claim, so a random sample would hold almost none of the cases that test it. Claims are
drawn from two strata:

- **hard:** the judge said no, or the NLI model or the cross-check disagrees with the judge;
- **easy:** all other claims.

The cross-check takes every hard claim first and fills up to 300 with random easy ones. The owner
labels come after it: up to 25 hard claims, the rest easy, shuffled, with nothing in the CSV that
tells them apart. The report weights each claim by the size of its stratum and gives the raw
disagreement count per stratum with an exact 95% CI. Zero disagreements among 35 easy claims would
only show that the error rate there is below about 10%.

**Planted errors** (`scripts/judge_probe.py`). 50 accepted claims get a source from another question
and 50 get one changed number or direction word. The share the judge and the NLI model reject shows
whether they can say no at all. Planted errors are easier than real ones.

Cells take `yes` or `no`. Leave a cell blank if unsure; blanks are counted and skipped. Use
`notes` for anything odd.

### Question rows

| Column | Answer `yes` when |
|---|---|
| `sensible` | the question is clear English and a researcher could plausibly ask it |
| `answerable_from_gold` | the abstract shown answers the question |
| `gold_correct` | the abstract shown is the paper the question is about |

For `trap` and `unindexed` rows, `answerable_from_gold` = `no` is the intended result. The
owner does not see the row's type.

### Claim rows

| Column | Answer `yes` when |
|---|---|
| `supported` | the source text shown states or directly implies the claim; partial support or support that needs outside knowledge is `no` |

### Edge cases

Decide by these rules so the labels stay consistent across the rows.

Question rows:
- **Vague reference** ("this research", "the proposed method"): `sensible` = `yes` if the
  question is still clear without the paper's title; add `deictic` in `notes`.
- **Generic question** that many papers could answer: `gold_correct` = `no`.
- **Partly answered** by the abstract: `answerable_from_gold` = `no`.
- **Trap** (a detail looks changed): `gold_correct` = `yes` if it is clearly about the paper
  shown; `answerable_from_gold` = `no` if the changed detail makes the abstract not answer it.

Claim rows:
- **Two facts, one supported**: `no`.
- **Stronger than the source** ("proves" where the source says "suggests", "always" where it
  says "often"): `no`.
- **Rounded numbers** (91.3% → "about 91%"): `yes`. A different number: `no`.
- **True from general knowledge** but not in the source text shown: `no`.
- **Several cited sources**: `yes` if the shown sources together state or directly imply it.
- **About the paper itself** ("the authors propose X"): judge whether the source says X.

### What is computed

- Question columns: yes-rate per question type.
- Claims: weighted agreement and Cohen's kappa for judge vs owner, NLI vs owner and judge vs
  Gemini 3.8 Flash, and how often the second rater says no when the first says yes.

Results: **TBD** (`results/arxiv/labels.json`).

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
