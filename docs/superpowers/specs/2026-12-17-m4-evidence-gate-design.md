# M4 — Evidence gate and run-to-run variance: design

Status: approved by the owner (2026-12-17). Brief: `RAGSCOPE_PROMPT.md` §2 (step 4), §6 (`/ask`),
§7.2, §7.4, §9 (M4). Builds on M3 (answer set, `/ask`, answer eval, judge); M4 runs start only
after the M3 results are in.

## Intent

ragscope should know when it does not know. M3 lets the model say "Not enough evidence in the
corpus." on its own. M4 adds a check before the LLM is called: if the retrieved evidence looks
weak, abstain without generating. The owner wants to answer, with numbers: "at what coverage does
the system keep its error rate at 10%, which retrieval signal tells it that, and does the gate do
better than the model's own abstention?" Run-to-run variance answers a second question: "if I ask
the same thing twice, do I get the same answer and the same abstain decision?"

## Goals

1. A **calibration set** of new arXiv questions, built like the M3 answer set, used only to fit
   and choose the gate.
2. **Confidence signals** from one retrieval: top reranker score, top1−top2 score margin,
   dense/BM25 agreement (overlap of top-k), each alone and combined.
3. A **gate** in the pipeline, after retrieval and before generation, with a threshold chosen on
   the calibration set; `/ask` can switch it on and returns the evidence score.
4. **Abstention eval on the M3 test split** (§7.2): risk–coverage curves, AURC, correct-abstention
   and false-abstention rates; gate vs the model's own abstention vs both.
5. **Run-to-run variance** (§7.4) for the local model and Gemini.

## Non-goals

- Agent mode, web UI, Docker (M5).
- A gate on BEIR (no unanswerable queries there).
- Catching wrong answers built on correct evidence: the gate sees retrieval only (see Risk).

## Anti-goals (failure even if it "works")

- The threshold or the signal choice touching the test split.
- A gate number in the docs without where its threshold came from (calibration set, rule, value).
- Any number in docs that does not come from a file in `results/`.

## Constraints

- Same hardware and budget rules as M3: 8 GB GPU, free-tier Gemini by default, the paid key only
  with a cost shown first and a cap the owner sets.
- Tests never skip; LLM calls in tests use the fake backend.

## Decisions made with the owner (2026-12-17)

1. **Calibration data: a new set** (not cross-validation on test, not synthetic BEIR negatives).
2. **Risk is retrieval-level** for calibration and the primary result; answer-level (judge) is a
   secondary result on test only.
3. **Signals:** each alone plus a logistic regression over all three; pick by AURC on the
   calibration set; report all.
4. **Threshold rule: target risk 10%** — the widest coverage whose risk on the calibration set is
   at most 0.10.
5. **Variance:** local model on vLLM over the whole test split, 3 runs at concurrency 1 and 3 at
   concurrency 8; Gemini (`gemini-3.5-flash-lite`) over the whole test split, 3 runs, on the paid
   key with its own budget counter and a cap the owner sets after seeing the price.
6. **Approach A** (below): the gate is a pipeline stage used by both `/ask` and the eval.

## Approaches

- **A. Gate as a pipeline stage (chosen).** Signals from the retrieval result; a calibration
  script picks signal and threshold and writes them to a config; `/ask` gets a `gate` toggle and an
  evidence score; a gate abstention skips the LLM call; the eval uses the same code.
- **B. Gate only in the eval.** Less code, but the product never abstains on weak evidence, which
  is the behaviour the brief asks for.
- **C. A with one fixed signal, no combined model.** Simplest, but would not show whether
  combining signals helps. A keeps C's simplicity when a single signal wins.

## Design

### Calibration set

- `ragscope build-answer-set` gains a way to build a second, disjoint set (split `calib`): new seed,
  papers not used by the M3 set, the M3 prompts (`m3-v1`), the same screening, the same
  `max_jaccard` from M3. Output next to the M3 set, never mixed into it.
- Size: 100 answerable, 60 unindexed, 40 trap (builder's call on the 60/40 split; the brief's
  test set has about 2:1 unindexed to trap). Estimated ~1.5–2 h of free-tier Gemma calls.
- Flagged unindexed items are kept apart, as in M3: left out of fitting and reported separately.

### Risk (retrieval-level)

For each question, with the serve retrieval and top `k_context` = 5:
- answerable: an error if the gold paper is not among the 5 sources;
- unindexed (not flagged) and trap: an error if the system answers (does not abstain).

Coverage = share of questions answered. Risk = errors among answered questions. A risk–coverage
curve sorts questions by confidence; AURC is the area under it.

Traps keep their source paper in the index, so retrieval looks confident on them; the gate is not
expected to catch them. That is reported as a finding (what the gate cannot see), not hidden.

### Signals and the gate

- Signals from one query's retrieval: top reranker score (the highest cross-encoder score over
  the 5 context docs; the reranker only scores them and never reorders the context, so the M3
  answers stay valid for "gate then model"; author's call, 2026-12-17); top1−top2 margin (of the final ranking's
  scores); overlap of the dense and BM25 top-k (k = 10, builder's call). Agreement needs hybrid
  retrieval, which the arXiv default is.
- Candidates: each signal alone (threshold on the raw value) and a logistic regression over the
  three. Choose by AURC on the calibration set; the logistic model's AURC is estimated by 5-fold
  cross-validation on the calibration set so it is not judged on its own training data.
- Threshold: the rule in decision 4. If no threshold reaches 0.10, the gate uses the lowest-risk
  point and the docs say so (builder's call).
- The chosen signal (and model weights) and threshold are written to a gate config committed to
  the repo, with the calibration set's hash.
- If the reranker signal is chosen, `/ask` with the gate on runs the reranker; its latency is
  reported.
- Code lives in `src/ragscope/gate/` (brief §8). The logistic regression (3 features, L2) is fitted
  with `scipy.optimize`, already a dependency; no scikit-learn (author's call: no new dependency
  for a 3-weight model).
- The gate is calibrated and evaluated with rewrite `none`, as the M3 answer eval; with another
  rewrite mode `/ask` still applies it, and the docs say it was not calibrated for that.

### `/ask` and the pipeline

- `/ask` takes `gate: bool` (server default from config). The response adds `evidence_score`
  and a `gate` block (signal, threshold, passed). A gate abstention returns the M3 abstain phrase
  with `abstained: true` and a reason `gate`, and calls no LLM. Per-stage latency gets a `gate`
  key.
- `/search` may return the evidence score as well (builder's call).

### Abstention eval on test

Run on the M3 test split (after `max_jaccard`), with the gate's fixed config:
- risk–coverage curve and AURC per signal (including the losers), at retrieval level;
- correct-abstention rate on unanswerable (unindexed and trap reported apart, flagged apart) and
  false-abstention rate on answerable;
- three systems compared: model only (M3), gate only, gate then model; paired bootstrap CIs
  against model only (M1/M3 convention);
- secondary, answer level: faithfulness and citation metrics of the answered questions under each
  system, from the M3 judge results (no new judge calls for already judged answers).

### Run-to-run variance

- Repeats bypass the LLM cache but stay resumable: each repeat is cached under its own key (the
  repeat number is part of the key), so a crash never re-buys a finished repeat.
- Local model on vLLM: 3 repeats at concurrency 1, 3 at concurrency 8 (generation of answers on the
  whole test split). Gemini: 3 repeats over the whole test split on the paid key, own budget.
- Reported per generator: share of questions whose answer text changes between runs, whose
  abstain decision flips, and whose cited set changes; pairwise and across all 3. For vLLM, c=1 vs
  c=8 says whether batching changes outputs.

## Order of work

1. Calibration set (free-tier Gemma, runs in the background).
2. Signals, gate stage, calibration script, `/ask` changes, unit tests (gate and calibration must
   have unit tests, brief §8).
3. Calibrate; freeze the gate config.
4. Abstention eval on test; risk–coverage figures.
5. Variance runs (owner approves the Gemini cost first).
6. Report section, DECISIONS, README, OGRENME_NOTLARI (Turkish, with interview Q&A).

## Left to the builder

The k for agreement, the 60/40 split of unanswerable types, behaviour when 10% risk is not
reachable, whether `/search` returns the evidence score, file and module names, figure styling.
