# M5 — LoRA fine-tune for cited answers: design (draft)

Status: approved by the owner (2026-12-24).

## Intent

The local 4B model finds and uses the right papers about as well as Gemini Flash Lite, but it leaves
28% of its claims without a citation (Gemini: 4%). Where it does cite, the source supports the claim
almost as often (0.98 against 0.99, same LLM judge). So there is one narrow habit to teach: **every
sentence that states something ends with its source.** The question to answer with numbers: does a
small LoRA teach that better than a better prompt does, without losing anything else?

## Goals

1. A deterministic measure of the habit, so progress does not depend on a judge.
2. A fair test: prompt changes first, LoRA second, both against today's model.
3. An adapter that runs on the existing vLLM server next to the base model.

## Non-goals

A better retriever, longer answers, a new base model, teaching facts about papers.

## Anti-goals (failure even if it "works")

- A gain a one-line prompt change would have given, reported as a LoRA gain.
- More citations that do not support their sentence.
- A model that abstains more, or less, and looks better for that reason.
- Training on any paper of the dev, test, calibration or confirmation questions.

## Measure

**Citation coverage:** the share of sentences in an answer (abstentions left out) that carry at least
one valid `[n]`. No model is needed to compute it. A sentence that only leads into a list counts too;
the rule is simple on purpose and the same for every system. On the M3 test answers it is 0.68 for the
local model and 0.95 for Gemini, so there is room to improve and a level to aim for.

## Steps

0. **Can the server do it? Yes (checked on 2026-12-24).** vLLM 0.35.0 with `--enable-lora
   --max-lora-rank 16` served four throwaway rank-16 adapters on the AWQ model. An all-zero adapter
   left 4 of 4 answers unchanged. Random ones changed all 4, for each kind of layer on its own: MLP,
   full attention (8 of 32 layers) and linear attention (the other 24). So all of them can be trained.
   Generation was about 10% slower with an adapter, and the server used 6.2 GB with
   `--gpu-memory-utilization 0.75`. Weight names: `base_model.model.model.language_model.layers.N...`.
1. **Prompt baseline.** Two or three variants of the answer prompt (an explicit rule for every
   sentence; one worked example), tuned on the dev and calibration questions. The best one is a
   system of its own in the final test. If it already closes the gap, that is the result, and the
   LoRA is judged by what it adds.
   **First result (2026-12-24, 445 questions used before, `scripts/tune_prompt.py`).** One added rule
   does nearly all of the work:

   | Prompt | Citation coverage | Right paper cited | Citation P | Refuses unindexed | NLI support of cited sentences |
   |---|---|---|---|---|---|
   | `m3-v1` (today) | 0.70 | 0.920 | 0.889 | 0.76 | 0.58 |
   | `cite-rule` | 0.96 | 0.927 | 0.864 | 0.70 | 0.49 |
   | `cite-example` | 0.97 | 0.920 | 0.863 | 0.68 | 0.42 |
   | `cite-check` | 0.96 | 0.927 | 0.883 | 0.76 | 0.50 |

   Gemini has 0.95 coverage on the M3 test answers. Fixed refusals of trap questions fall from 0.73 to
   0.45, but that is the measure, not the model: `cite-rule` more often says what is wrong with the
   question instead of refusing. Counted by an LLM judge (`scripts/judge_traps.py`), it falls for 8 of
   55 traps, the same as `m3-v1`. Open: the NLI support of cited sentences drops, so the claim judge has
   to check the added citations before any prompt becomes the default.
   Rule, written before that check (`scripts/judge_prompts.py`, 200 of the same questions, both
   prompts): `cite-check` replaces `m3-v1` if faithfulness rises (95% CI above 0) and the support of
   cited claims does not fall by more than 0.03 (lower end of the 95% CI above -0.03). These questions
   were used before, so the number itself is not reported as a test result.
   **Outcome (2026-12-25): the rule is met.** Faithfulness 0.952 against 0.756, +0.195 [+0.158,
   +0.234]; support of cited claims 0.994 against 0.990, +0.004 [-0.004, +0.013]; claims without a
   citation 34 of 818 against 233 of 870. It falls for 7 of 55 traps (`m3-v1`: 8). The server now
   uses `cite-check` for the local model.
2. **Training data from the model itself.** Questions from papers no set uses (written by Gemma, as
   before, about 3,000: 70% answerable, 15% with the right paper left out, 15% trap). The local model
   answers each several times; an answer is kept only if every sentence has a valid citation, the
   right paper is cited, and the NLI model accepts each sentence for its source. Unanswerable
   questions keep only the abstain phrase. This teaches the model its own best behaviour and needs no
   other model's text, so no provider's terms on training with their output apply.
   Open since 2026-12-25: 4-bit training is advised against for Qwen3.5
   (https://unsloth.ai/docs/models/qwen3.5/fine-tune); in 16 bits the 2B needs about 5 GB and the
   4B about 10 GB. 1,000 of the 3,000 questions are written (767 answerable, 233 trap).
3. **Train** QLoRA on Qwen3.5-4B on a Colab T4. First 100 steps to measure speed and memory, then one
   full run, at most two more for the learning rate. Vision layers stay out.
4. **Final test, once,** on a new set of 240 answerable, 40 unindexed and 20 trap questions, served by
   vLLM exactly as in production: today's model, best prompt, LoRA, LoRA with best prompt.

## Test (fixed before step 4)

- **Primary:** citation coverage, LoRA against the best prompt, paired bootstrap 95% CI and
  randomization test over the questions both answer.
- **Must not get worse** (reported next to it, with a margin of 0.03): citation recall, abstention on
  answerable questions, abstention on unindexed and trap questions.
- **Secondary:** faithfulness with the same Gemma judge, which shows whether the added citations are
  right; citation precision; answer length; speed.
- A null result is reported with its interval, together with what the prompt achieved.

## Cost

Data: free Gemma calls and local GPU time. Training: about 3,000 examples of 1,600 tokens for 2 to 3
epochs. An assumed 200 to 600 tokens/s on a T4 gives 5 to 20 hours and roughly 10 to 35 of the 200
Colab units. That speed is a guess until the 100-step run measures it.

## Risks

- **An adapter that silently does nothing** because module names differ: step 0 fixed the names, and
  outputs with and without the trained adapter are compared again.
- **Training and serving differ in quantization** (bitsandbytes against AWQ): only the served version
  is scored.
- **T4 has no bf16;** the hybrid layers of Qwen3.5 may train slowly or unstably in fp16.
- **Colab stops:** checkpoints go to Drive every few minutes.

## Decisions (owner, 2026-12-24)

1. Prompt first, then LoRA.
2. Training data from the model itself.
3. At most **80** of the 200 Colab units.
