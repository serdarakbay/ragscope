# An exam for claim checkers

Status: approved by the owner on 2026-12-25.

## Why

Gemma writes the evaluation questions and also judges the claims. A second checker that has nothing to do
with Gemma would show whether the judge can be trusted, for free and without a rate limit. The DeBERTa NLI
model was set aside because its agreement with Gemma was at chance, but both say yes to 97 to 99% of
the claims there, so that number says little. It caught 94 of 100 planted errors in an exam made of
claims it had already accepted. So it gets a fair exam together with newer models.

## Candidates

| | Size | Licence |
|---|---|---|
| word overlap (share of the claim's words that are in the source) | none | the floor |
| DeBERTa NLI, whole abstract, as used so far | 0.4B | MIT |
| DeBERTa NLI, best single sentence | the same | |
| `yaxili96/FactCG-DeBERTa-v3-Large` | 0.4B | MIT |
| `lytang/MiniCheck-Flan-T5-Large` | 0.8B | MIT |

A larger one (Granite Guardian, 8B) is tried only if none of these passes.

## Exam

Claims of `results/arxiv/prompt_judge.json` that cite a source and that Gemma accepted. Code plants the
errors, not a language model:

- **number**: the first number is tripled;
- **direction**: a word such as "higher" or "improves" is reversed;
- **negation**: "not" is added after the first auxiliary verb;
- **other source**: the claim is held against another of the five papers found for the same question,
  one that the answer does not cite. This is a hard case, and some of these papers may support the claim
  after all, so 100% is not expected;
- **unchanged**: the claims as they are.

## Rule (written before the first run)

The questions are split in two halves. On the first, each model gets the highest threshold at which it
rejects at most 10% of the unchanged claims. On the second it must

1. reject at most 12% of the unchanged claims,
2. catch at least 90% of number, direction and negation errors together, and at least 80% of the other
   sources,
3. beat word overlap on both.

The best model that passes, by the mean of the two catch rates, becomes the second checker next to Gemma.
If none passes, that is the result. If word overlap passes, the exam is too easy and decides nothing.

Reported next to it, not part of the rule: how the scores separate the 300 claims that
`gemini-3.8-flash` accepted or rejected (AUC with its 95% interval).

## Limits

"Unchanged" claims are claims Gemma accepted, so a model that rejects a few of them may be right.
Planted errors are easier to see than real ones.
