"""Training examples for the LoRA, made from the local model's own answers (M5 LoRA design, step 2).

Three kinds of questions:
  answerable  the right paper is among the sources; a kept answer cites it, cites in every
              sentence, and the NLI model finds each sentence in a source it cites
  withheld    an answerable question with the right paper taken out of the sources
  trap        no paper answers the question
For the last two only the exact abstain phrase is kept.
"""

import hashlib
from collections import Counter
from collections.abc import Callable, Iterable

from ragscope.data.dataset import Doc
from ragscope.eval.coverage import citation_coverage, sentences
from ragscope.eval.sampling import NLI_THRESHOLD
from ragscope.generate.answer import ABSTAIN_PHRASE, Answer, build_prompt, parse_citations

KINDS = ("answerable", "withheld", "trap")


def draw(ids: Iterable[str], n: int, seed: int) -> set[str]:
    """`n` ids in the order of a seeded hash, so a set that grows keeps nearly the same draw."""
    return set(sorted(ids, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).digest())[:n])


def check_disjoint(items: list[dict], others: dict[str, set[str]]) -> None:
    """Raise if the paper behind any training question is one of another set (name -> papers)."""
    papers = {i["source_id"] for i in items}
    shared = {name: sorted(papers & other) for name, other in others.items() if papers & other}
    if shared:
        found = "; ".join(f"{name}: {', '.join(ids[:5])}" for name, ids in shared.items())
        raise ValueError(f"training papers also used in other question sets ({found})")


def plan(
    items: list[dict],
    rankings: dict[str, list[str]],
    k: int,
    withheld_share: float,
    seed: int,
    exclude: frozenset[str] = frozenset(),
) -> tuple[list[dict], int]:
    """Give every question its kind and its `k` sources. Also returns how many answerable
    questions were left out because the search did not find their paper.

    `withheld_share` is a share of all `items`. A paper taken out is replaced by the next one of
    the ranking. `exclude` are papers of the evaluation sets, never used as a source.
    """
    answerable = [i["qid"] for i in items if i["type"] == "answerable"]
    n_withheld = round(withheld_share * len(items))
    if n_withheld > len(answerable):
        raise ValueError(f"{n_withheld} withheld questions wanted, {len(answerable)} answerable")
    withheld = draw(answerable, n_withheld, seed)
    questions, missed = [], 0
    for item in items:
        kind = "withheld" if item["qid"] in withheld else item["type"]
        out = exclude | {item["gold"]} if kind == "withheld" else exclude
        context = [d for d in rankings[item["qid"]] if d not in out][:k]
        if len(context) < k:
            raise ValueError(f"{item['qid']}: {len(context)} sources left, {k} needed")
        if kind == "answerable" and item["gold"] not in context:
            missed += 1
            continue
        questions.append(
            {
                "qid": item["qid"],
                "question": item["question"],
                "kind": kind,
                "gold": item["gold"] if kind == "answerable" else None,
                "paper": item["source_id"],
                "context": context,
            }
        )
    return questions, missed


def reject_reason(question: dict, answer: Answer) -> str | None:
    """The first rule the answer breaks, or None. The NLI check comes later, in `choose`."""
    text = answer.text.strip()
    if not text:
        return "empty"
    if question["kind"] != "answerable":
        return None if text == ABSTAIN_PHRASE else "not_the_abstain_phrase"
    if answer.abstained:
        return "abstained"
    if answer.invalid_citations:
        return "invalid_citation"
    if citation_coverage(text, len(question["context"])) != 1.0:
        return "uncited_sentence"
    if question["gold"] not in answer.cited_doc_ids:
        return "right_paper_not_cited"
    if not text.rstrip(" *").endswith((".", "!", "?", "]", ")")):  # stopped at max_tokens
        return "cut_off"
    return None


def _sentence_pairs(question: dict, text: str, docs: dict[str, Doc]) -> list[list[tuple]]:
    """For each sentence, one (source, sentence) pair per source it cites."""
    context = question["context"]
    return [
        [
            (f"{docs[context[n - 1]].title}\n{docs[context[n - 1]].text}", sentence)
            for n in parse_citations(sentence, len(context))[0]
        ]
        for sentence in sentences(text)
    ]


def _mean(values: list[int]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def choose(
    questions: list[dict],
    samples: list[list[Answer]],
    docs: dict[str, Doc],
    score: Callable[[list[tuple[str, str]]], list[float]],
) -> tuple[dict[str, Answer], dict]:
    """The first sample of each question that passes every rule, and the counts per kind.

    `samples[s][q]` answers `questions[q]`. `score` gives the entailment probability of
    (source, sentence) pairs; it is called once, with the pairs of all answers that got that far.
    A sentence is supported if any source it cites reaches NLI_THRESHOLD.
    """
    reasons = {
        (q, s): reject_reason(question, answers[q])
        for q, question in enumerate(questions)
        for s, answers in enumerate(samples)
    }
    parts = {
        (q, s): _sentence_pairs(questions[q], samples[s][q].text, docs)
        for (q, s), reason in reasons.items()
        if reason is None and questions[q]["kind"] == "answerable"
    }
    pairs = [pair for groups in parts.values() for group in groups for pair in group]
    scores = iter(score(pairs) if pairs else [])
    for key, groups in parts.items():
        best = [max([next(scores) for _ in group]) for group in groups]
        if min(best) < NLI_THRESHOLD:
            reasons[key] = "not_supported"

    kept: dict[str, Answer] = {}
    for (q, s), reason in reasons.items():
        if reason is None:
            kept.setdefault(questions[q]["qid"], samples[s][q])

    stats = {}
    for kind in KINDS:
        of_kind = {key: r for key, r in reasons.items() if questions[key[0]]["kind"] == kind}
        qids = [q["qid"] for q in questions if q["kind"] == kind]
        stats[kind] = {
            "questions": len(qids),
            "samples": len(of_kind),
            "passed": sum(r is None for r in of_kind.values()),
            "kept": sum(qid in kept for qid in qids),
            "rejected": dict(sorted(Counter(r for r in of_kind.values() if r).items())),
        }
        if kind == "answerable":  # do the filters favour short answers?
            answered = [r for r in of_kind if reasons[r] not in ("empty", "abstained")]
            stats[kind]["mean_sentences"] = {
                "sampled": _mean([len(sentences(samples[s][q].text)) for q, s in answered]),
                "kept": _mean([len(sentences(kept[i].text)) for i in qids if i in kept]),
            }
    return kept, stats


def to_example(question: dict, answer: Answer, docs: dict[str, Doc], version: str) -> dict:
    """One chat-format row, with the same prompt text the model gets when it answers."""
    sources = [{"title": docs[d].title, "text": docs[d].text} for d in question["context"]]
    system, prompt = build_prompt(question["question"], sources, version)
    return {
        "qid": question["qid"],
        "kind": question["kind"],
        "paper": question["paper"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer.text.strip()},
        ],
    }


def split_by_paper(rows: list[dict], val_share: float, seed: int) -> tuple[list[dict], list[dict]]:
    """(train, validation), with all rows of one paper on the same side."""
    papers = {r["paper"] for r in rows}
    val = draw(papers, round(val_share * len(papers)), seed)
    return [r for r in rows if r["paper"] not in val], [r for r in rows if r["paper"] in val]
