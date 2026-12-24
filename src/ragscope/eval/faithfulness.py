"""Claim-level faithfulness: split each answer into claims, judge every claim blind, NLI check.

`judge-answers` reads `<generator>__<split>.json` from the answer runner and writes
`<generator>__<split>__faithfulness.json` next to it. Abstaining and empty answers are left out
(they are reported as the abstention rate). Each claim is judged against the text of the sources
it cites (title + abstract); a claim with no valid citation counts as unsupported without a call.
The judge never sees which system wrote the answer, and the claims of all answers are judged in
one seeded random order. Unparseable verdicts are stored as `None`, counted, and left out of
faithfulness (supported claims / judged claims, per answer).

A claim's citations are limited to the [n] numbers the answer itself wrote, so the splitter
cannot turn an uncited sentence into a cited claim.

The NLI signal (optional, `nli_model`) is the entailment probability of a cross-encoder with a
cited source as premise and the claim as hypothesis, scored per cited source (so truncation
cannot drop a source) and maxed over them; a claim counts as entailed at >= 0.5.

`cross-check` re-judges a seeded sample of judged claims with a second judge and stops cleanly
when its token budget runs out. It records the tokens spent in this run (0 on a fully cached
rerun) and the model's total spend from its budget file.
"""

import datetime as dt
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from ragscope.config import AnswerEvalConfig, PipelineConfig, load_config, load_llm_config
from ragscope.data.beir import dataset_name, load_dataset
from ragscope.data.dataset import Dataset
from ragscope.eval.sampling import NLI_THRESHOLD, draw, is_hard, weighted_agreement
from ragscope.eval.stats import bootstrap_ci, kappa_ci
from ragscope.generate.answer import parse_citations
from ragscope.hf import load_local_first
from ragscope.llm import BudgetExceeded, make_client
from ragscope.llm.base import LLMBadResponse, LLMClient

PROMPT_VERSION = "m3-v1"

_SYSTEM = "You check scientific text carefully. Follow the output format exactly."
CLAIMS_PROMPT = (
    "Split the answer below into short, self-contained factual claims. For each claim, keep the "
    "source numbers in square brackets that the answer gives for it. Return only a JSON list "
    'like [{{"claim": "...", "citations": [1]}}], with an empty citations list for a claim that '
    "has no source number.\n\n"
    "Answer:\n{answer}"
)
JUDGE_PROMPT = (
    "Does the source below support the claim? Say yes only if the source states or directly "
    "implies everything in the claim. Reply with yes or no only.\n\n"
    "Claim: {claim}\n\n"
    "Source:\n{source}"
)

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z]+")


@dataclass(frozen=True)
class Claim:
    text: str
    citations: list[int]


def _parse_claims(text: str) -> list[Claim] | None:
    """The JSON claim list in `text` (code fences and preamble allowed), or None if broken."""
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end < start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except ValueError:
        return None
    if not isinstance(data, list) or not data:
        return None
    claims = []
    for entry in data:
        if not isinstance(entry, dict):
            return None
        claim, citations = entry.get("claim"), entry.get("citations")
        if not isinstance(claim, str) or not claim.strip() or not isinstance(citations, list):
            return None
        if not all(type(n) is int for n in citations):
            return None
        claims.append(Claim(claim.strip(), citations))
    return claims


def _sentence_claims(answer_text: str) -> list[Claim]:
    """Fallback: one claim per sentence, with the [n] numbers found in that sentence."""
    claims = []
    for sentence in _SENTENCE_RE.split(answer_text.strip()):
        if sentence.strip():
            # Every number is kept here; numbers out of range are sorted out when judging.
            numbers, _ = parse_citations(sentence, sys.maxsize)
            claims.append(Claim(sentence.strip(), numbers))
    return claims


def split_claims(llm: LLMClient, answer_text: str) -> tuple[list[Claim], bool]:
    """Return (claims, fallback). Broken or blocked LLM output falls back to sentence split."""
    try:
        reply = llm.generate(CLAIMS_PROMPT.format(answer=answer_text), system=_SYSTEM).text
    except LLMBadResponse:
        return _sentence_claims(answer_text), True
    claims = _parse_claims(reply)
    if claims is None:
        return _sentence_claims(answer_text), True
    return claims, False


def _parse_verdict(reply: str) -> bool | None:
    words = _WORD_RE.findall(reply.lower())
    first = words[0] if words else ""
    return {"yes": True, "no": False}.get(first)


def judge_claim(llm: LLMClient, claim: str, source_text: str | None) -> bool | None:
    """True/False from the judge, None if its reply is not yes/no. No source: False, no call."""
    if not source_text:
        return False
    prompt = JUDGE_PROMPT.format(claim=claim, source=source_text)
    try:
        reply = llm.generate(prompt, system=_SYSTEM).text
    except LLMBadResponse:
        return None
    return _parse_verdict(reply)


def judge_claims(
    llm: LLMClient, items: list[dict], seed: int, workers: int = 1
) -> list[bool | None]:
    """Judge `{claim, source_text}` items in a seeded random order; labels in input order.

    `workers` > 1 sends calls concurrently (they wait on the API, not the CPU); the cache key has
    no worker count, so labels are the same."""
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    labels: list[bool | None] = [None] * len(items)

    def judge(i: int) -> None:
        labels[i] = judge_claim(llm, items[i]["claim"], items[i]["source_text"])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(judge, order))
    return labels


def faithfulness(answer_claim_labels: list[bool]) -> float:
    """Supported claims / all claims of one answer (unparseable verdicts dropped by the caller)."""
    return sum(answer_claim_labels) / len(answer_claim_labels)


def nli_entailment(model_name: str, pairs: list[tuple[str, str]]) -> list[float]:
    """Entailment probability for each (premise, hypothesis) pair from an NLI cross-encoder."""
    if not pairs:
        return []
    from sentence_transformers import CrossEncoder

    model = load_local_first(CrossEncoder, model_name)
    columns = {label.lower(): i for i, label in model.config.id2label.items()}
    if "entailment" not in columns:
        raise ValueError(f"{model_name} has no entailment label: {model.config.id2label}")
    probs = model.predict(pairs, apply_softmax=True, show_progress_bar=False)
    return [float(p[columns["entailment"]]) for p in probs]


def _doc_text(dataset: Dataset, doc_id: str) -> str:
    return f"{dataset.docs[doc_id].title}\n{dataset.docs[doc_id].text}"


def cited_source_text(dataset: Dataset, doc_ids: list[str]) -> str | None:
    """Title and abstract of each cited doc, as the judge sees them; None when nothing is cited."""
    if not doc_ids:
        return None
    return "\n\n".join(_doc_text(dataset, d) for d in doc_ids)


def kappa_summary(pairs: list[tuple[bool, bool]], seed: int, names: tuple[str, str]) -> dict | None:
    """Cohen's kappa with bootstrap 95% CI over (rater a, rater b) pairs; None if no pairs.

    `prevalence` is each rater's share of True labels, so a kappa driven by one rater giving
    (almost) a single label is visible next to it.
    """
    if not pairs:
        return None
    a, b = [x for x, _ in pairs], [y for _, y in pairs]
    kappa, lo, hi = kappa_ci(a, b, seed=seed)
    return {
        "kappa": kappa,
        "ci_low": lo,
        "ci_high": hi,
        "n": len(pairs),
        "prevalence": {names[0]: sum(a) / len(a), names[1]: sum(b) / len(b)},
    }


def _mean_ci(values: list[float], seed: int) -> dict | None:
    if not values:
        return None
    mean, lo, hi = bootstrap_ci(values, seed=seed)
    return {"mean": mean, "ci_low": lo, "ci_high": hi, "n": len(values)}


def answers_dir(pipe_cfg: PipelineConfig) -> Path:
    return pipe_cfg.results_dir / dataset_name(pipe_cfg.dataset) / "answers"


def _answer_claims(row: dict, claims: list[Claim]) -> list[dict]:
    n_sources = len(row["context"])
    valid_written, invalid_written = parse_citations(row["answer"], n_sources)
    written = set(valid_written) | set(invalid_written)
    out = []
    for index, claim in enumerate(claims):
        # Without repeats, in order, and only numbers the answer itself wrote.
        numbers = [n for n in dict.fromkeys(claim.citations) if n in written]
        valid = [n for n in numbers if 1 <= n <= n_sources]
        out.append(
            {
                "qid": row["qid"],
                "claim_index": index,
                "text": claim.text,
                "citations": claim.citations,
                "cited_doc_ids": [row["context"][n - 1] for n in valid],
                "invalid_citations": [n for n in numbers if not 1 <= n <= n_sources],
            }
        )
    return out


def judge_answers(cfg: AnswerEvalConfig, generator: str, split: str = "test") -> Path:
    """Split, judge (and NLI-score) the claims of one generator's answers; write the result."""
    if generator not in cfg.generators:
        raise ValueError(f"unknown generator {generator!r}; choose one of {sorted(cfg.generators)}")
    pipe_cfg = load_config(cfg.pipeline_config)
    answers_path = answers_dir(pipe_cfg) / f"{generator}__{split}.json"
    if not answers_path.is_file():
        raise FileNotFoundError(f"answers not found: {answers_path}; run eval-answers first")
    record = json.loads(answers_path.read_text(encoding="utf-8"))
    dataset = load_dataset(pipe_cfg.dataset, pipe_cfg.split)
    judge = make_client(load_llm_config(cfg.judge_llm), pipe_cfg.cache_dir)

    answers, claims = [], []
    answered = [
        row for row in record["per_question"] if not row["abstained"] and row["answer"].strip()
    ]
    with ThreadPoolExecutor(max_workers=cfg.llm_workers) as pool:
        splits = list(pool.map(lambda row: split_claims(judge, row["answer"]), answered))
    for row, (row_claims, fallback) in zip(answered, splits, strict=True):
        answers.append({"qid": row["qid"], "type": row["type"], "fallback": fallback})
        claims.extend(_answer_claims(row, row_claims))

    sources = [cited_source_text(dataset, c["cited_doc_ids"]) for c in claims]
    items = [{"claim": c["text"], "source_text": s} for c, s in zip(claims, sources, strict=True)]
    verdicts = judge_claims(judge, items, cfg.seed, workers=cfg.llm_workers)
    nli: list[float | None] = [None] * len(claims)
    if cfg.nli_model:
        # One pair per (claim, cited source); a claim's score is its best-supporting source.
        owners, pairs = [], []
        for i, claim in enumerate(claims):
            for doc_id in claim["cited_doc_ids"]:
                owners.append(i)
                pairs.append((_doc_text(dataset, doc_id), claim["text"]))
        for i, score in zip(owners, nli_entailment(cfg.nli_model, pairs), strict=True):
            nli[i] = score if nli[i] is None else max(nli[i], score)
    for claim, verdict, score in zip(claims, verdicts, nli, strict=True):
        claim["judge"] = verdict
        claim["nli"] = score

    for answer in answers:
        labels = [c["judge"] for c in claims if c["qid"] == answer["qid"]]
        known = [v for v in labels if v is not None]
        answer["n_claims"] = len(labels)
        answer["n_unparseable"] = len(labels) - len(known)
        answer["faithfulness"] = faithfulness(known) if known else None

    scored = [a for a in answers if a["faithfulness"] is not None]
    types = sorted({a["type"] for a in scored})
    agreement = None
    if cfg.nli_model:
        pairs = [
            (c["judge"], c["nli"] >= NLI_THRESHOLD)
            for c in claims
            if c["judge"] is not None and c["nli"] is not None
        ]
        agreement = kappa_summary(pairs, cfg.seed, ("judge", "nli"))
    result = {
        "generator": record["generator"],
        "judge": {"backend": judge.backend, "model": judge.model},
        "prompt_version": PROMPT_VERSION,
        "split": split,
        "nli_model": cfg.nli_model,
        "nli_threshold": NLI_THRESHOLD,
        "n_answers": len(answers),
        "n_excluded": len(record["per_question"]) - len(answers),  # abstained or empty
        "n_claims": len(claims),
        "n_fallback_answers": sum(a["fallback"] for a in answers),
        "n_unparseable": sum(v is None for v in verdicts),
        "order_note": (
            "claims are judged in one seeded random order within this generator's run; "
            "generators are judged in separate runs"
        ),
        "faithfulness": {
            "all": _mean_ci([a["faithfulness"] for a in scored], cfg.seed),
            **{
                t: _mean_ci([a["faithfulness"] for a in scored if a["type"] == t], cfg.seed)
                for t in types
            },
        },
        "judge_nli_agreement": agreement,
        "per_answer": answers,
        "claims": claims,
        "finished_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    path = answers_dir(pipe_cfg) / f"{generator}__{split}__faithfulness.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return path


def load_judged_claims(cfg: AnswerEvalConfig, split: str = "test") -> list[dict]:
    """Judged claims of every configured generator, each tagged with its generator name."""
    pipe_cfg = load_config(cfg.pipeline_config)
    claims = []
    for generator in sorted(cfg.generators):
        path = answers_dir(pipe_cfg) / f"{generator}__{split}__faithfulness.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"judged answers not found: {path}; run judge-answers --generator {generator}"
            )
        for claim in json.loads(path.read_text(encoding="utf-8"))["claims"]:
            claims.append({"generator": generator, **claim})
    return claims


def cross_check(cfg: AnswerEvalConfig) -> Path:
    """Re-judge a stratified sample of judged claims with `cross_check_llm`; stop at its budget.

    Every hard claim (see `eval/sampling.py`) goes first, so a budget stop only shortens the easy
    part of the sample."""
    pipe_cfg = load_config(cfg.pipeline_config)
    pool = [c for c in load_judged_claims(cfg) if c["cited_doc_ids"] and c["judge"] is not None]
    n = cfg.cross_check_n
    sample, population = draw(pool, [is_hard(c) for c in pool], n, n, random.Random(cfg.seed))
    dataset = load_dataset(pipe_cfg.dataset, pipe_cfg.split)
    llm_cfg = load_llm_config(cfg.cross_check_llm)
    llm = make_client(llm_cfg, pipe_cfg.cache_dir)
    inner = getattr(llm, "inner", llm)  # CachedClient wraps the budgeted client
    tokens_before = getattr(inner, "tokens_used", None)

    items, stopped = [], False
    for stratum, claim in sample:
        source = cited_source_text(dataset, claim["cited_doc_ids"])
        try:
            verdict = judge_claim(llm, claim["text"], source)
        except BudgetExceeded:
            stopped = True
            break
        items.append(
            {
                "generator": claim["generator"],
                "qid": claim["qid"],
                "claim_index": claim["claim_index"],
                "stratum": stratum,
                "judge": claim["judge"],
                "cross_check": verdict,
            }
        )

    both = [
        (i["stratum"], i["judge"], i["cross_check"]) for i in items if i["cross_check"] is not None
    ]
    tokens_after = getattr(inner, "tokens_used", None)
    result = {
        "judge_model": load_llm_config(cfg.judge_llm).model,
        "cross_check_model": llm.model,
        "prompt_version": PROMPT_VERSION,
        "n_sampled": len(sample),
        "n_judged": len(items),
        "n_unparseable": len(items) - len(both),
        "stopped_at_budget": stopped,
        "tokens_spent_this_run": (None if tokens_before is None else tokens_after - tokens_before),
        "tokens_used_total": tokens_after,  # the model's budget file, all runs
        "budget_tokens": llm_cfg.budget_tokens,
        "agreement": weighted_agreement(both, population),
        "items": items,
        "finished_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    path = pipe_cfg.results_dir / dataset_name(pipe_cfg.dataset) / "cross_check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return path
