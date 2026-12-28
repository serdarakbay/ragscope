"""Cited answer generation: numbered-source prompt, citation parsing, abstention detection."""

import re
import time
from dataclasses import dataclass

from ragscope.llm.base import LLMBadResponse, LLMClient

ABSTAIN_PHRASE = "Not enough evidence in the corpus."
PROMPT_VERSION = "m3-v1"

_SYSTEM = (
    "You answer questions using only the numbered sources provided. "
    "Cite every claim with the source number in square brackets as [n], for example [1] or [1, 3]. "
    "Do not use knowledge from outside the sources. "
    f"If the sources do not contain the answer, reply exactly: {ABSTAIN_PHRASE}"
)

# Other wordings, tried because the local model leaves many sentences without a citation (M5).
_RULE = (
    " End every sentence with the number of the source that supports it, also inside lists. "
    "Never write a sentence without a citation, and never write an introduction or a summary."
)
_EXAMPLE = (
    "\n\nExample of a correct answer:\n"
    "The method halves training time by skipping frozen layers [2]. It keeps accuracy within 0.3 "
    "points of the baseline [2]. A later study reports the same effect on larger models [4]."
)
_CHECK = (
    " Before you answer, compare every detail of the question (names, numbers, conditions) with "
    "the sources. If a detail does not match them or is missing from them, do not answer a similar "
    f"question instead: reply exactly: {ABSTAIN_PHRASE}"
)
# M6 round 1 exploratory rule (docs/EVAL_PROTOCOL.md section 14); defaults stay unchanged.
_SCOPE = (
    " If the question is about a specific paper, method, or study, answer using only the "
    "matching source; ignore the other sources and do not summarize them or say what they omit. "
    "Never combine facts from different sources as if they belonged to the same paper or method, "
    "even if two papers share a similar name. Only cite multiple sources when the question asks "
    "broadly across papers, and keep each paper's claims clearly separate."
)
# Server defaults by backend; historical evals keep PROMPT_VERSION (docs/DECISIONS.md).
LOCAL_VERSION = "cite-check"
GEMINI_VERSION = "cite-rule"
SYSTEMS = {
    PROMPT_VERSION: _SYSTEM,
    "cite-rule": _SYSTEM + _RULE,
    "cite-example": _SYSTEM + _RULE + _EXAMPLE,
    "cite-check": _SYSTEM + _RULE + _CHECK,
    "cite-check-scope": _SYSTEM + _RULE + _CHECK + _SCOPE,
}

# Matches [2], [1, 3]; adjacent groups like [1][2] are matched one after the other.
_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_PUNCT_RE = re.compile(r"[^\w\s]")


@dataclass(frozen=True)
class Answer:
    text: str
    cited_doc_ids: list[str]
    invalid_citations: list[int]
    abstained: bool
    uncited: bool
    seconds: float
    cached: bool
    backend: str
    model: str
    truncated: bool = False  # the reply used every token it was allowed, so it may be cut


def build_prompt(
    question: str, sources: list[dict], version: str = PROMPT_VERSION
) -> tuple[str, str]:
    """Return (system, prompt) with sources numbered [1]..[n]."""
    blocks = [
        f"[{i}] {source['title']}\n{source['text']}" for i, source in enumerate(sources, start=1)
    ]
    prompt = "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\n\nAnswer:"
    return SYSTEMS[version], prompt


def parse_citations(text: str, n_sources: int) -> tuple[list[int], list[int]]:
    """Return (valid, invalid) citation numbers, each in first-appearance order without repeats."""
    valid: list[int] = []
    invalid: list[int] = []
    for match in _CITATION_RE.finditer(text):
        for part in match.group(1).split(","):
            number = int(part)
            target = valid if 1 <= number <= n_sources else invalid
            if number not in target:
                target.append(number)
    return valid, invalid


def _normalize(text: str) -> str:
    return " ".join(_PUNCT_RE.sub(" ", text.lower()).split())


def is_abstention(text: str) -> bool:
    """True when the abstain phrase appears in `text`, ignoring case, spacing and punctuation."""
    return _normalize(ABSTAIN_PHRASE) in _normalize(text)


def answer_question(
    llm: LLMClient, question: str, sources: list[dict], version: str = PROMPT_VERSION
) -> Answer:
    """Ask `llm` for a cited answer from `sources` and parse its citations."""
    system, prompt = build_prompt(question, sources, version)
    started = time.perf_counter()
    try:
        res = llm.generate(prompt, system=system)
    except LLMBadResponse:
        # Blocked or empty generation: a non-answer, not an abstention. Transport errors propagate.
        return Answer(
            text="",
            cited_doc_ids=[],
            invalid_citations=[],
            abstained=False,
            uncited=True,
            seconds=time.perf_counter() - started,
            cached=False,
            backend=llm.backend,
            model=llm.model,
        )

    valid, invalid = parse_citations(res.text, len(sources))
    abstained = is_abstention(res.text)
    return Answer(
        text=res.text,
        cited_doc_ids=[sources[n - 1]["doc_id"] for n in valid],
        invalid_citations=invalid,
        abstained=abstained,
        uncited=not abstained and not valid,
        seconds=res.seconds,
        cached=res.cached,
        backend=res.backend,
        model=res.model,
        truncated=res.output_tokens >= getattr(llm, "max_tokens", float("inf")),
    )
