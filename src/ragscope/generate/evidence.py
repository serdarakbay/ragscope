"""Which sentence of a cited abstract is closest to the claim it is cited for?

For every citation in an answer: the answer sentence it belongs to, and the sentence of that source
that shares the most words with it. No model is needed. Shared words are not proof, so the page only
says that the sentence has the most words in common.
"""

import re
from dataclasses import asdict, dataclass

from ragscope.eval.coverage import _CITATION, _END, _WORD, leads

MIN_SCORE = 0.3  # share of the claim's words; below it no sentence is shown


@dataclass(frozen=True)
class Evidence:
    at: int  # position in the answer of the bracket, e.g. of "[1, 2]"
    n: int  # the source
    start: int  # the sentence in that source's abstract
    end: int
    score: float


def spans(text: str) -> list[tuple[int, int]]:
    """Positions of the sentences of `text`, without the space around them."""
    cuts = [0, *(x for m in _END.finditer(text) for x in m.span()), len(text)]
    out = []
    for start, end in zip(cuts[::2], cuts[1::2], strict=True):
        piece = text[start:end]
        if _WORD.search(piece):
            left = len(piece) - len(piece.lstrip())
            out.append((start + left, start + len(piece.rstrip())))
    return out


def claims(answer: str, n_sources: int) -> list[tuple[int, int, str]]:
    """(position of the bracket, source number, the sentence it is cited for) in reading order.
    A citation after the full stop, or alone on its line, belongs to the sentence before it,
    unless it leads its own ("[1] A. [2] B.")."""
    parts = [(s, e, _CITATION.sub("", answer[s:e]).strip(" .*")) for s, e in spans(answer)]
    out = []
    for m in _CITATION.finditer(answer):
        before = [p for p in parts if p[0] <= m.start() and _WORD.search(p[2])]
        if not before:
            continue
        start, _, text = before[-1]
        lead = answer[start : m.start()]
        line = answer.rfind("\n", 0, m.start()) + 1
        own = leads(answer[line:].split("\n")[0], m.start() - line)
        if len(before) > 1 and not own and not _WORD.search(_CITATION.sub("", lead)):
            text = before[-2][2]  # "... done. [1] The next sentence"
        numbers = dict.fromkeys(int(x) for x in re.findall(r"\d+", m[0]))
        out += [(m.start(), n, text) for n in numbers if 1 <= n <= n_sources]
    return out


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 3 or w.isdigit()}


def shared(claim: str, sentence: str) -> float:
    """The share of the claim's words that the sentence has too."""
    return len(words(claim) & words(sentence)) / max(len(words(claim)), 1)


def closest_sentences(answer: str, abstracts: list[str]) -> list[dict]:
    """The first of equally good sentences is taken."""
    out = []
    for at, n, text in claims(answer, len(abstracts)):
        abstract = abstracts[n - 1]
        scored = [(shared(text, abstract[s:e]), s, e) for s, e in spans(abstract)]
        if scored:
            score, start, end = max(scored, key=lambda x: (x[0], -x[1]))
            if score >= MIN_SCORE:
                out.append(asdict(Evidence(at, n, start, end, round(score, 4))))
    return out
