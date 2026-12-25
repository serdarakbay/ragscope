"""Which sentence of a cited abstract is closest to the claim it is cited for?

For every citation in an answer: the answer sentence it belongs to, and the nearest sentence of that
source by the vectors of the dense model that is loaded anyway. Near is not proof, so the page calls
it the closest sentence.
"""

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

from ragscope.eval.coverage import _CITATION, _END, _WORD

MIN_SCORE = 0.6  # below it no sentence is shown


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
    A citation after the full stop, or alone on its line, belongs to the sentence before it."""
    parts = [(s, e, _CITATION.sub("", answer[s:e]).strip(" .*")) for s, e in spans(answer)]
    out = []
    for m in _CITATION.finditer(answer):
        before = [p for p in parts if p[0] <= m.start() and _WORD.search(p[2])]
        if not before:
            continue
        start, _, text = before[-1]
        lead = answer[start : m.start()]
        if len(before) > 1 and not _WORD.search(_CITATION.sub("", lead)):
            text = before[-2][2]  # "... done. [1] The next sentence"
        numbers = dict.fromkeys(int(x) for x in re.findall(r"\d+", m[0]))
        out += [(m.start(), n, text) for n in numbers if 1 <= n <= n_sources]
    return out


def closest_sentences(
    answer: str,
    abstracts: list[str],
    encode: Callable[[list[str]], np.ndarray],
    min_score: float = MIN_SCORE,
) -> list[dict]:
    """`encode` gives normalized vectors; it is called once, with every sentence that is needed."""
    found = claims(answer, len(abstracts))
    pieces = {n: spans(abstracts[n - 1]) for n in {n for _, n, _ in found}}
    texts = list(
        dict.fromkeys(
            [text for _, _, text in found]
            + [abstracts[n - 1][s:e] for n, parts in pieces.items() for s, e in parts]
        )
    )
    if not texts:
        return []
    vectors = dict(zip(texts, encode(texts), strict=True))
    out = []
    for at, n, text in found:
        scored = [
            (float(vectors[text] @ vectors[abstracts[n - 1][s:e]]), s, e) for s, e in pieces[n]
        ]
        if scored:
            score, start, end = max(scored, key=lambda x: (x[0], -x[1]))
            if score >= min_score:
                out.append(asdict(Evidence(at, n, start, end, round(score, 4))))
    return out
