"""Citation coverage: the share of an answer's sentences that carry a valid citation.

No model is needed, so it can be computed for every answer and never depends on a judge. It says
whether the model cites, not whether the citation is right; the claim judge answers that.
"""

import re

from ragscope.generate.answer import parse_citations

# A sentence ends at . ! or ? before a space, or at a line break. Not after "e.g.", "et al." or a
# list number.
_END = re.compile(r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bal\.)(?<!\bvs\.)(?<!\bFig\.)(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"[A-Za-z]{3}")
_CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")


def sentences(text: str) -> list[str]:
    """Sentences and list items. A citation written after the full stop belongs to the sentence
    before it; pieces without a word (a list number) are dropped."""
    out: list[str] = []
    for piece in _END.split(text.strip()):
        rest = piece
        while out and (m := _CITATION.match(rest.lstrip(" *"))):
            out[-1] += " " + m[0]
            rest = rest.lstrip(" *")[m.end() :].lstrip(" .,;")
        if _WORD.search(_CITATION.sub("", rest)):
            out.append(rest.strip())
    return out


def citation_coverage(text: str, n_sources: int) -> float | None:
    """None for a text without a sentence."""
    parts = sentences(text)
    if not parts:
        return None
    return sum(bool(parse_citations(p, n_sources)[0]) for p in parts) / len(parts)
