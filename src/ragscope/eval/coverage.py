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
# A line that starts with citations and goes on with words, and one that ends with citations after
# the full stop.
_OPENS = re.compile(rf"(?:[\s*-]|\d+[.)])*(?:{_CITATION.pattern}[\s*]*)+[^\s*.,;\[]")
_CLOSES = re.compile(rf"[.!?][\s*]*(?:{_CITATION.pattern}[\s*.,;]*)+$")


def leads(line: str, at: int) -> bool:
    """Does a citation at `at` stand in front of its own sentence? In "[1] A. [2] B." they all do,
    in "[1] A. [1] B. [2]" only the first does: the others follow their sentence."""
    if not _OPENS.match(line):
        return False
    return not _CLOSES.search(line) or not _WORD.search(_CITATION.sub("", line[:at]))


def sentences(text: str) -> list[str]:
    """Sentences and list items. A citation written after the full stop belongs to the sentence
    before it, unless it leads its own; pieces without a word (a list number) are dropped."""
    out: list[str] = []
    for line in text.strip().split("\n"):
        at = 0
        for piece in _END.split(line):
            at = line.index(piece, at)
            rest = piece
            while out and not leads(line, at) and (m := _CITATION.match(rest.lstrip(" *"))):
                out[-1] += " " + m[0]
                rest = rest.lstrip(" *")[m.end() :].lstrip(" .,;")
            if _WORD.search(_CITATION.sub("", rest)):
                out.append(rest.strip())
            at += len(piece)
    return out


def citation_coverage(text: str, n_sources: int) -> float | None:
    """None for a text without a sentence."""
    parts = sentences(text)
    if not parts:
        return None
    return sum(bool(parse_citations(p, n_sources)[0]) for p in parts) / len(parts)
