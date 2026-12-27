"""LLM-based query rewriting (rewrite, multi-query, HyDE) with safe parse fallbacks."""

import re
import time
from dataclasses import dataclass
from typing import get_args

from ragscope.config import RewriteMode
from ragscope.llm.base import LLMBadResponse, LLMClient

REWRITE_MODES: tuple[str, ...] = get_args(RewriteMode)
PROMPT_VERSION = "m3-v1"

_SYSTEM = "You are a search query assistant. Follow the output format strictly."
_REWRITE_PROMPT = (
    "Rewrite the search query below to be clear and unambiguous for retrieving relevant "
    "documents. Return only the single rewritten query on one line, with no quotes or preamble.\n\n"
    "Query: {query}"
)
_MULTI_QUERY_PROMPT = (
    "Write {n_variants} distinct search query reformulations for the query below. "
    "Use different keywords or phrasing that would help find relevant documents. "
    "Return only a numbered list (1. ...), one query per line.\n\n"
    "Query: {query}"
)
_HYDE_PROMPT = (
    "Write a concise ~100-word scientific abstract-style passage that directly answers "
    "the query below. Write only the passage, with no title or commentary.\n\n"
    "Query: {query}"
)

_LABEL_RE = re.compile(
    r"^(?:rewritten(?:\s+query)?|search\s+query|query)\s*:\s*", flags=re.IGNORECASE
)
_PREAMBLE_RE = re.compile(
    # After a filler word punctuation, "here" or the line end: "OK-VQA benchmark" is a query.
    r"^(?:(?:sure|certainly|okay|ok|of course)(?:\s*(?:[,.!:]|$)|\s+(?:[-\u2013\u2014]|here\b))"
    r"|here(?:'s|\s+is|\s+are)\b)",
    flags=re.IGNORECASE,
)
_FENCE_RE = re.compile(r"^\s*```\w*\s*$")  # a line that is only a code fence
# 'search "query text"': the verb is not part of the query (only before a quote).
_SEARCH_VERB_RE = re.compile(r"^search\s+(?=[\"'`])", flags=re.IGNORECASE)
_LIST_ITEM_RE = re.compile(r"^\s*(?:\d+[.)]|[-*\u2022])\s+(.+?)\s*$")


@dataclass(frozen=True)
class Rewrite:
    mode: str
    queries: list[str]
    as_passage: bool
    seconds: float
    cached: bool
    fallback: bool


def _clean_line(text: str) -> str:
    line = text.strip()
    line = _LABEL_RE.sub("", line).strip()
    line = _SEARCH_VERB_RE.sub("", line)
    while len(line) >= 2 and line[0] == line[-1] and line[0] in ('"', "'", "`"):
        line = line[1:-1].strip()
    return _LABEL_RE.sub("", line).strip()


def _is_preamble(line: str) -> bool:
    return line.endswith(":") or bool(_PREAMBLE_RE.match(line))


def _parse_rewrite(text: str) -> str:
    for raw in text.splitlines():
        if _FENCE_RE.match(raw):
            continue
        cleaned = _clean_line(raw)
        if cleaned and not _is_preamble(cleaned):
            return cleaned
    return ""


def _parse_multi_query(text: str, original: str, n_variants: int) -> list[str]:
    variants: list[str] = []
    seen = {original.casefold()}
    for raw in text.splitlines():
        match = _LIST_ITEM_RE.match(raw)
        if not match:
            continue
        cleaned = _clean_line(match.group(1))
        if not cleaned or _is_preamble(cleaned):
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        variants.append(cleaned)
        if len(variants) >= n_variants:
            break
    return variants


def _parse_hyde(text: str) -> str:
    cleaned = "\n".join(line for line in text.splitlines() if not _FENCE_RE.match(line)).strip()
    # A fence can also share a line with the text.
    cleaned = cleaned.removeprefix("```").removesuffix("```").strip()
    # A leading "Here is a passage:" line would otherwise be embedded with the passage.
    lines = cleaned.splitlines()
    while len(lines) > 1 and (not lines[0].strip() or _is_preamble(lines[0].strip())):
        lines.pop(0)
    cleaned = "\n".join(lines).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _fallback(mode: str, query: str, seconds: float) -> Rewrite:
    return Rewrite(
        mode=mode, queries=[query], as_passage=False, seconds=seconds, cached=False, fallback=True
    )


def rewrite_query(llm: LLMClient | None, query: str, mode: str, n_variants: int = 3) -> Rewrite:
    """Turn `query` into one or more search texts according to `mode`, falling back cleanly."""
    if mode not in REWRITE_MODES:
        raise ValueError(f"Unknown rewrite mode {mode!r}; expected one of {REWRITE_MODES}")
    if mode == "none":
        return Rewrite(
            mode="none",
            queries=[query],
            as_passage=False,
            seconds=0.0,
            cached=False,
            fallback=False,
        )
    if llm is None:
        raise ValueError(f"An LLM client is required for rewrite mode {mode!r}")

    if mode == "rewrite":
        prompt = _REWRITE_PROMPT.format(query=query)
    elif mode == "multi_query":
        prompt = _MULTI_QUERY_PROMPT.format(query=query, n_variants=n_variants)
    else:
        prompt = _HYDE_PROMPT.format(query=query)

    started = time.perf_counter()
    try:
        res = llm.generate(prompt, system=_SYSTEM)
    except LLMBadResponse:
        # Safety block or empty reply: use the original query. Transport errors still propagate.
        return _fallback(mode, query, time.perf_counter() - started)

    if mode == "rewrite":
        rewritten = _parse_rewrite(res.text)
        queries = [rewritten] if rewritten else [query]
        return Rewrite(
            mode=mode,
            queries=queries,
            as_passage=False,
            seconds=res.seconds,
            cached=res.cached,
            fallback=not bool(rewritten),
        )

    if mode == "multi_query":
        variants = _parse_multi_query(res.text, query, n_variants)
        queries = [query, *variants] if variants else [query]
        return Rewrite(
            mode=mode,
            queries=queries,
            as_passage=False,
            seconds=res.seconds,
            cached=res.cached,
            fallback=not bool(variants),
        )

    # mode == "hyde"
    passage = _parse_hyde(res.text)
    queries = [passage] if passage else [query]
    return Rewrite(
        mode=mode,
        queries=queries,
        as_passage=bool(passage),
        seconds=res.seconds,
        cached=res.cached,
        fallback=not bool(passage),
    )
