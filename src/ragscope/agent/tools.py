"""What the agent can do: search, rerank, check_evidence, finish.

All papers found so far sit in one pool. Every paper gets one cross-encoder score against the
original question when it enters the pool; that score alone decides the final context, so nothing
the model says about a paper can put it there.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from ragscope.service import BadRequest, SearchService

MODES = ("hybrid", "bm25", "dense")
SHOWN = 5  # papers listed per tool reply
SNIPPET = 300  # characters of each abstract; three full searches would fill the model's context

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search the paper corpus and add the results to the papers found.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to search for."},
                    "mode": {
                        "type": "string",
                        "enum": list(MODES),
                        "description": "bm25 matches exact words and rare names, dense matches "
                        "meaning, hybrid uses both.",
                    },
                },
                "required": ["query", "mode"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rerank",
            "description": "List the papers found so far, ordered by how well they fit a query.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_evidence",
            "description": "How well the best paper found so far fits the original question.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Stop searching. The answer is written from the best papers found.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]


class BadToolCall(ValueError):
    """The model asked for something that cannot be done; the text tells it what was wrong."""


@dataclass
class Toolbox:
    service: SearchService
    score: Callable[[str, list[str]], list[float]]  # cross-encoder score of papers for a text
    question: str
    max_searches: int
    k: int  # papers each search adds
    bands: tuple[float, float]  # weak below the first, strong from the second
    pool: dict[str, float] = field(default_factory=dict)  # doc id -> score for the question
    searches: int = 0
    last_new: int = 0
    queries: set[tuple[str, str]] = field(default_factory=set)
    used: set[str] = field(default_factory=set)  # look-only tools called since the last search

    def _available_modes(self) -> list[str]:
        p = self.service.pipeline
        has_bm25 = p.bm25 is not None
        dense_model = self.service.defaults.retrieval.dense_model
        has_dense = dense_model is not None and dense_model in p.encoders
        modes = []
        if has_bm25 and has_dense:
            modes.append("hybrid")
        if has_bm25:
            modes.append("bm25")
        if has_dense:
            modes.append("dense")
        return modes

    def offered(self) -> list[dict]:
        """The tools that can still do something: no search without budget, and a look-only tool
        once per search. The model must call one of them, so the loop always moves on."""
        hidden = set(self.used)
        modes = self._available_modes()
        if self.searches >= self.max_searches or not modes:
            hidden.add("search")
        out = []
        for t in TOOLS:
            name = t["function"]["name"]
            if name in hidden:
                continue
            if name == "search":
                props = t["function"]["parameters"]["properties"]
                t = {
                    **t,
                    "function": {
                        **t["function"],
                        "parameters": {
                            **t["function"]["parameters"],
                            "properties": {**props, "mode": {**props["mode"], "enum": modes}},
                        },
                    },
                }
            out.append(t)
        return out

    def add(self, doc_ids: list[str]) -> list[str]:
        """Put unseen papers in the pool; returns them."""
        new = [d for d in dict.fromkeys(doc_ids) if d not in self.pool]
        if new:
            self.pool |= dict(zip(new, self.score(self.question, new), strict=True))
        return new

    def best(self, n: int) -> list[str]:
        return sorted(self.pool, key=lambda d: (-self.pool[d], d))[:n]

    def call(self, name: str, args: dict) -> str:
        """Run one tool and return the reply for the model."""
        handlers = {
            "search": self._search,
            "rerank": self._rerank,
            "check_evidence": self._check_evidence,
        }
        if name not in handlers:
            raise BadToolCall(f"There is no tool {name!r}. Tools: {', '.join(handlers)}, finish.")
        wanted = {"search": ("query", "mode"), "rerank": ("query",), "check_evidence": ()}[name]
        # Extra arguments are ignored: a 4B model likes to pass the question to check_evidence.
        args = {key: args.get(key) for key in wanted}
        for key, value in args.items():
            if not isinstance(value, str) or not value.strip():
                raise BadToolCall(f"{name} needs {key!r}, a non-empty string.")
        if name != "search" and not self.pool:
            reply = "No papers found yet. Search first."
        else:
            reply = handlers[name](**args)
        self.used = set() if name == "search" else self.used | {name}
        return reply

    def _search(self, query: str, mode: str) -> str:
        if mode not in MODES:
            raise BadToolCall(f"search: mode must be one of {', '.join(MODES)}; got {mode!r}.")
        if self.searches >= self.max_searches:
            return "No searches left. Call finish."
        key = (" ".join(query.lower().split()), mode)
        if key in self.queries:
            self.searches += 1  # it counts, or a model that repeats itself would never stop
            return "You already ran this search. Use other words or another mode, or call finish."
        self.queries.add(key)
        self.searches += 1
        try:
            found = search_ids(self.service, query, mode, self.k)
        except BadRequest as exc:
            self.queries.discard(key)
            self.searches -= 1
            raise BadToolCall(f"search: {exc}") from exc
        self.last_new = len(self.add(found))
        left = self.max_searches - self.searches
        return f"{self.last_new} new papers, {left} searches left.\n" + self._listing(found[:SHOWN])

    def _rerank(self, query: str) -> str:
        ids = list(self.pool)
        ranked = sorted(zip(self.score(query, ids), ids, strict=True), key=lambda x: (-x[0], x[1]))
        return self._listing([d for _, d in ranked[:SHOWN]])

    def _check_evidence(self) -> str:
        top = self.best(1)[0]
        weak, strong = self.bands
        score = self.pool[top]
        band = "weak" if score < weak else "strong" if score >= strong else "medium"
        title = self.service.pipeline.docs[top].title
        advice = "Call finish." if band == "strong" else "Search with other words, or call finish."
        return f"Evidence is {band}. Best paper: {title}. {advice}"

    def _listing(self, doc_ids: list[str]) -> str:
        docs = self.service.pipeline.docs
        return "\n".join(f"- {docs[d].title}: {docs[d].text[:SNIPPET]}" for d in doc_ids)


def search_ids(service: SearchService, query: str, mode: str, k: int) -> list[str]:
    """Top `k` papers of one first-stage search with the server's settings, no reranker."""
    retrieval, rerank = service.settings({"method": mode}, {"model": None})
    return list(service.search(query, retrieval, rerank, k).ranking)
