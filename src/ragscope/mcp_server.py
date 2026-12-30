"""MCP server: lets an MCP client (Claude Desktop, an IDE) search the corpus and ask questions.

A thin client of the HTTP API. `ragscope serve` keeps the models loaded; an MCP client starts
this process on its own, so it must come up at once and hold no models.
"""

from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from ragscope import __version__
from ragscope.llm import LLMHTTPError, LLMUnavailable
from ragscope.llm.http import LLMTimeout, post_json

DEFAULT_URL = "http://127.0.0.1:8000"
TIMEOUT = 180.0  # seconds; a local model may need tens of seconds for one answer
PAPER_FIELDS = ("rank", "doc_id", "title", "authors", "date", "url", "abstract")
ANSWER_FIELDS = (
    "answer",
    "abstained",
    "abstain_reason",
    "citations",
    "invalid_citations",
    "uncited",
    "truncated",
    "evidence_score",
)
READ_ONLY = ToolAnnotations(read_only_hint=True)


def build_server(base_url: str = DEFAULT_URL) -> MCPServer:
    server = MCPServer(
        "ragscope",
        version=__version__,
        instructions="Search a fixed corpus of arXiv papers and get answers that cite them.",
        log_level="WARNING",
    )

    def call(path: str, payload: dict) -> dict:
        try:
            return post_json(f"{base_url.rstrip('/')}{path}", payload, {}, TIMEOUT)
        except LLMTimeout as exc:  # a subclass of LLMUnavailable, but the server is up
            raise ToolError(
                f"The ragscope API at {base_url} took the request but sent no complete reply "
                f"(limit {TIMEOUT:.0f} s). It is running: try again later."
            ) from exc
        except LLMUnavailable as exc:
            raise ToolError(
                f"The ragscope API does not answer at {base_url}. Start it with "
                "`ragscope serve -c configs/arxiv/serve.yaml`."
            ) from exc
        except LLMHTTPError as exc:
            if exc.status >= 500:  # Qdrant or the LLM is down: asking differently will not help
                raise ToolError(f"ragscope cannot answer right now: {exc.body}") from exc
            raise ToolError(f"ragscope rejected the request ({exc.status}): {exc.body}") from exc

    @server.tool(annotations=READ_ONLY)
    def search_papers(query: str, k: int = 5) -> dict[str, Any]:
        """Find the papers that best match a query. Returns title, authors, date, URL and
        abstract for the top `k` (1-100), best first."""
        body = call("/search", {"query": query, "k": k, "trace_depth": 0})
        return {"papers": [{f: p[f] for f in PAPER_FIELDS} for p in body["results"]]}

    @server.tool(annotations=READ_ONLY)
    def ask_papers(question: str, k_context: int = 5) -> dict[str, Any]:
        """Answer a question from the top `k_context` (1-10) papers. `[n]` in the answer refers
        to `citations`; `uncited` true or a number in `invalid_citations` means a claim has no
        source behind it; `truncated` true: the end may be missing. `abstained` true means the
        corpus does not hold enough evidence: do not treat that as an answer."""
        body = call("/ask", {"query": question, "k_context": k_context, "trace_depth": 0})
        return {f: body[f] for f in ANSWER_FIELDS}

    return server
