# MCP server

`ragscope mcp` lets an MCP client (Claude Desktop, an IDE) use ragscope as a tool. It speaks MCP over
stdio and forwards each call to a running `ragscope serve`, so it starts at once and holds no models.

| Tool | Arguments | Returns |
|---|---|---|
| `search_papers` | `query`, `k` (default 5) | the best matching papers: title, authors, date, URL, abstract |
| `ask_papers` | `question`, `k_context` (default 5) | an answer with `[n]` citations, or `abstained: true` when the evidence is not enough |

Both tools are marked read-only. When the API is down or rejects a request, the client gets a tool
error that says why.

1. Start the API: `uv run ragscope serve -c configs\arxiv\serve.yaml`
2. Register the server in the client. Claude Desktop, `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "ragscope": {
      "command": "uv",
      "args": ["--directory", "C:\\path\\to\\ragscope", "run", "ragscope", "mcp"]
    }
  }
}
```

`--url` points it at another address (default `http://127.0.0.1:8000`).

Tried on 2026-12-27 with the client of the MCP Python SDK over stdio, not with Claude Desktop itself: both tools are
listed, papers and cited answers come back, a question outside the corpus gives `abstained: true`, a wrong `k` and a
stopped API give a clear error, and calls work again once the API is back.
