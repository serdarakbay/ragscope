"""The MCP server in front of a real HTTP API (BM25-only fixture pipeline, FakeLLM generator)."""

import asyncio
import socket
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from mcp import StdioServerParameters
from mcp.client import Client

from ragscope import __version__
from ragscope.api import app as api
from ragscope.config import LLMConfig, PipelineConfig
from ragscope.data.dataset import load_beir_dir
from ragscope.generate.answer import ABSTAIN_PHRASE
from ragscope.llm import FakeLLM, LLMUnavailable
from ragscope.llm.http import post_json
from ragscope.mcp_server import PAPER_FIELDS, build_server
from ragscope.pipeline import Pipeline

FIXTURE = Path(__file__).parent / "fixtures" / "tiny"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def api_url(tmp_path_factory):
    def reply(prompt: str, system: str | None = None) -> str:
        if "llm down" in prompt:
            raise LLMUnavailable("http://llm")
        return ABSTAIN_PHRASE if "unanswerable" in prompt else "Fusion merges rankings [1]."

    mp = pytest.MonkeyPatch()
    mp.setattr(api, "_usable", lambda cfg: True)
    cfg = PipelineConfig(name="mcp", dataset=str(FIXTURE), cache_dir=tmp_path_factory.mktemp("c"))
    app = api.create_app(
        Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny")),
        cfg,
        llm_configs={"ollama:fake": LLMConfig(backend="ollama", model="fake")},
        client_factory=lambda c: FakeLLM(reply, model=c.model),
    )
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)
    mp.undo()


def _call(target, tool: str, args: dict):
    async def run():
        async with Client(target) as client:
            return await client.call_tool(tool, args)

    return asyncio.run(run())


def test_lists_two_read_only_tools(api_url):
    async def run():
        async with Client(build_server(api_url)) as client:
            return client.server_info.version, (await client.list_tools()).tools

    version, tools = asyncio.run(run())
    assert version == __version__
    assert sorted(t.name for t in tools) == ["ask_papers", "search_papers"]
    assert all(t.annotations.read_only_hint and t.description for t in tools)


def test_search_returns_ranked_papers(api_url):
    r = _call(build_server(api_url), "search_papers", {"query": "reciprocal rank fusion", "k": 2})
    papers = r.structured_content["papers"]
    assert not r.is_error and len(papers) == 2
    assert papers[0]["doc_id"] == "d07" and papers[0]["title"] and papers[0]["abstract"]


def test_search_gives_the_same_papers_as_the_api(api_url):
    question = {"query": "how do dense and sparse search work together?", "k": 5}
    papers = _call(build_server(api_url), "search_papers", question).structured_content["papers"]
    direct = post_json(f"{api_url}/search", question, {}, 10)["results"]
    assert len(papers) == 5 and papers == [{f: d[f] for f in PAPER_FIELDS} for d in direct]


def test_ask_returns_answer_with_citations(api_url):
    r = _call(build_server(api_url), "ask_papers", {"question": "What is reciprocal rank fusion?"})
    body = r.structured_content
    assert not r.is_error and body["answer"] == "Fusion merges rankings [1]."
    assert body["abstained"] is False and body["citations"][0]["n"] == 1


def test_ask_reports_abstention(api_url):
    r = _call(build_server(api_url), "ask_papers", {"question": "unanswerable rank fusion?"})
    body = r.structured_content
    assert body["abstained"] is True and body["abstain_reason"] == "model"
    assert body["citations"] == []


def test_api_rejection_reaches_the_model(api_url):
    r = _call(build_server(api_url), "search_papers", {"query": "   "})
    assert r.is_error and "422" in r.content[0].text


def test_outage_behind_the_api_is_not_called_a_rejection(api_url):
    r = _call(build_server(api_url), "ask_papers", {"question": "llm down for rank fusion?"})
    assert r.is_error and "right now" in r.content[0].text and "rejected" not in r.content[0].text


def test_api_down_is_a_clear_tool_error():
    r = _call(
        build_server(f"http://127.0.0.1:{_free_port()}"), "search_papers", {"query": "fusion"}
    )
    assert r.is_error and "ragscope serve" in r.content[0].text


def test_a_slow_api_is_not_called_down(monkeypatch):
    monkeypatch.setattr("ragscope.mcp_server.TIMEOUT", 0.2)
    with socket.socket() as s:  # accepts the request and never replies
        s.bind(("127.0.0.1", 0))
        s.listen()
        url = f"http://127.0.0.1:{s.getsockname()[1]}"
        r = _call(build_server(url), "search_papers", {"query": "fusion"})
    text = r.content[0].text
    assert r.is_error and "complete reply" in text and "ragscope serve" not in text


def test_cli_speaks_mcp_over_stdio(api_url):
    params = StdioServerParameters(
        command=sys.executable,
        args=["-c", "from ragscope.cli import app; app()", "mcp", "--url", api_url],
    )
    r = _call(params, "search_papers", {"query": "reciprocal rank fusion", "k": 1})
    assert r.structured_content["papers"][0]["doc_id"] == "d07"
