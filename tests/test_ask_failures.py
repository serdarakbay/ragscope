"""/ask when the search finds nothing, when the agent fails, and when a filter matches no paper."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ragscope.api.app import create_app
from ragscope.api.limits import LimitsConfig
from ragscope.config import LLMConfig, PipelineConfig
from ragscope.data.dataset import load_beir_dir
from ragscope.generate.answer import ABSTAIN_PHRASE
from ragscope.llm import FakeLLM
from ragscope.llm.base import ChatResult, ToolCall
from ragscope.mcp_server import ANSWER_FIELDS
from ragscope.pipeline import Pipeline

FIXTURE = Path(__file__).parent / "fixtures" / "tiny"
NOTHING = "the of and"  # only stopwords: BM25 finds no paper


class ScriptedLLM(FakeLLM):
    """Always abstains; as the agent it makes the tool calls of `script`."""

    def __init__(self, script):
        super().__init__(lambda prompt, system: ABSTAIN_PHRASE)
        self.script = list(script)

    def chat(self, messages, tools):
        name, arguments = self.script.pop(0)
        return ChatResult("", [ToolCall("1", name, arguments)], 1, 1, 0.01)


def scores(question, doc_ids):
    return [1.0] * len(doc_ids)


def broken(question, doc_ids):
    raise RuntimeError("CUDA out of memory")


def app(tmp_path, monkeypatch, script=(), backend="vllm", scorer=scores, limits=None):
    monkeypatch.setattr("ragscope.api.app._usable", lambda cfg: True)
    cfg = PipelineConfig(name="t", dataset=str(FIXTURE), cache_dir=tmp_path, k=10)
    data = load_beir_dir(FIXTURE, name="tiny")
    data.meta = {d: {"date": "2026-01-01", "categories": ["cs.CL"]} for d in data.docs}
    llm = ScriptedLLM(script)
    server = create_app(
        Pipeline(cfg, data),
        cfg,
        llm_configs={"g": LLMConfig(backend=backend, model="m")},
        client_factory=lambda cfg: llm,
        gate_scorer=scorer,
        limits=limits,
    )
    return TestClient(server), llm


@pytest.mark.parametrize("why", [{"scorer": broken}, {"backend": "gemini"}])
def test_the_first_answer_survives_an_agent_that_fails(tmp_path, monkeypatch, why):
    client, _ = app(tmp_path, monkeypatch, [("finish", "{}")], **why)
    reply = client.post("/ask", json={"query": "ranking", "agent": True})
    assert reply.status_code == 200
    body = reply.json()
    assert body["agent"]["stop"] == "error" and body["agent"]["steps"] is not None
    assert body["results"] and body["abstain_reason"] == "model"


def test_no_paper_found_costs_no_llm_call(tmp_path, monkeypatch):
    client, llm = app(tmp_path, monkeypatch)
    body = client.post("/ask", json={"query": NOTHING}).json()
    assert llm.calls == 0 and body["abstained"] and body["abstain_reason"] == "no_papers"


SEARCH = ("search", '{"query": "rank fusion", "mode": "bm25"}')
FINISH = ("finish", "{}")


@pytest.mark.parametrize(
    ("script", "llm_calls"),
    [([FINISH], 0), ([("check_evidence", "{}"), ("rerank", '{"query": "x"}'), SEARCH, FINISH], 1)],
)
def test_the_agent_starts_from_nothing(tmp_path, monkeypatch, script, llm_calls):
    client, llm = app(tmp_path, monkeypatch, script)
    body = client.post("/ask", json={"query": NOTHING, "agent": True}).json()
    assert body["agent"]["stop"] == "finish" and llm.calls == llm_calls
    assert bool(body["results"]) == bool(llm_calls)
    assert body["abstain_reason"] == ("model" if llm_calls else "no_papers")


def test_a_filter_without_papers_counts_as_a_search(tmp_path, monkeypatch):
    client, _ = app(tmp_path, monkeypatch, limits=LimitsConfig(search_per_visitor_per_minute=2))
    ask = {"query": "x", "categories": ["cs.XX"]}
    assert [client.post("/ask", json=ask).status_code for _ in range(3)] == [422, 422, 429]


def test_mcp_passes_on_that_an_answer_was_cut():
    assert "truncated" in ANSWER_FIELDS
