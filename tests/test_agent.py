"""The search agent on the fixture corpus with a scripted model (no server, no GPU)."""

import json
import time
from pathlib import Path

import pytest

from ragscope.agent import AgentConfig, run_agent
from ragscope.agent.tools import TOOLS
from ragscope.config import LLMConfig, PipelineConfig
from ragscope.data.dataset import load_beir_dir
from ragscope.llm.base import ChatResult, LLMBadResponse, ToolCall
from ragscope.llm.cache import CachedClient
from ragscope.llm.http import LLMUnavailable
from ragscope.llm.openai_compat import OpenAICompatClient
from ragscope.pipeline import Pipeline
from ragscope.service import SearchService

FIXTURE = Path(__file__).parent / "fixtures" / "tiny"
QUESTION = "How are rankings merged?"
FUSION = ("search", {"query": "reciprocal rank fusion", "mode": "bm25"})


class ScriptedLLM:
    """Plays a list of (tool name, arguments); None is a reply without a tool call."""

    backend, model = "fake", "scripted"

    def __init__(self, *script):
        self.script = list(script)
        self.seen: list[list[dict]] = []
        self.offered: list[list[str]] = []

    def chat(self, messages, tools):
        self.seen.append(messages)
        self.offered.append([t["function"]["name"] for t in tools])
        step = self.script[min(len(self.seen), len(self.script)) - 1]
        if step is None:
            return ChatResult("I think so.", [], 10, 5, 0.1)
        name, args = step
        text = args if isinstance(args, str) else json.dumps(args)
        return ChatResult("", [ToolCall("c1", name, text)], 10, 5, 0.1)


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    cfg = PipelineConfig(name="a", dataset=str(FIXTURE), cache_dir=tmp_path_factory.mktemp("c"))
    return SearchService(Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny")), cfg)


def score(text, doc_ids):
    """d07 (reciprocal rank fusion) is the right paper for the question."""
    return [5.0 if d == "d07" else -1.0 for d in doc_ids]


def run(service, llm, first=("d01", "d02"), **cfg):
    return run_agent(service, score, llm, QUESTION, list(first), AgentConfig(**cfg))


def test_finds_the_paper_the_first_search_missed(service):
    llm = ScriptedLLM(FUSION, ("check_evidence", {}), ("finish", {}))
    r = run(service, llm)
    assert r.stop == "finish" and r.context[0] == "d07" and r.searches == 1
    assert [s["tool"] for s in r.steps] == ["search", "check_evidence", "finish"]
    assert r.steps[0]["new"] > 0 and "strong" in r.steps[1]["reply"]
    assert r.input_tokens == 30 and r.seconds == pytest.approx(0.3)
    # the model saw the question, the first papers and each tool's reply
    assert QUESTION in llm.seen[0][1]["content"]
    assert [m["role"] for m in llm.seen[2]][-2:] == ["assistant", "tool"]


def test_final_context_ignores_the_models_own_ranking(service):
    r = run(service, ScriptedLLM(FUSION, ("rerank", {"query": "cooking"}), ("finish", {})))
    assert r.context[0] == "d07" and len(r.context) <= 5


def test_only_useful_tools_are_offered(service):
    other = ("search", {"query": "dense vectors", "mode": "bm25"})
    llm = ScriptedLLM(FUSION, ("check_evidence", {}), other, ("finish", {}))
    r = run(service, llm, max_searches=2)
    everything = ["search", "rerank", "check_evidence", "finish"]
    assert llm.offered[:2] == [everything, everything]
    assert llm.offered[2] == ["search", "rerank", "finish"]  # nothing new to check
    assert llm.offered[3] == ["rerank", "check_evidence", "finish"]  # no search left
    assert r.searches == 2 and r.stop == "finish"


def test_a_model_that_never_finishes_is_stopped(service):
    r = run(service, ScriptedLLM(("check_evidence", {})), max_calls=4)
    assert r.stop == "call_limit" and len(r.steps) == 4


def test_extra_arguments_are_ignored(service):
    r = run(service, ScriptedLLM(FUSION, ("check_evidence", {"query": QUESTION}), ("finish", {})))
    assert r.bad_calls == 0 and "strong" in r.steps[1]["reply"]


def test_repeated_search_is_refused_but_counts(service):
    again = ("search", {"query": " Reciprocal  RANK fusion", "mode": "bm25"})
    r = run(service, ScriptedLLM(FUSION, again, ("finish", {})))
    assert r.searches == 2 and "already ran" in r.steps[1]["reply"] and r.steps[1]["new"] == 0


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (("google", {}), "no tool 'google'"),
        (("search", {"query": "x"}), "needs 'mode'"),
        (("search", {"query": "x", "mode": "magic"}), "mode must be one of"),
        (("search", {"query": " ", "mode": "bm25"}), "non-empty"),
        (("search", '{"query": '), "not valid JSON"),
        (("search", "[1]"), "JSON object"),
    ],
)
def test_bad_call_is_explained_and_can_be_corrected(service, call, message):
    r = run(service, ScriptedLLM(call, FUSION, ("finish", {})))
    assert message in r.steps[0]["reply"] and r.steps[0]["error"]
    assert r.bad_calls == 1 and r.stop == "finish" and r.context[0] == "d07"


def test_two_bad_calls_leave_the_first_search_as_it_was(service):
    r = run(service, ScriptedLLM(FUSION, ("google", {}), ("google", {})))
    assert r.stop == "bad_calls" and r.context == ["d01", "d02"]


def test_reply_without_a_tool_call_leaves_the_first_search(service):
    r = run(service, ScriptedLLM(FUSION, None))
    assert r.stop == "no_tool_call" and r.context == ["d01", "d02"]


def test_chat_request_forces_a_tool_and_accepts_empty_text(monkeypatch):
    sent = {}

    def post(url, payload, headers, timeout):
        sent.update(payload)
        call = {"id": "x", "function": {"name": "finish", "arguments": "{}"}}
        message = {"content": None, "tool_calls": [call]}
        return {"choices": [{"message": message}], "usage": {"prompt_tokens": 7}}

    monkeypatch.setattr("ragscope.llm.openai_compat.post_json", post)
    client = OpenAICompatClient(LLMConfig(backend="vllm", model="m"))
    r = client.chat([{"role": "user", "content": "hi"}], TOOLS)
    assert r.tool_calls == [ToolCall("x", "finish", "{}")] and r.input_tokens == 7
    assert sent["tool_choice"] == "required" and sent["tools"] == TOOLS
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}


def test_chat_cache_depends_on_the_conversation(tmp_path):
    llm = ScriptedLLM(FUSION)
    client = CachedClient(llm, tmp_path)
    first = client.chat([{"role": "user", "content": "a"}], TOOLS)
    again = client.chat([{"role": "user", "content": "a"}], TOOLS)
    assert len(llm.seen) == 1 and again.cached and again.tool_calls == first.tool_calls
    client.chat([{"role": "user", "content": "b"}], TOOLS)
    assert len(llm.seen) == 2


def test_steps_are_handed_out_as_they_finish(service):
    steps = []
    llm = ScriptedLLM(FUSION, ("google", {}), ("finish", {}))
    r = run_agent(
        service, score, llm, QUESTION, ["d01"], AgentConfig(), on_step=lambda s: steps.append(s)
    )
    assert steps == r.steps and "new papers" in steps[0]["reply"] and steps[1]["error"]
    steps.clear()
    r = run_agent(
        service, score, ScriptedLLM(None), QUESTION, ["d01"], AgentConfig(), on_step=steps.append
    )
    assert steps == r.steps and steps[0]["tool"] is None


def test_failed_chat_call_raises_after_the_finished_steps(service):
    class Dies(ScriptedLLM):
        def chat(self, messages, tools):
            if self.seen:
                raise LLMUnavailable("u", "gone")
            return super().chat(messages, tools)

    steps = []
    with pytest.raises(LLMUnavailable):
        run_agent(
            service, score, Dies(FUSION), QUESTION, ["d01"], AgentConfig(), on_step=steps.append
        )
    assert [s["tool"] for s in steps] == ["search"]


def test_tool_seconds_cover_scoring_and_searches_but_not_the_model(service):
    def slow(text, doc_ids):
        time.sleep(0.05)
        return score(text, doc_ids)

    llm = ScriptedLLM(FUSION, ("finish", {}))
    r = run_agent(service, slow, llm, QUESTION, ["d01"], AgentConfig())
    assert r.tool_seconds >= 0.09  # the first scoring and the one after the search
    assert r.seconds == pytest.approx(0.2)


def test_malformed_tool_call_is_a_bad_response(monkeypatch):
    reply = {"choices": [{"message": {"tool_calls": [{"id": "x"}]}}]}
    monkeypatch.setattr("ragscope.llm.openai_compat.post_json", lambda *a: reply)
    with pytest.raises(LLMBadResponse, match="tool call"):
        OpenAICompatClient(LLMConfig(backend="vllm", model="m")).chat([], TOOLS)


def test_agent_offers_only_available_modes_and_recovers_from_bad_mode(service):
    from ragscope.agent.tools import BadToolCall, Toolbox

    box = Toolbox(service, score, QUESTION, max_searches=2, k=5, bands=(0.0, 4.0))
    [search_tool] = [t for t in box.offered() if t["function"]["name"] == "search"]
    assert search_tool["function"]["parameters"]["properties"]["mode"]["enum"] == ["bm25"]
    with pytest.raises(BadToolCall, match="dense"):
        box.call("search", {"query": "fusion", "mode": "dense"})
    assert box.searches == 0  # bad mode does not burn a search slot
