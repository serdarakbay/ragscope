"""The agent loop as a LangGraph graph: model -> tools -> model ... until it stops.

It only collects papers. The answer is written afterwards from `AgentResult.context` with the same
prompt as a single search, so a difference in the answers comes from the papers and nothing else.
"""

import json
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

import yaml
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict

from ragscope.agent.tools import BadToolCall, Toolbox
from ragscope.llm.base import ChatClient
from ragscope.service import SearchService

PROMPT_VERSION = "agent-v2"
SYSTEM = (
    "You find research papers that answer a question. A first search did not find enough evidence. "
    "Search again with other words: name the method, dataset, task or finding the question is "
    "about, and leave out filler. Use mode bm25 for rare names and exact terms, dense for a "
    "description of the idea, hybrid when unsure. Never repeat a search. check_evidence tells you "
    "how well the best paper fits. Call finish when a paper fits the question, or "
    "when more searching will not help. "
    "Do not answer the question yourself."
)


class AgentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_searches: int = 3
    max_calls: int = 6
    max_bad_calls: int = 2  # then the run gives up and the single search stands
    k: int = 10  # papers per search
    k_context: int = 5
    # Cross-encoder score of the best paper: weak below the first, strong from the second.
    bands: tuple[float, float] = (0.0, 4.0)


def load_agent_config(path: str | Path) -> AgentConfig:
    return AgentConfig(**(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}))


@dataclass(frozen=True)
class AgentResult:
    context: list[str]  # the best papers over all searches, best first
    pool: list[str]  # every paper found
    best_score: float  # cross-encoder score of the best one for the question
    steps: list[dict]  # tool, arguments, reply, new papers, tokens, seconds
    stop: str  # finish, call_limit, bad_calls, no_tool_call
    searches: int
    bad_calls: int
    input_tokens: int
    output_tokens: int
    seconds: float  # model time only
    tool_seconds: float  # searches and cross-encoder scoring, with any wait for the GPU


class _State(TypedDict):
    messages: list[dict]
    steps: list[dict]
    calls: int
    bad_calls: int
    stop: str


def run_agent(
    service: SearchService,
    score: Callable[[str, list[str]], list[float]],
    llm: ChatClient,
    question: str,
    first_ids: list[str],
    cfg: AgentConfig,
    llm_lock: Callable[[], AbstractContextManager] = nullcontext,
    on_step: Callable[[dict], None] | None = None,
) -> AgentResult:
    """Look for better papers than `first_ids` (the first search, best first).

    A backend that fails raises here: an evaluation must stop, not count it as "found nothing".
    `on_step` gets every finished step, so a server can keep those and its first answer."""
    box = Toolbox(service, score, question, cfg.max_searches, cfg.k, cfg.bands)
    on_step = on_step or (lambda step: None)
    started = time.perf_counter()
    box.add(first_ids)
    tool_seconds = time.perf_counter() - started
    docs = service.pipeline.docs
    titles = "\n".join(f"- {docs[d].title}" for d in first_ids[: cfg.k_context])

    def model(state: _State) -> dict:
        with llm_lock():
            reply = llm.chat(state["messages"], box.offered())
        usage = {
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
            "seconds": round(reply.seconds, 3),
        }
        if not reply.tool_calls:
            step = {"tool": None, "args": {}, "reply": reply.text, "new": 0, **usage}
            on_step(step)
            return {"steps": [*state["steps"], step], "stop": "no_tool_call"}
        call = reply.tool_calls[0]  # one step at a time, whatever the model proposes
        message = {
            "role": "assistant",
            "content": reply.text or "",
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
            ],
        }
        step = {"tool": call.name, "args": call.arguments, "reply": "", "new": 0, **usage}
        stop = "finish" if call.name == "finish" else ""
        if stop:
            on_step(step)
        return {
            "messages": [*state["messages"], message],
            "steps": [*state["steps"], step],
            "stop": stop,
        }

    def tools(state: _State) -> dict:
        nonlocal tool_seconds
        step, bad = dict(state["steps"][-1]), state["bad_calls"]
        before = len(box.pool)
        started = time.perf_counter()
        try:
            step["args"] = _parse(step["args"])
            step["reply"] = box.call(step["tool"], step["args"])
        except BadToolCall as exc:
            bad += 1
            step["reply"], step["error"] = str(exc), True
        tool_seconds += time.perf_counter() - started
        step["new"] = len(box.pool) - before
        on_step(step)
        call_id = state["messages"][-1]["tool_calls"][0]["id"]
        message = {"role": "tool", "tool_call_id": call_id, "content": step["reply"]}
        calls = state["calls"] + 1
        stop = "bad_calls" if bad >= cfg.max_bad_calls else ""
        stop = stop or ("call_limit" if calls >= cfg.max_calls else "")
        return {
            "messages": [*state["messages"], message],
            "steps": [*state["steps"][:-1], step],
            "calls": calls,
            "bad_calls": bad,
            "stop": stop,
        }

    def after_model(state: _State) -> Literal["tools", "__end__"]:
        return END if state["stop"] else "tools"

    def after_tools(state: _State) -> Literal["model", "__end__"]:
        return END if state["stop"] else "model"

    graph = StateGraph(_State)
    graph.add_node("model", model)
    graph.add_node("tools", tools)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", after_model)
    graph.add_conditional_edges("tools", after_tools)
    final = graph.compile().invoke(
        {
            "messages": [
                {"role": "system", "content": SYSTEM},
                {
                    "role": "user",
                    "content": f"Question: {question}\n\nPapers from the first search:\n{titles}",
                },
            ],
            "steps": [],
            "calls": 0,
            "bad_calls": 0,
            "stop": "",
        },
        # A second limit under the one above: two graph steps per tool call.
        {"recursion_limit": 2 * cfg.max_calls + 3},
    )
    gave_up = final["stop"] in ("bad_calls", "no_tool_call")
    steps = final["steps"]
    return AgentResult(
        context=first_ids[: cfg.k_context] if gave_up else box.best(cfg.k_context),
        pool=list(box.pool),
        best_score=max(box.pool.values(), default=float("-inf")),
        steps=steps,
        stop=final["stop"],
        searches=box.searches,
        bad_calls=final["bad_calls"],
        input_tokens=sum(s["input_tokens"] for s in steps),
        output_tokens=sum(s["output_tokens"] for s in steps),
        seconds=sum(s["seconds"] for s in steps),
        tool_seconds=tool_seconds,
    )


def _parse(arguments: str) -> dict:
    try:
        args = json.loads(arguments or "{}")
    except ValueError as exc:
        raise BadToolCall(f"The arguments are not valid JSON: {exc}.") from exc
    if not isinstance(args, dict):
        raise BadToolCall("The arguments must be a JSON object.")
    return args
