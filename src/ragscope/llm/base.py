"""Core LLM client protocol and result dataclass."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    seconds: float
    backend: str
    model: str
    cached: bool = False


class LLMBadResponse(Exception):
    """The backend answered but returned no usable text (safety block, empty candidate)."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text as the model wrote it; the caller checks it


@dataclass(frozen=True)
class ChatResult:
    text: str
    tool_calls: list[ToolCall]
    input_tokens: int
    output_tokens: int
    seconds: float
    cached: bool = False


class ChatClient(Protocol):
    """A client that can call tools (the agent needs one; plain answers need only LLMClient)."""

    backend: str
    model: str

    def chat(self, messages: list[dict], tools: list[dict]) -> ChatResult: ...


class LLMClient(Protocol):
    backend: str
    model: str

    def generate(self, prompt: str, *, system: str | None = None) -> LLMResult: ...
