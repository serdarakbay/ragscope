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


class LLMClient(Protocol):
    backend: str
    model: str

    def generate(self, prompt: str, *, system: str | None = None) -> LLMResult: ...
