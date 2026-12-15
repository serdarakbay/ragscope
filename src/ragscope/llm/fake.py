"""Deterministic in-memory fake LLM client for unit tests."""

from collections.abc import Callable

from ragscope.llm.base import LLMResult


class FakeLLM:
    """Test double that replies from a mapping or callable and counts calls."""

    backend = "fake"

    def __init__(
        self,
        reply: Callable[[str, str | None], str] | dict[str, str],
        model: str = "fake",
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        seed: int = 42,
        seconds: float = 0.01,
    ) -> None:
        self._reply = reply
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self.seconds = seconds
        self.calls = 0
        self.history: list[tuple[str, str | None]] = []

    def generate(self, prompt: str, *, system: str | None = None) -> LLMResult:
        self.calls += 1
        self.history.append((prompt, system))
        text = self._reply(prompt, system) if callable(self._reply) else self._reply[prompt]
        return LLMResult(
            text=text,
            input_tokens=len(prompt.split()),
            output_tokens=len(text.split()),
            seconds=self.seconds,
            backend=self.backend,
            model=self.model,
            cached=False,
        )
