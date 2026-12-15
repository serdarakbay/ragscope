"""OpenAI-compatible chat-completions client (serves both Ollama and vLLM)."""

import time

from ragscope.config import LLMConfig
from ragscope.llm.base import LLMResult
from ragscope.llm.http import post_json

_DEFAULT_BASE_URLS = {
    "ollama": "http://localhost:11434/v1",
    "vllm": "http://localhost:8000/v1",
}


class OpenAICompatClient:
    """Calls `/chat/completions` on Ollama or vLLM with deterministic decoding defaults."""

    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg
        self.backend = cfg.backend
        self.model = cfg.model
        self.temperature = cfg.temperature
        self.max_tokens = cfg.max_tokens
        self.seed = cfg.seed
        base = cfg.base_url or _DEFAULT_BASE_URLS.get(cfg.backend, "")
        if not base:
            raise ValueError(f"base_url is required for backend={cfg.backend!r}")
        self.url = f"{base.rstrip('/')}/chat/completions"

    def generate(self, prompt: str, *, system: str | None = None) -> LLMResult:
        messages = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
        }
        start = time.perf_counter()
        data = post_json(self.url, payload, {}, self.cfg.timeout)
        elapsed = time.perf_counter() - start
        text = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage") or {}
        return LLMResult(
            text=text,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            seconds=elapsed,
            backend=self.backend,
            model=self.model,
            cached=False,
        )
