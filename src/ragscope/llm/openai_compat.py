"""OpenAI-compatible chat-completions client (serves both Ollama and vLLM)."""

import time

from ragscope.config import LLMConfig
from ragscope.llm.base import ChatResult, LLMBadResponse, LLMResult, ToolCall
from ragscope.llm.http import post_json


class OpenAICompatClient:
    """Calls `/chat/completions` on Ollama or vLLM with deterministic decoding defaults."""

    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg
        self.backend = cfg.backend
        self.model = cfg.model
        self.temperature = cfg.temperature
        self.max_tokens = cfg.max_tokens
        self.seed = cfg.seed
        self.url = f"{cfg.base_url.rstrip('/')}/chat/completions"

    def generate(self, prompt: str, *, system: str | None = None) -> LLMResult:
        messages = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = self._payload(messages)
        start = time.perf_counter()
        data = post_json(self.url, payload, {}, self.cfg.timeout)
        elapsed = time.perf_counter() - start
        text = self._message(data).get("content") or ""
        if not text.strip():
            # e.g. thinking left on: the reasoning used every token (finish_reason "length").
            reason = data["choices"][0].get("finish_reason")
            raise LLMBadResponse(f"{self.model} returned empty content (finish_reason={reason})")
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

    def chat(self, messages: list[dict], tools: list[dict]) -> ChatResult:
        """One turn that must call a tool. Empty text is normal here."""
        payload = self._payload(messages) | {"tools": tools, "tool_choice": "required"}
        start = time.perf_counter()
        data = post_json(self.url, payload, {}, self.cfg.timeout)
        elapsed = time.perf_counter() - start
        message = self._message(data)
        try:
            calls = [
                ToolCall(
                    c.get("id") or f"call_{i}", c["function"]["name"], c["function"]["arguments"]
                )
                for i, c in enumerate(message.get("tool_calls") or [])
            ]
        except (KeyError, TypeError) as exc:
            raise LLMBadResponse(f"{self.model} returned a malformed tool call") from exc
        usage = data.get("usage") or {}
        return ChatResult(
            text=message.get("content") or "",
            tool_calls=calls,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            seconds=elapsed,
        )

    def _message(self, data: dict) -> dict:
        try:
            return data["choices"][0]["message"] or {}
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMBadResponse(f"{self.model} at {self.url} returned no message content") from exc

    def _payload(self, messages: list[dict]) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
        }
        if self.backend == "ollama":
            # qwen3.5 thinks by default and the reasoning eats max_tokens (content stays empty).
            # Ollama's OpenAI endpoint turns thinking off with reasoning_effort "none"
            # (checked with a real call to qwen3.5:4b on 2026-12-16).
            payload["reasoning_effort"] = "none"
        elif self.backend == "vllm":
            # Qwen3/3.5 chat templates think by default; vLLM turns it off through the template
            # variable enable_thinking (vLLM reasoning_outputs docs). Templates without that
            # variable ignore it.
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        return payload
