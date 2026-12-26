"""Disk cache for LLM generations, keyed on backend, model, prompt, system and params."""

import contextlib
import hashlib
import json
import logging
import os
import threading
from dataclasses import asdict
from pathlib import Path

from ragscope.llm.base import ChatResult, LLMClient, LLMResult, ToolCall


class CachedClient:
    """Wraps any LLMClient with an atomic JSON disk cache under `<cache_dir>/llm/`."""

    def __init__(
        self, inner: LLMClient, cache_dir: Path, repeat: int | None = None, workers: int = 1
    ) -> None:
        self.inner = inner
        self.cache_dir = Path(cache_dir)
        self.repeat = repeat  # salts the key; None keeps every pre-repeat key unchanged
        self.workers = workers  # salts repeat keys only, so c=1 and c=8 repeats are distinct
        self.backend = inner.backend
        self.model = inner.model
        self.temperature = getattr(inner, "temperature", 0.0)
        self.max_tokens = getattr(inner, "max_tokens", 512)
        self.seed = getattr(inner, "seed", 42)

    def _key(self, prompt: str, system: str | None) -> str:
        fields = {
            "backend": self.backend,
            "model": self.model,
            "prompt": prompt,
            "system": system,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
        }
        if self.repeat is not None:
            fields["repeat"] = self.repeat
            fields["workers"] = self.workers
        raw = json.dumps(fields, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def generate(self, prompt: str, *, system: str | None = None) -> LLMResult:
        key = self._key(prompt, system)
        path = self.cache_dir / "llm" / key[:2] / f"{key}.json"
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return LLMResult(**(data | {"cached": True}))
            except (OSError, ValueError, TypeError):
                pass  # damaged cache entry: regenerate cleanly
        result = self.inner.generate(prompt, system=system)
        self._write(path, result)
        return result

    def chat(self, messages: list[dict], tools: list[dict]) -> ChatResult:
        """Cached tool-calling turn. Its key covers the whole conversation and the tools."""
        raw = json.dumps(
            {
                "kind": "chat",
                "backend": self.backend,
                "model": self.model,
                "messages": messages,
                "tools": tools,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "seed": self.seed,
                "repeat": self.repeat,
            },
            sort_keys=True,
        )
        key = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        path = self.cache_dir / "llm" / key[:2] / f"{key}.json"
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                calls = [ToolCall(**c) for c in data["tool_calls"]]
                return ChatResult(**(data | {"tool_calls": calls, "cached": True}))
            except (OSError, ValueError, TypeError, KeyError):
                pass  # damaged cache entry: ask again
        result = self.inner.chat(messages, tools)
        self._write(path, result)
        return result

    @staticmethod
    def _write(path: Path, result: LLMResult | ChatResult) -> None:
        tmp = path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
            os.replace(tmp, path)
        except OSError as exc:  # a full disk; on Windows also another writer saving this entry
            logging.getLogger(__name__).warning("LLM reply not cached: %s", exc)
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
