"""Disk cache for LLM generations, keyed on backend, model, prompt, system and params."""

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

from ragscope.llm.base import LLMClient, LLMResult


class CachedClient:
    """Wraps any LLMClient with an atomic JSON disk cache under `<cache_dir>/llm/`."""

    def __init__(self, inner: LLMClient, cache_dir: Path, repeat: int | None = None) -> None:
        self.inner = inner
        self.cache_dir = Path(cache_dir)
        self.repeat = repeat  # salts the key; None keeps every pre-repeat key unchanged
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
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
        os.replace(tmp, path)
        return result
