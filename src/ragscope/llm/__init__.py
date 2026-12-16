"""LLM client factory and shared types."""

from pathlib import Path

from ragscope.config import LLMConfig
from ragscope.llm.base import LLMBadResponse, LLMClient, LLMResult
from ragscope.llm.cache import CachedClient
from ragscope.llm.env import read_env_key
from ragscope.llm.fake import FakeLLM
from ragscope.llm.gemini import GEMINI_LIMITS, BudgetExceeded, GeminiClient, QuotaExhausted
from ragscope.llm.http import LLMHTTPError, LLMUnavailable
from ragscope.llm.openai_compat import OpenAICompatClient


def make_client(cfg: LLMConfig, cache_dir: Path | None = None) -> LLMClient:
    """Build an LLM client from config, wrapped in `CachedClient` when `cache_dir` is set."""
    if cfg.backend in ("ollama", "vllm"):
        client: LLMClient = OpenAICompatClient(cfg)
    elif cfg.backend == "gemini":
        key = read_env_key(cfg.api_key_env)
        if not key:
            raise ValueError(
                f"Gemini API key not found; set {cfg.api_key_env} in the environment or .env"
            )
        budget_file = cache_dir / "llm" / "budget" / f"{cfg.model}.json" if cache_dir else None
        client = GeminiClient(cfg, key, budget_file=budget_file)
    else:
        raise ValueError(f"Unknown LLM backend: {cfg.backend!r}")
    return CachedClient(client, cache_dir) if cache_dir is not None else client


__all__ = [
    "BudgetExceeded",
    "CachedClient",
    "FakeLLM",
    "GEMINI_LIMITS",
    "GeminiClient",
    "LLMBadResponse",
    "LLMClient",
    "LLMHTTPError",
    "LLMResult",
    "LLMUnavailable",
    "OpenAICompatClient",
    "QuotaExhausted",
    "make_client",
    "read_env_key",
]
