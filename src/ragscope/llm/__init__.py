"""LLM client factory and shared types."""

from pathlib import Path

from ragscope.config import LLMConfig
from ragscope.env import read_env_key
from ragscope.llm.base import LLMBadResponse, LLMClient, LLMResult
from ragscope.llm.budget import BudgetExceeded
from ragscope.llm.cache import CachedClient
from ragscope.llm.fake import FakeLLM
from ragscope.llm.gemini import GEMINI_LIMITS, GeminiClient, QuotaExhausted
from ragscope.llm.http import LLMHTTPError, LLMUnavailable
from ragscope.llm.openai_compat import OpenAICompatClient


def make_client(
    cfg: LLMConfig,
    cache_dir: Path | None = None,
    repeat: int | None = None,
    workers: int = 1,
    retry_waits: tuple[float, ...] | None = None,
    retry_timeouts: bool = True,
) -> LLMClient:
    """Build an LLM client from config, wrapped in `CachedClient` when `cache_dir` is set.
    `retry_waits` replaces Gemini's long batch-run backoff (a server cannot wait 15 minutes);
    `retry_timeouts=False` gives up after one attempt without a reply, which may be billed."""
    if cfg.backend in ("ollama", "vllm"):
        client: LLMClient = OpenAICompatClient(cfg)
    elif cfg.backend == "gemini":
        key = read_env_key(cfg.api_key_env)
        if not key:
            raise ValueError(
                f"Gemini API key not found; set {cfg.api_key_env} in the environment or .env"
            )
        if not (key.isascii() and key.isprintable()):  # http.client would print it in its error
            raise ValueError(f"{cfg.api_key_env} contains a character that no API key has")
        budget_file = None
        if cache_dir:
            # The default key keeps its old file; any other key has its own budget.
            name = (
                cfg.model
                if cfg.api_key_env == "GEMINI_API_KEY"
                else f"{cfg.model}__{cfg.api_key_env}"
            )
            budget_file = cache_dir / "llm" / "budget" / f"{name}.json"
        waits = {} if retry_waits is None else {"retry_waits": retry_waits}
        client = GeminiClient(
            cfg, key, budget_file=budget_file, retry_timeouts=retry_timeouts, **waits
        )
    else:
        raise ValueError(f"Unknown LLM backend: {cfg.backend!r}")
    return CachedClient(client, cache_dir, repeat, workers) if cache_dir is not None else client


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
