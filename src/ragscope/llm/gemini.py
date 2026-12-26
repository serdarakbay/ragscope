"""Google Gemini REST client with sliding-window RPM/TPM limits, retries, quota and budget stops."""

import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

from ragscope.config import LLMConfig
from ragscope.llm.base import LLMBadResponse, LLMResult
from ragscope.llm.budget import BudgetExceeded, BudgetFileError, TokenLedger
from ragscope.llm.http import LLMHTTPError, LLMTimeout, LLMUnavailable, post_json

# Verified against Google AI Studio limits on 2026-12-15: (requests/min, tokens/min).
GEMINI_LIMITS: dict[str, tuple[int, int]] = {
    "gemma-4-31b-it": (30, 16_000),
    "gemini-3.5-flash-lite": (15, 250_000),
    "gemini-3.8-flash": (5, 250_000),
}
# ~15 min in all: Gemma 503 "high demand" spikes outlasted 5 min three times in one hour
# (2026-12-17, 12 workers), and each crash costs a restart plus the calls in flight.
_RETRY_WAITS = (2, 4, 8, 16, 32, *([60] * 14))
_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"


class QuotaExhausted(RuntimeError):
    """Raised when Gemini reports a daily quota exhaustion (429 per-day)."""

    def __init__(self, model: str) -> None:
        self.model = model
        super().__init__(
            f"Daily Gemini quota exhausted for {model!r}; rerun later to resume from cache"
        )


def _is_daily_quota(body: str) -> bool:
    low = body.lower()
    return "perday" in low or "per_day" in low or "per day" in low or "daily" in low


class GeminiClient:
    """Calls Gemini `:generateContent` with sliding 60 s RPM/TPM throttling and backoff retries."""

    def __init__(
        self,
        cfg: LLMConfig,
        api_key: str,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        budget_file: Path | None = None,
        retry_waits: tuple[float, ...] = _RETRY_WAITS,
        retry_timeouts: bool = True,
    ) -> None:
        self.cfg = cfg
        self.backend = "gemini"
        self.model = cfg.model
        self.temperature = cfg.temperature
        self.max_tokens = cfg.max_tokens
        self.seed = cfg.seed
        self._api_key = api_key
        self._clock = clock
        self._sleep = sleep
        self._window: deque[tuple[float, int]] = deque()
        self._lock = threading.Lock()  # one client is shared by worker threads: throttle window
        self._retry_waits = retry_waits
        self._retry_timeouts = retry_timeouts
        self.budget_file = budget_file
        self._ledger = TokenLedger(budget_file)
        self.url = f"{_BASE_URL}/{self.model}:generateContent"

    @property
    def tokens_used(self) -> int:
        """Spend of every client on this budget file, calls in flight at their estimate."""
        return self._ledger.used

    def _evict_expired(self, now: float) -> None:
        cutoff = now - 60.0
        while self._window and self._window[0][0] <= cutoff:
            self._window.popleft()

    def _throttle(self, est_tokens: int) -> None:
        limits = GEMINI_LIMITS.get(self.model)
        if limits is None:
            return
        rpm, tpm = limits
        now = self._clock()
        self._evict_expired(now)
        while len(self._window) >= rpm or (
            self._window and sum(tok for _, tok in self._window) + est_tokens > tpm
        ):
            wait = (self._window[0][0] + 60.0) - now
            if wait > 0:
                self._sleep(wait)
            after = self._clock()
            now = after if after > now else now + max(wait, 0.0)
            self._evict_expired(now)
        self._window.append((now, est_tokens))

    def _extract_text(self, data: dict) -> str:
        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        # Thinking models (e.g. gemma-4) return their reasoning as parts marked "thought": true.
        text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
        if text:
            return text
        reason = (
            (data.get("promptFeedback") or {}).get("blockReason")
            or (candidates[0].get("finishReason") if candidates else None)
            or "no candidates"
        )
        raise LLMBadResponse(f"Gemini model {self.model!r} returned no text: {reason}")

    def generate(self, prompt: str, *, system: str | None = None) -> LLMResult:
        is_gemma = self.model.startswith("gemma-")
        user_text = f"{system}\n\n{prompt}" if (system and is_gemma) else prompt
        est_tokens = len(user_text) // 4 + self.max_tokens
        payload: dict = {
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
                "seed": self.seed,
            },
        }
        if is_gemma:
            # Gemma 4 thinks by default and the reasoning eats max_tokens; "minimal" turns it off
            # (thinkingBudget is rejected for Gemma). Checked with a real call on 2026-12-16.
            payload["generationConfig"]["thinkingConfig"] = {"thinkingLevel": "minimal"}
        if system and not is_gemma:
            payload["systemInstruction"] = {"parts": [{"text": system}]}

        self._ledger.reserve(est_tokens, self.cfg.budget_tokens)
        try:
            data, elapsed = self._post(payload, est_tokens)
        except (LLMTimeout, BudgetExceeded, BudgetFileError):
            raise  # the last attempt timed out: it stays charged
        except BaseException:
            self._ledger.adjust(-est_tokens)
            raise

        usage = data.get("usageMetadata") or {}
        in_tok = int(usage.get("promptTokenCount") or 0)
        out_tok = int(usage.get("candidatesTokenCount") or 0) + int(
            usage.get("thoughtsTokenCount") or 0
        )
        if usage:  # no usage reported: the estimate stays charged
            self._ledger.adjust(in_tok + out_tok - est_tokens)
        text = self._extract_text(data)
        return LLMResult(
            text=text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            seconds=elapsed,
            backend=self.backend,
            model=self.model,
            cached=False,
        )

    def _post(self, payload: dict, est_tokens: int) -> tuple[dict, float]:
        """POST with throttling and retries; the last error is raised when they run out. Returns
        the reply and the seconds of the request that got it, without waits and failed attempts.

        The caller has reserved `est_tokens` for one attempt. An attempt that timed out may be
        billed, so it keeps them and the next one needs its own."""
        headers = {"x-goog-api-key": self._api_key}
        for attempt in range(len(self._retry_waits) + 1):
            with self._lock:  # waits inside the lock: other threads must wait too
                self._throttle(est_tokens)
            start = self._clock()
            try:
                data = post_json(self.url, payload, headers, self.cfg.timeout)
                return data, max(self._clock() - start, 0.0)
            except LLMHTTPError as exc:
                if exc.status == 429 and _is_daily_quota(exc.body):
                    raise QuotaExhausted(self.model) from exc
                if exc.status != 429 and not (500 <= exc.status < 600):
                    raise
                if attempt >= len(self._retry_waits):
                    raise
                self._sleep(self._retry_waits[attempt])
            except LLMUnavailable as exc:
                # Dropped connection / timeout (e.g. RemoteDisconnected): same backoff as 5xx.
                timed_out = isinstance(exc, LLMTimeout)
                if attempt >= len(self._retry_waits) or (timed_out and not self._retry_timeouts):
                    raise
                if timed_out:
                    self._ledger.reserve(est_tokens, self.cfg.budget_tokens)
                self._sleep(self._retry_waits[attempt])
        raise AssertionError("unreachable")
