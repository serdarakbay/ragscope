"""Request limits for a public demo: per visitor, per day for everyone, and no expensive options.

The counters live in memory, so they fit one server process and start again when it restarts. They
keep a demo usable; they are not a spending cap. That has to be the API key itself: one from a
project without billing cannot produce a bill.
"""

import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class LimitsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ask_per_visitor_per_day: int = Field(10, ge=1)
    ask_per_day: int = Field(200, ge=1)
    search_per_visitor_per_minute: int = Field(20, ge=1)
    max_k: int = Field(20, ge=1)
    # How many proxies in front of the server append to X-Forwarded-For. The entry the nearest one
    # wrote is the visitor; anything before it can be made up. 0: use the connection's address.
    trusted_proxies: int = Field(0, ge=0)


def load_limits(path: str | Path) -> LimitsConfig:
    return LimitsConfig(**(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}))


class LimitReached(RuntimeError):
    """Too many requests; `retry_after` is in seconds."""

    def __init__(self, message: str, retry_after: int) -> None:
        self.retry_after = retry_after
        super().__init__(message)


class NotInDemo(ValueError):
    """An option that is switched off on a public server."""


class Limiter:
    def __init__(self, cfg: LimitsConfig, clock: Callable[[], float] = time.time) -> None:
        self.cfg = cfg
        self._clock = clock
        self._lock = threading.Lock()
        self._day = -1
        self._asks: dict[str, int] = defaultdict(int)
        self._asks_total = 0
        self._searches: dict[str, deque[float]] = {}

    def visitor(self, forwarded_for: str | None, connection: str | None) -> str:
        n = self.cfg.trusted_proxies
        entries = [e.strip() for e in (forwarded_for or "").split(",") if e.strip()]
        if n and len(entries) >= n:
            return entries[-n]
        return connection or "unknown"

    def check_options(self, k: int | None, rewrite: str, heavy: bool) -> None:
        """`heavy`: the request wants the agent or the gate, which load another model."""
        if k is not None and k > self.cfg.max_k:
            raise NotInDemo(f"k is limited to {self.cfg.max_k} on this server")
        if rewrite != "none" or heavy:
            raise NotInDemo("rewriting, the gate and the agent are switched off on this server")

    def count_search(self, visitor: str) -> None:
        with self._lock:
            now = self._clock()
            # Forget visitors without a search in the last minute, so the table stays small.
            self._searches = {v: t for v, t in self._searches.items() if t[-1] > now - 60}
            times = self._searches.setdefault(visitor, deque())
            while times and times[0] <= now - 60:
                times.popleft()
            if len(times) >= self.cfg.search_per_visitor_per_minute:
                raise LimitReached("Too many searches, wait a moment.", int(times[0] + 61 - now))
            times.append(now)

    def count_ask(self, visitor: str) -> None:
        with self._lock:
            now = self._clock()
            day = int(now // 86400)
            if day != self._day:
                self._day, self._asks_total = day, 0
                self._asks.clear()
            left = int((day + 1) * 86400 - now) + 1
            if self._asks[visitor] >= self.cfg.ask_per_visitor_per_day:
                raise LimitReached("You have used today's questions. Search still works.", left)
            if self._asks_total >= self.cfg.ask_per_day:
                raise LimitReached("The demo's questions for today are used up.", left)
            self._asks[visitor] += 1
            self._asks_total += 1
