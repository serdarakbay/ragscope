"""Token spend per API key and model, shared by threads and processes through one small file."""

import json
import os
import threading
import time
from pathlib import Path

from ragscope.llm.http import LLMUnavailable

LOCK_WAIT = 30.0  # seconds; an update takes milliseconds, so an older lock is a crashed process


class BudgetExceeded(RuntimeError):
    """Raised before a call whose token estimate would exceed `budget_tokens`."""


class BudgetFileError(LLMUnavailable):
    """The spend cannot be read or updated, so no call may be made. The message says what to do."""

    def __init__(self, message: str) -> None:
        RuntimeError.__init__(self, message)


class TokenLedger:
    """Adds up spend. With a file, every update reads it again under a lock file, so clients that
    opened it earlier (or run in another process) never overwrite each other's spend."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._used = self._read()

    @property
    def used(self) -> int:
        with self._lock:
            self._used = self._read()
            return self._used

    def reserve(self, tokens: int, cap: int | None) -> None:
        """Count `tokens` before the call, so calls in flight are seen by every other caller."""

        def check(used: int) -> None:
            if cap is not None and used + tokens > cap:
                raise BudgetExceeded(
                    f"Estimated {tokens} tokens would exceed budget_tokens={cap} (used {used})"
                )

        self._add(tokens, check)

    def adjust(self, tokens: int) -> None:
        """Correct a reservation once the real spend is known (usually a negative number)."""
        self._add(tokens)

    def _add(self, tokens: int, check=None) -> None:
        with self._lock, _FileLock(self.path):
            used = self._read()
            if check is not None:
                check(used)
            new_used = used + tokens
            if self.path is not None:
                tmp = self.path.with_suffix(f".tmp.{os.getpid()}")
                try:
                    tmp.write_text(json.dumps({"tokens_used": new_used}), encoding="utf-8")
                    _replace(tmp, self.path)
                except OSError as exc:
                    tmp.unlink(missing_ok=True)
                    raise BudgetFileError(
                        f"Cannot write Gemini budget file {self.path}: {exc}"
                    ) from exc
            self._used = new_used

    def _read(self) -> int:
        if self.path is None:
            return getattr(self, "_used", 0)
        for attempt in range(20):
            try:
                return int(json.loads(self.path.read_text(encoding="utf-8"))["tokens_used"])
            except FileNotFoundError:
                return 0
            except PermissionError as exc:  # Windows: another process is replacing the file
                if attempt == 19:
                    raise BudgetFileError(
                        f"Cannot read Gemini budget file {self.path}: {exc}. "
                        "Fix the file or delete it to reset the recorded spend."
                    ) from exc
                time.sleep(0.05)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise BudgetFileError(
                    f"Cannot read Gemini budget file {self.path}: {exc}. "
                    "Fix the file or delete it to reset the recorded spend."
                ) from exc
        raise AssertionError("unreachable")


def _replace(src: Path, dst: Path) -> None:
    for attempt in range(20):
        try:
            os.replace(src, dst)
            return
        except PermissionError:  # Windows: a reader has the file open
            if attempt == 19:
                raise
            time.sleep(0.05)


class _FileLock:
    """`<path>.lock`, created exclusively; works between processes on Windows and Linux."""

    def __init__(self, path: Path | None) -> None:
        self.path = None if path is None else path.with_suffix(".lock")

    def __enter__(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise BudgetFileError(f"Cannot create directory for {self.path}: {exc}") from exc
        deadline = time.monotonic() + LOCK_WAIT
        denied = 0  # in a row
        while True:
            try:
                os.close(os.open(self.path, os.O_CREAT | os.O_EXCL))
                return
            except PermissionError as exc:  # Windows: being deleted, over in milliseconds
                denied += 1
                if denied == 100:  # about a second: the folder cannot be written
                    raise BudgetFileError(f"Cannot lock {self.path}: {exc}") from exc
                time.sleep(0.01)
            except FileExistsError:
                denied = 0
                if time.monotonic() > deadline:
                    raise BudgetFileError(
                        f"{self.path} is held for over {LOCK_WAIT:.0f} s. If no other run is "
                        "active, a crashed run left it behind: delete it."
                    ) from None
                time.sleep(0.01)
            except OSError as exc:
                raise BudgetFileError(f"Cannot lock {self.path}: {exc}") from exc

    def __exit__(self, *exc) -> None:
        if self.path is not None:
            self.path.unlink(missing_ok=True)
