"""Stdlib HTTP JSON helpers so LLM clients share error handling and need no new dependencies."""

import json
import urllib.error
import urllib.request


class LLMHTTPError(RuntimeError):
    """HTTP 4xx/5xx returned by an LLM endpoint."""

    def __init__(self, status: int, body: str, url: str) -> None:
        self.status = status
        self.body = body
        self.url = url
        super().__init__(f"LLM HTTP {status} from {url}: {body[:200]}")


class LLMUnavailable(RuntimeError):
    """Connection failure or timeout reaching an LLM endpoint."""

    def __init__(self, url: str, reason: str = "connection failed") -> None:
        self.url = url
        super().__init__(f"LLM backend unavailable at {url}: {reason}")


def _request_json(
    url: str,
    method: str,
    headers: dict[str, str] | None = None,
    payload: dict | None = None,
    timeout: float = 120.0,
) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = dict(headers or {})
    if data is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise LLMHTTPError(exc.code, body, url) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMUnavailable(url, str(exc)) from exc


def post_json(url: str, payload: dict, headers: dict[str, str], timeout: float) -> dict:
    """POST JSON to `url` and decode the JSON response."""
    return _request_json(url, "POST", headers=headers, payload=payload, timeout=timeout)


def get_json(url: str, headers: dict[str, str] | None = None, timeout: float = 1.0) -> dict:
    """GET JSON from `url` and decode the JSON response."""
    return _request_json(url, "GET", headers=headers, timeout=timeout)
