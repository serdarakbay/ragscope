"""Stdlib HTTP JSON helpers so LLM clients share error handling and need no new dependencies."""

import http.client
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


class LLMTimeout(LLMUnavailable):
    """No whole reply to a request that was sent: the backend may have done (and billed) it."""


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
            try:  # the model has answered by now, so a retry could be billed again
                return json.loads(resp.read().decode("utf-8"))
            except ValueError as exc:
                raise LLMTimeout(url, "the reply is not JSON") from exc
            except (http.client.HTTPException, OSError) as exc:
                raise LLMTimeout(url, f"the reply was cut: {exc}") from exc
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except (http.client.HTTPException, OSError):  # the status is what matters
            body = ""
        raise LLMHTTPError(exc.code, body, url) from exc
    except TimeoutError as exc:  # while connecting, urllib wraps it in a URLError
        raise LLMTimeout(url, str(exc)) from exc
    except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
        raise LLMUnavailable(url, str(exc)) from exc


def post_json(url: str, payload: dict, headers: dict[str, str], timeout: float) -> dict:
    """POST JSON to `url` and decode the JSON response."""
    return _request_json(url, "POST", headers=headers, payload=payload, timeout=timeout)


def get_json(url: str, timeout: float) -> dict:
    """GET `url` and decode the JSON response."""
    return _request_json(url, "GET", timeout=timeout)
