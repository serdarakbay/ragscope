"""Unit tests for the Gemini backend: request shape, throttling, retries, quota and budget."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from ragscope.config import LLMConfig
from ragscope.env import read_env_key
from ragscope.llm import make_client
from ragscope.llm.base import LLMBadResponse
from ragscope.llm.budget import BudgetExceeded, BudgetFileError, TokenLedger
from ragscope.llm.gemini import GeminiClient, QuotaExhausted
from ragscope.llm.http import LLMHTTPError, LLMTimeout, LLMUnavailable


def _ok_resp(text="ok", in_tok=10, out_tok=5):
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}}],
        "usageMetadata": {"promptTokenCount": in_tok, "candidatesTokenCount": out_tok},
    }


def test_request_shape_and_parse(monkeypatch):
    seen = {}

    def fake_post(url, payload, headers, timeout):
        seen["url"] = url
        seen["payload"] = payload
        seen["headers"] = headers
        return {
            "candidates": [{"content": {"parts": [{"text": "part1"}, {"text": " part2"}]}}],
            "usageMetadata": {"promptTokenCount": 21, "candidatesTokenCount": 7},
        }

    monkeypatch.setattr("ragscope.llm.gemini.post_json", fake_post)
    cfg = LLMConfig(backend="gemini", model="gemini-3.5-flash-lite", max_tokens=256)
    res = GeminiClient(cfg, "secret-key").generate("hello", system="be precise")

    assert seen["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-3.5-flash-lite:generateContent"
    )
    assert seen["headers"]["x-goog-api-key"] == "secret-key"
    assert seen["payload"]["systemInstruction"] == {"parts": [{"text": "be precise"}]}
    assert seen["payload"]["contents"] == [{"role": "user", "parts": [{"text": "hello"}]}]
    assert seen["payload"]["generationConfig"] == {
        "temperature": 0.0,
        "maxOutputTokens": 256,
        "seed": 42,
    }
    assert res.text == "part1 part2"
    assert res.input_tokens == 21 and res.output_tokens == 7
    assert res.backend == "gemini" and res.model == "gemini-3.5-flash-lite"


def test_gemma_gets_system_in_prompt(monkeypatch):
    seen = {}

    def fake_post(url, payload, headers, timeout):
        seen["payload"] = payload
        return _ok_resp("yes")

    monkeypatch.setattr("ragscope.llm.gemini.post_json", fake_post)
    cfg = LLMConfig(backend="gemini", model="gemma-4-31b-it")
    GeminiClient(cfg, "k").generate("the question", system="system rules")

    assert "systemInstruction" not in seen["payload"]
    text = seen["payload"]["contents"][0]["parts"][0]["text"]
    assert "system rules" in text and "the question" in text


def test_waits_when_rpm_reached(monkeypatch):
    monkeypatch.setattr("ragscope.llm.gemini.post_json", lambda *a: _ok_resp())
    now = {"t": 100.0}
    sleeps = []

    def fake_sleep(dt):
        sleeps.append(dt)
        now["t"] += dt

    cfg = LLMConfig(backend="gemini", model="gemma-4-31b-it", max_tokens=10)
    client = GeminiClient(cfg, "k", clock=lambda: now["t"], sleep=fake_sleep)
    for i in range(30):
        client.generate(f"q{i}")
    assert sleeps == []

    client.generate("q30")
    assert sleeps == [pytest.approx(60.0)]


def test_waits_when_tpm_reached(monkeypatch):
    monkeypatch.setattr("ragscope.llm.gemini.post_json", lambda *a: _ok_resp())
    now = {"t": 10.0}
    sleeps = []

    def fake_sleep(dt):
        sleeps.append(dt)
        now["t"] += dt

    # gemma-4-31b-it TPM = 16_000; 32,000 chars -> ~8,000 est tokens each (+100 max_tokens)
    cfg = LLMConfig(backend="gemini", model="gemma-4-31b-it", max_tokens=100)
    client = GeminiClient(cfg, "k", clock=lambda: now["t"], sleep=fake_sleep)
    big_prompt = "x" * 32_000
    client.generate(big_prompt)
    assert sleeps == []

    client.generate(big_prompt)  # 8100 + 8100 > 16000 -> must wait for window to expire
    assert sleeps == [pytest.approx(60.0)]


def test_retries_minute_429_then_succeeds(monkeypatch):
    calls = {"n": 0}
    sleeps = []

    def fake_post(url, payload, headers, timeout):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise LLMHTTPError(429, "Rate limit exceeded per minute", url)
        return _ok_resp("finally")

    monkeypatch.setattr("ragscope.llm.gemini.post_json", fake_post)
    cfg = LLMConfig(backend="gemini", model="gemini-3.5-flash-lite")
    res = GeminiClient(cfg, "k", sleep=sleeps.append).generate("hi")
    assert res.text == "finally"
    assert calls["n"] == 3
    assert sleeps == [2, 4]


def test_daily_quota_raises_quota_exhausted(monkeypatch):
    sleeps = []

    def fake_post(url, payload, headers, timeout):
        raise LLMHTTPError(
            429,
            '{"error": {"message": "Quota exceeded for GenerateRequestsPerDayPerProjectPerModel"}}',
            url,
        )

    monkeypatch.setattr("ragscope.llm.gemini.post_json", fake_post)
    cfg = LLMConfig(backend="gemini", model="gemma-4-31b-it")
    with pytest.raises(QuotaExhausted, match="gemma-4-31b-it"):
        GeminiClient(cfg, "k", sleep=sleeps.append).generate("hi")
    assert sleeps == []


def test_budget_exceeded_before_call(monkeypatch):
    calls = {"n": 0}

    def fake_post(url, payload, headers, timeout):
        calls["n"] += 1
        return _ok_resp("ok", in_tok=60, out_tok=40)

    monkeypatch.setattr("ragscope.llm.gemini.post_json", fake_post)
    cfg = LLMConfig(backend="gemini", model="gemini-3.8-flash", max_tokens=50, budget_tokens=140)
    client = GeminiClient(cfg, "k")
    client.generate("abcd")  # used becomes 100
    assert calls["n"] == 1
    with pytest.raises(BudgetExceeded):
        client.generate("x" * 200)  # est 100 + used 100 > 140 -> rejected before POST
    assert calls["n"] == 1


def test_missing_key_names_env_var(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_MISSING_TEST_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    cfg = LLMConfig(backend="gemini", model="gemma-4-31b-it", api_key_env="GEMINI_MISSING_TEST_KEY")
    with pytest.raises(ValueError, match="GEMINI_MISSING_TEST_KEY"):
        make_client(cfg, None)


def test_read_env_key_from_file(monkeypatch, tmp_path):
    monkeypatch.delenv("TEST_ENV_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text('# comment\nOTHER=1\nTEST_ENV_KEY="abc-123"\n', encoding="utf-8")
    assert read_env_key("TEST_ENV_KEY", env_file) == "abc-123"
    monkeypatch.setenv("TEST_ENV_KEY", "from-os-env")
    assert read_env_key("TEST_ENV_KEY", env_file) == "from-os-env"


def test_budget_persists_across_clients(monkeypatch, tmp_path):
    monkeypatch.setattr("ragscope.llm.gemini.post_json", lambda *a: _ok_resp(in_tok=60, out_tok=40))
    cfg = LLMConfig(backend="gemini", model="gemini-3.8-flash", max_tokens=50, budget_tokens=140)
    budget_file = tmp_path / "budget" / "gemini-3.8-flash.json"
    GeminiClient(cfg, "k", budget_file=budget_file).generate("abcd")
    assert json.loads(budget_file.read_text(encoding="utf-8"))["tokens_used"] == 100

    second = GeminiClient(cfg, "k", budget_file=budget_file)
    assert second.tokens_used == 100
    with pytest.raises(BudgetExceeded):
        second.generate("x" * 200)


def test_make_client_sets_budget_file(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_BUDGET_TEST_KEY", "k")
    cfg = LLMConfig(backend="gemini", model="gemma-4-31b-it", api_key_env="GEMINI_BUDGET_TEST_KEY")
    client = make_client(cfg, tmp_path)
    name = "gemma-4-31b-it__GEMINI_BUDGET_TEST_KEY.json"  # non-default key: own budget file
    assert client.inner.budget_file == tmp_path / "llm" / "budget" / name


def test_thoughts_tokens_counted(monkeypatch):
    resp = _ok_resp(in_tok=10, out_tok=5)
    resp["usageMetadata"]["thoughtsTokenCount"] = 30
    monkeypatch.setattr("ragscope.llm.gemini.post_json", lambda *a: resp)
    cfg = LLMConfig(backend="gemini", model="gemini-3.8-flash")
    client = GeminiClient(cfg, "k")
    res = client.generate("hi")
    assert res.output_tokens == 35
    assert client.tokens_used == 45


@pytest.mark.parametrize(
    "resp, reason",
    [
        ({"promptFeedback": {"blockReason": "SAFETY"}}, "SAFETY"),
        ({"candidates": [{"finishReason": "MAX_TOKENS"}]}, "MAX_TOKENS"),
        ({"candidates": [{"finishReason": "STOP", "content": {"role": "model"}}]}, "STOP"),
    ],
)
def test_response_without_text_raises_bad_response(monkeypatch, resp, reason):
    monkeypatch.setattr("ragscope.llm.gemini.post_json", lambda *a: resp)
    cfg = LLMConfig(backend="gemini", model="gemini-3.8-flash")
    with pytest.raises(LLMBadResponse, match=f"gemini-3.8-flash.*{reason}"):
        GeminiClient(cfg, "k").generate("hi")


def test_missing_usage_metadata_adds_estimate(monkeypatch):
    resp = {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}
    monkeypatch.setattr("ragscope.llm.gemini.post_json", lambda *a: resp)
    cfg = LLMConfig(backend="gemini", model="gemini-3.8-flash", max_tokens=50)
    client = GeminiClient(cfg, "k")
    client.generate("abcdefgh")  # est = 8 // 4 + 50
    assert client.tokens_used == 52


def test_corrupt_budget_file_raises(tmp_path):
    budget_file = tmp_path / "budget.json"
    budget_file.write_text("{not json", encoding="utf-8")
    cfg = LLMConfig(backend="gemini", model="gemini-3.8-flash")
    with pytest.raises(RuntimeError, match=r"budget\.json.*delete"):
        GeminiClient(cfg, "k", budget_file=budget_file)


def test_thought_parts_are_skipped(monkeypatch):
    resp = _ok_resp()
    resp["candidates"][0]["content"]["parts"] = [
        {"text": "*   Task: write one question ...", "thought": True},
        {"text": "What does BM25 saturate?"},
    ]
    monkeypatch.setattr("ragscope.llm.gemini.post_json", lambda *a: resp)
    cfg = LLMConfig(backend="gemini", model="gemma-4-31b-it")
    assert GeminiClient(cfg, "k").generate("hi").text == "What does BM25 saturate?"


def test_only_thought_parts_raises_bad_response(monkeypatch):
    resp = {
        "candidates": [
            {
                "finishReason": "MAX_TOKENS",
                "content": {"parts": [{"text": "*   Constraint 1 ...", "thought": True}]},
            }
        ]
    }
    monkeypatch.setattr("ragscope.llm.gemini.post_json", lambda *a: resp)
    cfg = LLMConfig(backend="gemini", model="gemma-4-31b-it")
    with pytest.raises(LLMBadResponse, match="MAX_TOKENS"):
        GeminiClient(cfg, "k").generate("hi")


@pytest.mark.parametrize(
    ("model", "expected"),
    [("gemma-4-31b-it", {"thinkingLevel": "minimal"}), ("gemini-3.5-flash-lite", None)],
)
def test_thinking_turned_off_for_gemma_only(monkeypatch, model, expected):
    seen = {}

    def fake_post(url, payload, headers, timeout):
        seen["payload"] = payload
        return _ok_resp()

    monkeypatch.setattr("ragscope.llm.gemini.post_json", fake_post)
    GeminiClient(LLMConfig(backend="gemini", model=model), "k").generate("hi")
    assert seen["payload"]["generationConfig"].get("thinkingConfig") == expected


def test_retries_dropped_connection_then_succeeds(monkeypatch):
    calls = {"n": 0}
    sleeps = []

    def fake_post(url, payload, headers, timeout):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise LLMUnavailable(url, "RemoteDisconnected")
        return _ok_resp("back")

    monkeypatch.setattr("ragscope.llm.gemini.post_json", fake_post)
    cfg = LLMConfig(backend="gemini", model="gemma-4-31b-it")
    res = GeminiClient(cfg, "k", sleep=sleeps.append).generate("hi")
    assert res.text == "back"
    assert calls["n"] == 3
    assert sleeps == [2, 4]


def test_dropped_connection_raises_after_all_retries(monkeypatch):
    sleeps = []

    def fake_post(url, payload, headers, timeout):
        raise LLMUnavailable(url, "RemoteDisconnected")

    monkeypatch.setattr("ragscope.llm.gemini.post_json", fake_post)
    cfg = LLMConfig(backend="gemini", model="gemma-4-31b-it")
    with pytest.raises(LLMUnavailable, match="generativelanguage"):
        GeminiClient(cfg, "k", sleep=sleeps.append).generate("hi")
    assert sleeps == [2, 4, 8, 16, 32] + [60] * 14  # ~15 min rides out 503 spikes


def test_concurrent_calls_count_every_token(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr("ragscope.llm.gemini.post_json", lambda *a: _ok_resp(in_tok=7, out_tok=3))
    cfg = LLMConfig(backend="gemini", model="gemma-4-31b-it")
    budget_file = tmp_path / "budget.json"
    client = GeminiClient(cfg, "k", sleep=lambda s: None, budget_file=budget_file)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: client.generate("hi"), range(200)))
    assert client.tokens_used == 2000
    assert json.loads(budget_file.read_text(encoding="utf-8"))["tokens_used"] == 2000


def _usage(n):
    return {
        "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
        "usageMetadata": {"promptTokenCount": n, "candidatesTokenCount": 0},
    }


def _budget_client(tmp_path, budget=None, **kw):
    cfg = LLMConfig(backend="gemini", model="paid-x", max_tokens=100, budget_tokens=budget)
    return GeminiClient(cfg, "k", budget_file=tmp_path / "budget.json", **kw)


def test_two_clients_on_one_budget_file_add_up(monkeypatch, tmp_path):
    monkeypatch.setattr("ragscope.llm.gemini.post_json", lambda *a, **k: _usage(50))
    a, b = _budget_client(tmp_path), _budget_client(tmp_path)  # both opened before any spend
    for client in (a, b, a, b):
        client.generate("hi")
    assert json.loads((tmp_path / "budget.json").read_text("utf-8"))["tokens_used"] == 200
    assert b.tokens_used == 200


def test_calls_in_flight_count_against_the_budget(monkeypatch, tmp_path):
    """Eight calls start together with room for one: the others must be refused."""
    gate = threading.Barrier(8, timeout=5)
    started = threading.Event()
    release = threading.Event()
    calls = []

    def slow_post(*a, **k):
        calls.append(1)
        started.set()
        assert release.wait(5)
        return _usage(100)

    monkeypatch.setattr("ragscope.llm.gemini.post_json", slow_post)
    client = _budget_client(tmp_path, budget=150)

    def ask(_):
        gate.wait()
        try:
            return client.generate("hi").text
        except BudgetExceeded:
            return None

    with ThreadPoolExecutor(8) as pool:
        futs = [pool.submit(ask, i) for i in range(8)]
        assert started.wait(5)
        release.set()
        replies = [f.result(timeout=5) for f in futs]
    assert replies.count("ok") == 1 and len(calls) == 1
    assert client.tokens_used == 100


def test_ledger_wraps_permission_errors_and_keeps_in_memory_state(monkeypatch, tmp_path):
    path = tmp_path / "budget.json"
    ledger = TokenLedger(path)
    ledger.reserve(100, 1000)
    assert ledger.used == 100

    # Write failure wraps OSError in BudgetFileError and leaves in-memory count intact.
    monkeypatch.setattr(
        "ragscope.llm.budget._replace", lambda *a: (_ for _ in ()).throw(PermissionError("locked"))
    )
    with pytest.raises(BudgetFileError, match="Cannot write"):
        ledger.reserve(50, 1000)
    assert ledger._used == 100
    assert json.loads(path.read_text(encoding="utf-8"))["tokens_used"] == 100

    # Exhausted read PermissionError wraps in BudgetFileError (never raw PermissionError).
    orig_read = __import__("pathlib").Path.read_text

    def deny_budget(self, *a, **k):
        if self == path:
            raise PermissionError("busy")
        return orig_read(self, *a, **k)

    monkeypatch.setattr("pathlib.Path.read_text", deny_budget)
    monkeypatch.setattr("ragscope.llm.budget.time.sleep", lambda _: None)
    with pytest.raises(BudgetFileError, match="Cannot read"):
        ledger.reserve(10, 1000)


def test_timeout_followed_by_budget_file_error_keeps_charge(monkeypatch, tmp_path):
    client = _budget_client(tmp_path / "g", budget=1000, retry_waits=(0,))
    real_reserve = client._ledger.reserve
    seen = {"n": 0}

    def fail_second_reserve(tokens, cap):
        seen["n"] += 1
        if seen["n"] == 2:
            raise BudgetFileError("disk locked")
        return real_reserve(tokens, cap)

    monkeypatch.setattr(client._ledger, "reserve", fail_second_reserve)
    monkeypatch.setattr(
        "ragscope.llm.gemini.post_json",
        lambda *a, **k: (_ for _ in ()).throw(LLMTimeout("read timed out")),
    )
    with pytest.raises(BudgetFileError, match="disk locked"):
        client.generate("hi")
    assert client.tokens_used > 0


def test_failed_call_gives_its_reservation_back(monkeypatch, tmp_path):
    def fail(*a, **k):
        raise LLMHTTPError(400, "bad", "u")

    monkeypatch.setattr("ragscope.llm.gemini.post_json", fail)
    client = _budget_client(tmp_path, budget=1000)
    with pytest.raises(LLMHTTPError):
        client.generate("hi")
    assert client.tokens_used == 0


def test_retry_waits_can_be_shortened(monkeypatch, tmp_path):
    waits = []

    def fail(*a, **k):
        raise LLMHTTPError(503, "busy", "u")

    monkeypatch.setattr("ragscope.llm.gemini.post_json", fail)
    client = _budget_client(tmp_path, sleep=waits.append, retry_waits=(1, 2))
    with pytest.raises(LLMHTTPError):
        client.generate("hi")
    assert waits == [1, 2]


def test_seconds_leave_out_waits_and_failed_attempts(monkeypatch):
    now = {"t": 0.0}
    calls = []

    def sleep(dt):
        now["t"] += dt

    def fake_post(url, payload, headers, timeout):
        calls.append(1)
        now["t"] += 5.0 if len(calls) == 1 else 1.0
        if len(calls) == 1:
            raise LLMHTTPError(503, "busy", url)
        return _ok_resp()

    monkeypatch.setattr("ragscope.llm.gemini.post_json", fake_post)
    cfg = LLMConfig(backend="gemini", model="gemini-3.5-flash-lite")
    client = GeminiClient(cfg, "k", clock=lambda: now["t"], sleep=sleep)
    seconds = [client.generate("hi").seconds for _ in range(16)]
    assert now["t"] > 60  # the backoff and the wait for the 16th request did happen
    assert seconds == [pytest.approx(1.0)] * 16


def _time_out(*a, **k):
    raise LLMTimeout("u", "timed out")


def test_attempts_that_timed_out_stay_charged(monkeypatch, tmp_path):
    monkeypatch.setattr("ragscope.llm.gemini.post_json", _time_out)
    client = _budget_client(tmp_path, sleep=lambda s: None, retry_waits=(1, 2))
    with pytest.raises(LLMTimeout):
        client.generate("abcd")  # estimate 1 + 100, three attempts
    assert client.tokens_used == 303


def test_success_after_a_timeout_charges_both_attempts(monkeypatch, tmp_path):
    calls = []

    def post(*a, **k):
        calls.append(1)
        return _time_out() if len(calls) == 1 else _usage(20)

    monkeypatch.setattr("ragscope.llm.gemini.post_json", post)
    client = _budget_client(tmp_path, sleep=lambda s: None)
    client.generate("abcd")
    assert client.tokens_used == 101 + 20


def test_retry_after_a_timeout_must_fit_the_budget(monkeypatch, tmp_path):
    calls, waits = [], []

    def post(*a, **k):
        calls.append(1)
        _time_out()

    monkeypatch.setattr("ragscope.llm.gemini.post_json", post)
    client = _budget_client(tmp_path, budget=250, sleep=waits.append)
    with pytest.raises(BudgetExceeded):
        client.generate("abcd")
    assert len(calls) == 2 and client.tokens_used == 202
    assert waits == [2]  # it does not wait for a retry it cannot pay


def test_refused_connections_are_refunded(monkeypatch, tmp_path):
    def refuse(*a, **k):
        raise LLMUnavailable("u", "refused")

    monkeypatch.setattr("ragscope.llm.gemini.post_json", refuse)
    client = _budget_client(tmp_path, budget=150, sleep=lambda s: None, retry_waits=(1, 2))
    with pytest.raises(LLMUnavailable):
        client.generate("abcd")
    assert client.tokens_used == 0


def test_leftover_budget_lock_is_an_unavailable_backend(monkeypatch, tmp_path):
    monkeypatch.setattr("ragscope.llm.budget.LOCK_WAIT", 0.05)
    client = _budget_client(tmp_path)
    (tmp_path / "budget.lock").touch()
    with pytest.raises(LLMUnavailable, match=r"^.*budget\.lock is held.*delete it"):
        client.generate("hi")


def test_budget_folder_without_write_access_is_not_called_a_held_lock(monkeypatch, tmp_path):
    client = _budget_client(tmp_path)
    monkeypatch.setattr("ragscope.llm.budget.LOCK_WAIT", 3.0)

    def denied(*a, **k):
        raise PermissionError("access denied")

    monkeypatch.setattr("ragscope.llm.budget.os.open", denied)
    with pytest.raises(LLMUnavailable, match=r"^Cannot lock .*access denied"):
        client.generate("hi")


def test_a_server_does_not_repeat_a_question_that_timed_out(monkeypatch, tmp_path):
    calls = []

    def fake_post(*a, **k):
        calls.append(1)
        raise LLMTimeout("u", "timed out")

    monkeypatch.setattr("ragscope.llm.gemini.post_json", fake_post)
    client = _budget_client(tmp_path, sleep=lambda s: None, retry_timeouts=False)
    with pytest.raises(LLMTimeout):
        client.generate("abcd")
    assert len(calls) == 1 and client.tokens_used == 101  # one attempt, still charged


def test_an_error_whose_body_never_arrives_keeps_its_status(monkeypatch):
    import urllib.error

    from ragscope.llm import http

    class Stalled:
        def read(self, *a):
            raise TimeoutError("timed out")

        def close(self):
            pass

    def refuse(*a, **k):
        raise urllib.error.HTTPError("http://u", 503, "busy", {}, Stalled())

    monkeypatch.setattr(http.urllib.request, "urlopen", refuse)
    with pytest.raises(LLMHTTPError) as err:
        http.get_json("http://u", timeout=1)
    assert err.value.status == 503 and err.value.body == ""
