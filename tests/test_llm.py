"""Unit tests for the LLM client core, OpenAI-compatible backend, and disk cache."""

import io
import urllib.error
from pathlib import Path

import pytest
from pydantic import ValidationError

from ragscope.config import LLMConfig, load_llm_config
from ragscope.llm import make_client
from ragscope.llm.cache import CachedClient
from ragscope.llm.fake import FakeLLM
from ragscope.llm.http import LLMHTTPError, LLMTimeout, LLMUnavailable, post_json
from ragscope.llm.openai_compat import OpenAICompatClient


def test_openai_compat_request_and_parse(monkeypatch):
    seen = {}

    def fake_post(url, payload, headers, timeout):
        seen["url"] = url
        seen["payload"] = payload
        seen["timeout"] = timeout
        return {
            "choices": [{"message": {"content": "hello world"}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 4},
        }

    monkeypatch.setattr("ragscope.llm.openai_compat.post_json", fake_post)
    cfg = LLMConfig(backend="ollama", model="qwen3:4b")
    res = OpenAICompatClient(cfg).generate("hi", system="be brief")

    assert seen["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert seen["payload"]["temperature"] == 0.0
    assert seen["payload"]["seed"] == 42
    assert seen["payload"]["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"},
    ]
    assert res.text == "hello world"
    assert res.input_tokens == 11 and res.output_tokens == 4
    assert res.backend == "ollama" and res.model == "qwen3:4b"
    assert res.cached is False


@pytest.mark.parametrize(("backend", "expected"), [("ollama", "none"), ("vllm", None)])
def test_openai_compat_turns_off_thinking_on_ollama_only(monkeypatch, backend, expected):
    seen = {}

    def fake_post(url, payload, headers, timeout):
        seen["payload"] = payload
        return {"choices": [{"message": {"content": "q?"}}], "usage": {}}

    monkeypatch.setattr("ragscope.llm.openai_compat.post_json", fake_post)
    res = OpenAICompatClient(LLMConfig(backend=backend, model="qwen3.5:4b")).generate("hi")
    assert seen["payload"].get("reasoning_effort") == expected
    assert res.text == "q?"


@pytest.mark.parametrize(
    ("backend", "expected"), [("vllm", {"enable_thinking": False}), ("ollama", None)]
)
def test_openai_compat_turns_off_thinking_on_vllm(monkeypatch, backend, expected):
    seen = {}

    def fake_post(url, payload, headers, timeout):
        seen["payload"] = payload
        return {"choices": [{"message": {"content": "q?"}}], "usage": {}}

    monkeypatch.setattr("ragscope.llm.openai_compat.post_json", fake_post)
    OpenAICompatClient(LLMConfig(backend=backend, model="Qwen/Qwen3.5-4B")).generate("hi")
    assert seen["payload"].get("chat_template_kwargs") == expected


def test_openai_compat_ignores_reasoning_field(monkeypatch):
    message = {"content": "Final answer.", "reasoning": "Thinking Process: ..."}
    data = {
        "choices": [{"message": message}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 9},
    }
    monkeypatch.setattr("ragscope.llm.openai_compat.post_json", lambda *a: data)
    res = OpenAICompatClient(LLMConfig(backend="ollama", model="qwen3.5:9b")).generate("hi")
    assert res.text == "Final answer."


@pytest.mark.parametrize(
    "data", [{}, {"choices": []}, {"choices": [{}]}, {"choices": [{"message": {}}]}]
)
def test_openai_compat_malformed_200_is_bad_response(monkeypatch, data):
    from ragscope.llm import LLMBadResponse

    monkeypatch.setattr("ragscope.llm.openai_compat.post_json", lambda *a: data)
    client = OpenAICompatClient(LLMConfig(backend="ollama", model="m1"))
    with pytest.raises(LLMBadResponse, match="m1"):
        client.generate("hi")


def test_cache_hit_returns_original_seconds_and_cached_flag(tmp_path):
    inner = FakeLLM(lambda prompt, system: f"ans:{prompt}", seconds=0.42)
    cached = CachedClient(inner, tmp_path)

    first = cached.generate("q1", system="sys")
    second = cached.generate("q1", system="sys")

    assert inner.calls == 1
    assert first.cached is False and first.seconds == pytest.approx(0.42)
    assert second.cached is True and second.seconds == pytest.approx(0.42)
    assert second.text == first.text == "ans:q1"


def test_cache_key_changes_with_prompt_model_and_params(tmp_path):
    a = FakeLLM(lambda p, s: f"a:{p}", model="m1", temperature=0.0, max_tokens=100, seed=42)
    b = FakeLLM(lambda p, s: f"b:{p}", model="m2", temperature=0.0, max_tokens=100, seed=42)
    c = FakeLLM(lambda p, s: f"c:{p}", model="m1", temperature=0.5, max_tokens=100, seed=42)
    d = FakeLLM(lambda p, s: f"d:{p}", model="m1", temperature=0.0, max_tokens=100, seed=7)

    ca, cb, cc, cd = (CachedClient(x, tmp_path) for x in (a, b, c, d))
    assert ca.generate("p1").text == "a:p1"
    assert ca.generate("p2").text == "a:p2"
    assert ca.generate("p1", system="s").text == "a:p1"
    assert cb.generate("p1").text == "b:p1"
    assert cc.generate("p1").text == "c:p1"
    assert cd.generate("p1").text == "d:p1"
    assert (a.calls, b.calls, c.calls, d.calls) == (3, 1, 1, 1)


def test_cache_key_changes_with_max_tokens_and_backend(tmp_path):
    a = FakeLLM(lambda p, s: f"a:{p}", max_tokens=100)
    b = FakeLLM(lambda p, s: f"b:{p}", max_tokens=200)
    c = FakeLLM(lambda p, s: f"c:{p}", max_tokens=100)
    c.backend = "other"

    ca, cb, cc = (CachedClient(x, tmp_path) for x in (a, b, c))
    assert ca.generate("p").text == "a:p"
    assert cb.generate("p").text == "b:p"
    assert cc.generate("p").text == "c:p"
    assert (a.calls, b.calls, c.calls) == (1, 1, 1)


def test_backend_down_names_url(monkeypatch):
    def fake_post(url, payload, headers, timeout):
        raise LLMUnavailable(url)

    monkeypatch.setattr("ragscope.llm.openai_compat.post_json", fake_post)
    cfg = LLMConfig(backend="vllm", model="m", base_url="http://localhost:8000/v1")
    with pytest.raises(LLMUnavailable, match=r"http://localhost:8000/v1/chat/completions"):
        OpenAICompatClient(cfg).generate("hi")


def test_post_json_maps_urlerror_to_unavailable(monkeypatch):
    def boom(req, timeout):
        raise urllib.error.URLError("refused")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    with pytest.raises(LLMUnavailable, match="http://x.test/v1") as info:
        post_json("http://x.test/v1", {"a": 1}, {}, 1.0)
    assert info.value.url == "http://x.test/v1"


def test_post_json_maps_httperror_to_llmhttperror(monkeypatch):
    def boom(req, timeout):
        raise urllib.error.HTTPError(
            "http://x.test/v1", 503, "Service Unavailable", {}, io.BytesIO(b"overloaded")
        )

    monkeypatch.setattr("urllib.request.urlopen", boom)
    with pytest.raises(LLMHTTPError) as info:
        post_json("http://x.test/v1", {"a": 1}, {}, 1.0)
    assert info.value.status == 503
    assert info.value.body == "overloaded"
    assert info.value.url == "http://x.test/v1"


def test_http_error_carries_status_and_url():
    err = LLMHTTPError(503, "overloaded", "http://localhost:8000/v1/chat/completions")
    assert err.status == 503 and "http://localhost:8000/v1/chat/completions" in str(err)


def test_rerun_continues_from_cache(tmp_path):
    attempt = {"n": 0}

    def flaky(prompt, system):
        attempt["n"] += 1
        if attempt["n"] == 3:
            raise LLMUnavailable("http://localhost:11434/v1/chat/completions")
        return f"ok:{prompt}"

    inner1 = FakeLLM(flaky)
    c1 = CachedClient(inner1, tmp_path)
    prompts = ["p1", "p2", "p3", "p4", "p5"]
    for p in prompts[:2]:
        assert c1.generate(p).text == f"ok:{p}"
    with pytest.raises(LLMUnavailable):
        c1.generate(prompts[2])

    inner2 = FakeLLM(lambda prompt, system: f"ok:{prompt}")
    c2 = CachedClient(inner2, tmp_path)
    results = [c2.generate(p) for p in prompts]

    assert inner2.calls == 3
    assert [r.cached for r in results] == [True, True, False, False, False]
    assert [r.text for r in results] == [f"ok:{p}" for p in prompts]


def test_llm_config_rejects_unknown_key(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("backend: ollama\nmodel: qwen3:4b\ntypo_key: 1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_llm_config(bad)


def test_make_client_wraps_cache_when_dir_given(tmp_path):
    cfg = LLMConfig(backend="ollama", model="qwen3:4b")
    assert isinstance(make_client(cfg, None), OpenAICompatClient)
    assert isinstance(make_client(cfg, tmp_path), CachedClient)


def test_openai_compat_empty_content_is_bad_response(monkeypatch):
    from ragscope.llm import LLMBadResponse

    # Thinking left on: the reasoning used every token and content came back empty.
    data = {"choices": [{"message": {"content": ""}, "finish_reason": "length"}], "usage": {}}
    monkeypatch.setattr("ragscope.llm.openai_compat.post_json", lambda *a: data)
    client = OpenAICompatClient(LLMConfig(backend="ollama", model="m1"))
    with pytest.raises(LLMBadResponse, match="length"):
        client.generate("hi")


def test_default_urls_keep_vllm_off_the_api_port():
    # `ragscope serve` listens on 8000, so vLLM's default must be another port.
    assert LLMConfig(backend="vllm", model="m").base_url == "http://127.0.0.1:8001/v1"
    assert LLMConfig(backend="ollama", model="m").base_url == "http://127.0.0.1:11434/v1"


def test_repeat_changes_key_none_keeps_old(tmp_path):
    import hashlib
    import json

    inner = FakeLLM(lambda p, s: f"ans:{p}", model="m1", temperature=0.0, max_tokens=100, seed=42)

    def files():
        return sorted((tmp_path / "llm").rglob("*.json"))

    CachedClient(inner, tmp_path, repeat=1).generate("p")
    CachedClient(inner, tmp_path, repeat=2).generate("p")
    assert len(files()) == 2 and inner.calls == 2
    CachedClient(inner, tmp_path, repeat=1).generate("p")  # same repeat resumes
    assert inner.calls == 2

    # pre-M4 key, computed by hand for a fixed request: repeat=None must reproduce it.
    raw = json.dumps(
        {
            "backend": "fake",
            "model": "m1",
            "prompt": "p",
            "system": None,
            "temperature": 0.0,
            "max_tokens": 100,
            "seed": 42,
        },
        sort_keys=True,
    )
    old_key = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    assert CachedClient(inner, tmp_path)._key("p", None) == old_key
    assert CachedClient(inner, tmp_path, repeat=1)._key("p", None) != old_key


def test_repeat_key_includes_workers(tmp_path):
    inner = FakeLLM(lambda p, s: f"ans:{p}", model="m1")
    CachedClient(inner, tmp_path, repeat=1, workers=1).generate("p")
    CachedClient(inner, tmp_path, repeat=1, workers=4).generate("p")
    assert len(list((tmp_path / "llm").rglob("*.json"))) == 2 and inner.calls == 2
    CachedClient(inner, tmp_path, repeat=1, workers=4).generate("p")  # same pair resumes
    assert inner.calls == 2
    # workers only salts repeat keys: the pre-M4 key ignores it
    assert CachedClient(inner, tmp_path, workers=4)._key("p", None) == CachedClient(
        inner, tmp_path
    )._key("p", None)


def test_make_client_passes_workers(tmp_path):
    client = make_client(LLMConfig(backend="ollama", model="m"), tmp_path, repeat=2, workers=8)
    assert client.repeat == 2 and client.workers == 8


def test_cache_tmp_suffix_has_thread_id(tmp_path, monkeypatch):
    import os
    import threading

    seen = []
    real_replace = os.replace

    def spy(src, dst):
        seen.append(Path(src).name)
        real_replace(src, dst)

    monkeypatch.setattr("ragscope.llm.cache.os.replace", spy)
    CachedClient(FakeLLM(lambda p, s: "a", model="m1"), tmp_path).generate("p")
    assert seen[0].endswith(f".tmp.{os.getpid()}.{threading.get_ident()}")


def test_paid_key_has_own_budget_file(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k1")
    monkeypatch.setenv("GEMINI_PAID_API_KEY", "k2")
    free = make_client(LLMConfig(backend="gemini", model="gm"), tmp_path)
    paid = make_client(
        LLMConfig(backend="gemini", model="gm", api_key_env="GEMINI_PAID_API_KEY"),
        tmp_path,
        repeat=3,
    )
    base = tmp_path / "llm" / "budget"
    assert free.inner.budget_file == base / "gm.json"
    assert paid.inner.budget_file == base / "gm__GEMINI_PAID_API_KEY.json"
    assert paid.repeat == 3 and free.repeat is None


def test_cache_write_race_keeps_the_reply(tmp_path, monkeypatch):
    """On Windows os.replace fails while another writer holds the same entry; the reply is paid
    for, so it must still be returned."""

    def busy(src, dst):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr("ragscope.llm.cache.os.replace", busy)
    client = CachedClient(FakeLLM(lambda p, s: "reply"), tmp_path)
    assert client.generate("q").text == "reply"
    assert not list(tmp_path.rglob("*.tmp.*"))


def test_truncated_body_is_unavailable(monkeypatch):
    import http.client

    from ragscope.llm import http as llm_http

    class Cut:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            raise http.client.IncompleteRead(b"{", 10)

    monkeypatch.setattr(llm_http.urllib.request, "urlopen", lambda *a, **k: Cut())
    with pytest.raises(LLMUnavailable):
        llm_http.get_json("http://x", 1.0)


class _Reply:
    """What urlopen returns: `read` gives the bytes or raises."""

    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        if isinstance(self.body, Exception):
            raise self.body
        return self.body


@pytest.mark.parametrize("body", [b"<html>starting</html>", b"", b"\xff\xfe"])
def test_reply_that_is_not_json_is_unavailable(monkeypatch, body):
    monkeypatch.setattr("ragscope.llm.http.urllib.request.urlopen", lambda *a, **k: _Reply(body))
    with pytest.raises(LLMUnavailable, match="http://x.test/v1: the reply is not JSON"):
        post_json("http://x.test/v1", {}, {}, 1.0)


def test_only_a_timeout_after_sending_is_an_llm_timeout(monkeypatch):
    def connect_timeout(*a, **k):
        raise urllib.error.URLError(TimeoutError("timed out"))

    late = _Reply(TimeoutError("timed out"))
    monkeypatch.setattr("ragscope.llm.http.urllib.request.urlopen", lambda *a, **k: late)
    with pytest.raises(LLMTimeout):
        post_json("http://x.test/v1", {}, {}, 1.0)
    monkeypatch.setattr("ragscope.llm.http.urllib.request.urlopen", connect_timeout)
    with pytest.raises(LLMUnavailable) as info:
        post_json("http://x.test/v1", {}, {}, 1.0)
    assert not isinstance(info.value, LLMTimeout)
