"""What a bad key, a cut reply and a full disk do to a question that may cost money."""

import http.server
import threading
from pathlib import Path

import pytest

import ragscope.llm.gemini as gemini
from ragscope.config import LLMConfig
from ragscope.env import read_env_key
from ragscope.llm import CachedClient, LLMResult, make_client

CFG = LLMConfig(backend="gemini", model="gemini-3.5-flash-lite", timeout=5)


def test_a_key_with_a_line_break_is_cleaned_or_refused_but_never_shown(monkeypatch, tmp_path):
    monkeypatch.setenv("SOME_KEY", "abc\r\n")
    assert read_env_key("SOME_KEY") == "abc"
    monkeypatch.setenv("GEMINI_API_KEY", "SEC\nRET")
    with pytest.raises(ValueError, match="GEMINI_API_KEY contains") as error:
        make_client(CFG, tmp_path)
    assert "SEC" not in str(error.value) and "RET" not in str(error.value)


@pytest.mark.parametrize("length", [500, 13])  # cut off, and whole but not JSON
def test_a_broken_reply_is_charged_and_not_asked_for_again(monkeypatch, length):
    asked = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            asked.append(1)
            self.send_response(200)
            self.send_header("Content-Length", str(length))
            self.end_headers()
            self.wfile.write(b'{"candidates"')

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(gemini, "_BASE_URL", f"http://127.0.0.1:{server.server_port}/x")
    client = gemini.GeminiClient(CFG, "k", retry_waits=(0, 0, 0), retry_timeouts=False)
    try:
        with pytest.raises(gemini.LLMTimeout):
            client.generate("q")
    finally:
        server.shutdown()
        server.server_close()
    assert len(asked) == 1 and client.tokens_used == CFG.max_tokens


def test_an_answer_is_returned_when_it_cannot_be_cached(monkeypatch, tmp_path):
    class Client:
        backend = model = "m"

        def generate(self, prompt, system=None):
            return LLMResult("paid", 1, 1, 0, "m", "m")

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "write_text", full)
    assert CachedClient(Client(), tmp_path).generate("q").text == "paid"
