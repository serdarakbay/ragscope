"""Limits of the public demo."""

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ragscope.api.app import create_app
from ragscope.api.limits import Limiter, LimitReached, LimitsConfig, load_limits, visitor_key
from ragscope.config import LLMConfig, PipelineConfig, load_config, load_llm_config
from ragscope.data.dataset import load_beir_dir
from ragscope.llm import FakeLLM, LLMHTTPError
from ragscope.pipeline import Pipeline
from ragscope.service import BadRequest

ROOT = Path(__file__).parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "tiny"


class Clock:
    now = 86400.0 * 100

    def __call__(self):
        return self.now


def test_each_visitor_has_a_daily_number_of_questions():
    clock = Clock()
    limiter = Limiter(LimitsConfig(ask_per_visitor_per_day=2), clock)
    limiter.count_ask("a")
    limiter.count_ask("a")
    with pytest.raises(LimitReached) as exc:
        limiter.count_ask("a")
    assert 0 < exc.value.retry_after <= 86401
    limiter.count_ask("b")  # someone else is not affected
    clock.now += 86400
    limiter.count_ask("a")


def test_all_visitors_together_have_a_daily_number():
    limiter = Limiter(LimitsConfig(ask_per_day=3), Clock())
    for v in "abc":
        limiter.count_ask(v)
    with pytest.raises(LimitReached, match="used up"):
        limiter.count_ask("d")


def test_searches_are_limited_per_minute():
    clock = Clock()
    limiter = Limiter(LimitsConfig(search_per_visitor_per_minute=2), clock)
    limiter.count_search("a")
    clock.now += 30
    limiter.count_search("a")
    with pytest.raises(LimitReached) as exc:
        limiter.count_search("a")
    assert exc.value.retry_after == 31
    clock.now += 31  # the first one is over a minute old
    limiter.count_search("a")


@pytest.mark.parametrize(
    ("proxies", "header", "visitor"),
    [
        (0, "6.6.6.6", "10.0.0.1"),  # nobody in front: the header is the visitor's own claim
        (1, "6.6.6.6, 1.2.3.4", "1.2.3.4"),  # a made-up first entry does not help
        (1, None, "10.0.0.1"),
        (2, "6.6.6.6, 1.2.3.4, 9.9.9.9", "1.2.3.4"),
    ],
)
def test_visitor_cannot_be_faked_through_the_header(proxies, header, visitor):
    limiter = Limiter(LimitsConfig(trusted_proxies=proxies))
    assert limiter.visitor(header, "10.0.0.1") == visitor


@pytest.mark.parametrize(
    ("address", "key"),
    [
        ("1.2.3.4", "1.2.3.4"),
        ("2001:db8:1:2::1", "2001:db8:1:2::/64"),
        ("2001:db8:1:2:ffff::9", "2001:db8:1:2::/64"),
        ("::1", "::/64"),
        ("::ffff:1.2.3.4", "1.2.3.4"),
        ("not an address", "not an address"),
    ],
)
def test_an_ipv6_visitor_is_a_whole_64(address, key):
    assert visitor_key(address) == key
    assert Limiter(LimitsConfig(trusted_proxies=1)).visitor(address, None) == key
    assert Limiter(LimitsConfig()).visitor(None, address) == key


def test_refused_visitors_are_not_stored():
    limiter = Limiter(LimitsConfig(ask_per_day=1), Clock())
    limiter.count_ask("a")
    for v in "bcd":
        with pytest.raises(LimitReached):
            limiter.count_ask(v)
    assert limiter._asks == {"a": 1}


@pytest.fixture
def demo(tmp_path, monkeypatch):
    return demo_client(tmp_path, monkeypatch)


def demo_client(tmp_path, monkeypatch, reply=lambda p, s: "Yes [1].", **limits):
    monkeypatch.setattr("ragscope.api.app._usable", lambda cfg: True)
    cfg = PipelineConfig(name="d", dataset=str(FIXTURE), cache_dir=tmp_path, k=10)
    llm = LLMConfig(backend="gemini", model="m")
    app = create_app(
        Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny")),
        cfg,
        llm_configs={"g": llm},
        rewrite_config=llm,
        client_factory=lambda c: FakeLLM(reply, model=c.model),
        limits=LimitsConfig(
            **{"ask_per_visitor_per_day": 1, "search_per_visitor_per_minute": 2, "max_k": 5}
            | limits
        ),
    )
    return TestClient(app)


def test_a_filter_without_papers_does_not_use_up_a_question(demo, monkeypatch):
    from ragscope.service import SearchService

    def no_paper(self, only):
        raise BadRequest("No paper matches the filter.")

    monkeypatch.setattr(SearchService, "check_filter", no_paper)
    nothing = {"query": "rank fusion", "categories": ["cs.XX"]}
    assert demo.post("/ask", json=nothing).status_code == 422
    assert demo.post("/ask", json={"query": "rank fusion"}).status_code == 200


def test_limits_reach_the_visitor_as_429(demo):
    ask = {"query": "rank fusion"}
    assert demo.post("/ask", json=ask).status_code == 200
    r = demo.post("/ask", json=ask)
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0
    assert "today" in r.json()["detail"]["message"]
    codes = [demo.post("/search", json=ask).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


@pytest.mark.parametrize("extra", [{"k": 6}, {"rewrite": "hyde"}, {"agent": True}, {"gate": True}])
def test_expensive_options_are_off_and_cost_no_question(demo, extra):
    r = demo.post("/ask", json={"query": "rank fusion"} | extra)
    assert r.status_code == 422 and "this server" in r.json()["detail"]["message"]
    assert demo.post("/ask", json={"query": "rank fusion"}).status_code == 200


def test_config_tells_the_page_what_is_off(demo):
    body = demo.get("/config").json()
    assert body["demo"] is True and body["options"]["rewrite"] == ["none"]
    assert body["gate"] is False and body["agent"] is False
    assert isinstance(demo.get("/examples").json(), list)


def test_demo_configs_load():
    assert load_limits(ROOT / "configs" / "demo" / "limits.yaml").trusted_proxies == 1
    llm = load_llm_config(ROOT / "configs" / "demo" / "generator.yaml")
    assert llm.timeout <= 30 and llm.budget_tokens
    cfg = load_config(ROOT / "configs" / "demo" / "serve.yaml")
    assert cfg.dataset == "arxiv" and cfg.retrieval.dense_model == "BAAI/bge-small-en-v1.5"


def test_a_second_forwarded_line_is_read(tmp_path, monkeypatch):
    c = demo_client(tmp_path, monkeypatch, trusted_proxies=1)
    codes = []
    for made_up in ("6.6.6.1", "6.6.6.2"):
        lines = [("x-forwarded-for", made_up), ("x-forwarded-for", "1.2.3.4")]
        codes.append(c.post("/ask", json={"query": "rank fusion"}, headers=lines).status_code)
    assert codes == [200, 429]


@pytest.mark.parametrize(
    "extra", [{"rerank_model": "nope"}, {"dense_model": "nope"}, {"generator": "nope"}]
)
def test_a_question_that_cannot_run_does_not_count(demo, extra):
    assert demo.post("/ask", json={"query": "rank fusion"} | extra).status_code == 422
    assert demo.post("/ask", json={"query": "rank fusion"}).status_code == 200


def test_no_generator_costs_no_question(demo, monkeypatch):
    monkeypatch.setattr("ragscope.api.app._usable", lambda cfg: False)
    assert demo.post("/ask", json={"query": "rank fusion"}).status_code == 422
    monkeypatch.setattr("ragscope.api.app._usable", lambda cfg: True)
    assert demo.post("/ask", json={"query": "rank fusion"}).status_code == 200


SECRET = "project_number:123"


@pytest.mark.parametrize("error", [LLMHTTPError(429, SECRET, "http://llm"), ValueError(SECRET)])
def test_upstream_details_go_to_the_log_only(tmp_path, monkeypatch, caplog, error):
    def down(prompt, system):
        raise error

    c = demo_client(tmp_path, monkeypatch, down)
    r = c.post("/ask", json={"query": "rank fusion"})
    assert r.status_code == 503 and "try again" in r.json()["detail"]["message"]
    assert SECRET not in r.text and "http://llm" not in r.text and SECRET in caplog.text
    assert c.post("/ask", json={"query": "rank fusion"}).status_code == 429  # it did count


def test_questions_at_once_are_limited_and_the_place_is_given_back(tmp_path, monkeypatch):
    started, go_on = threading.Event(), threading.Event()

    def slow(prompt, system):
        started.set()
        assert go_on.wait(10)
        raise ValueError("fails, and still gives its place back")

    c = demo_client(tmp_path, monkeypatch, slow, asks_at_once=1, ask_per_visitor_per_day=2)
    ask = {"query": "rank fusion"}
    with ThreadPoolExecutor() as pool:
        first = pool.submit(c.post, "/ask", json=ask)
        assert started.wait(10)
        r = c.post("/ask", json=ask)
        assert r.status_code == 429 and int(r.headers["retry-after"]) > 0
        assert "at once" in r.json()["detail"]["message"]
        assert c.post("/search", json=ask).status_code == 200  # search is not held up
        go_on.set()
        assert first.result().status_code == 503
    # The refused one used up no question: this is the second of two.
    assert c.post("/ask", json=ask).status_code == 503
    assert "today" in c.post("/ask", json=ask).json()["detail"]["message"]
