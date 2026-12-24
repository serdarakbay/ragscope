"""Limits of the public demo."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ragscope.api.app import create_app
from ragscope.api.limits import Limiter, LimitReached, LimitsConfig, load_limits
from ragscope.config import LLMConfig, PipelineConfig, load_config
from ragscope.data.dataset import load_beir_dir
from ragscope.llm import FakeLLM
from ragscope.pipeline import Pipeline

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


@pytest.fixture
def demo(tmp_path, monkeypatch):
    monkeypatch.setattr("ragscope.api.app._usable", lambda cfg: True)
    cfg = PipelineConfig(name="d", dataset=str(FIXTURE), cache_dir=tmp_path, k=10)
    llm = LLMConfig(backend="gemini", model="m")
    app = create_app(
        Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny")),
        cfg,
        llm_configs={"g": llm},
        rewrite_config=llm,
        client_factory=lambda c: FakeLLM(lambda p, s: "Yes [1].", model=c.model),
        limits=LimitsConfig(ask_per_visitor_per_day=1, search_per_visitor_per_minute=2, max_k=5),
    )
    return TestClient(app)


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
    cfg = load_config(ROOT / "configs" / "demo" / "serve.yaml")
    assert cfg.dataset == "arxiv" and cfg.retrieval.dense_model == "BAAI/bge-small-en-v1.5"
