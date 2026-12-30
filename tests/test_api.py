"""The FastAPI app on the fixture with a BM25-only pipeline (CPU, no Qdrant, no downloads)."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ragscope import __version__
from ragscope.api.app import create_app
from ragscope.config import LLMConfig, PipelineConfig, RerankConfig, RetrievalConfig
from ragscope.data.dataset import load_beir_dir
from ragscope.generate.answer import ABSTAIN_PHRASE, SYSTEMS
from ragscope.llm import FakeLLM, LLMUnavailable
from ragscope.pipeline import Pipeline
from ragscope.rerank.cross_encoder import merge_reranked
from ragscope.service import SearchService, cut_authors

FIXTURE = Path(__file__).parent / "fixtures" / "tiny"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    cfg = PipelineConfig(
        name="api", dataset=str(FIXTURE), cache_dir=tmp_path_factory.mktemp("cache"), k=10
    )
    return TestClient(create_app(Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny")), cfg))


def test_search_default(client):
    r = client.post("/search", json={"query": "reciprocal rank fusion"})
    assert r.status_code == 200
    body = r.json()
    assert body["results"][0]["doc_id"] == "d07" and body["results"][0]["rank"] == 1
    assert len(body["results"]) <= 10 and "bm25" in body["trace"]["stages"]
    assert body["settings"]["retriever"] == "bm25" and "total" in body["timings_ms"]


def test_search_result_fields(client):
    body = client.post("/search", json={"query": "reciprocal rank fusion", "k": 2}).json()
    first = body["results"][0]
    assert len(body["results"]) == 2 and isinstance(first["score"], float)
    assert first["title"] and first["abstract"]
    # The BEIR fixture has no metadata: those fields are null.
    assert [first[f] for f in ("authors", "date", "categories", "url")] == [None] * 4
    assert body["trace"]["stages"]["bm25"][0] == {
        "rank": 1,
        "doc_id": "d07",
        "score": first["score"],
    }
    assert body["trace"]["rerank_moves"] == [] and body["settings"]["k"] == 2


def test_metadata_from_pipeline_meta(tmp_path):
    cfg = PipelineConfig(name="api", dataset=str(FIXTURE), cache_dir=tmp_path, k=10)
    ds = load_beir_dir(FIXTURE, name="tiny")
    ds.meta = {
        i: {"authors": "A. B", "date": "2026-01-02", "categories": ["cs.IR"], "url": f"u/{i}"}
        for i in ds.docs
    }
    client = TestClient(create_app(Pipeline(cfg, ds), cfg))
    first = client.post("/search", json={"query": "reciprocal rank fusion"}).json()["results"][0]
    assert first["authors"] == "A. B" and first["date"] == "2026-01-02"
    assert first["categories"] == ["cs.IR"] and first["url"] == "u/d07"


def dated_client(tmp_path) -> TestClient:
    """Papers d01, d02, ... of January 2026; every second one is cs.CL, the others cs.IR."""
    cfg = PipelineConfig(name="api", dataset=str(FIXTURE), cache_dir=tmp_path, k=10)
    ds = load_beir_dir(FIXTURE, name="tiny")
    ds.meta = {
        d: {"date": f"2026-01-{n:02}", "categories": ["cs.CL" if n % 2 else "cs.IR", "cs.AI"]}
        for n, d in enumerate(ds.docs, start=1)
    }
    return TestClient(create_app(Pipeline(cfg, ds), cfg))


def test_filters_limit_the_search(tmp_path):
    c = dated_client(tmp_path)
    ask = {"query": "retrieval ranking search documents"}

    def found(**filters) -> list[dict]:
        r = c.post("/search", json=ask | filters)
        assert r.status_code == 200, r.text
        return r.json()["results"]

    everything = found()
    assert {"cs.CL", "cs.IR"} <= {p["categories"][0] for p in everything}
    only = found(categories=["cs.CL"])
    assert only and {p["categories"][0] for p in only} == {"cs.CL"}
    in_both = [p["doc_id"] for p in everything if p["categories"][0] == "cs.CL"]
    assert [p["doc_id"] for p in only][: len(in_both)] == in_both  # the same order, then more
    days = {p["date"] for p in found(date_from="2026-01-03", date_to="2026-01-05")}
    assert days and days <= {"2026-01-03", "2026-01-04", "2026-01-05"}
    filters = c.get("/config").json()["filters"]
    assert filters["categories"][0][0] == "cs.AI" and filters["date_min"] == "2026-01-01"


def test_filters_that_cannot_work_are_a_422(tmp_path, client):
    c = dated_client(tmp_path)
    for body in ({"categories": ["cs.XX"]}, {"date_from": "2027-01-01"}):
        r = c.post("/search", json={"query": "ranking"} | body)
        assert r.status_code == 422 and "No paper matches" in r.json()["detail"]["message"]
    assert c.post("/search", json={"query": "x", "date_from": "soon"}).status_code == 422
    turned = {"query": "x", "date_from": "2026-01-05", "date_to": "2026-01-02"}
    assert "date_from is after date_to" in c.post("/search", json=turned).text
    r = c.post("/ask", json={"query": "ranking", "agent": True, "categories": ["cs.CL"]})
    assert r.status_code == 422 and "filter" in r.json()["detail"]["message"]
    # The BEIR fixture has no dates and categories.
    assert client.get("/config").json()["filters"] is None
    r = client.post("/search", json={"query": "ranking", "categories": ["cs.CL"]})
    assert r.status_code == 422 and "no dates" in r.json()["detail"]["message"]


def test_web_page_is_served_and_config_says_if_the_gate_is_on(client):
    page = client.get("/")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert 'id="form"' in page.text
    assert client.get("/config").json()["gate"] is False


def test_k_limit(client):
    assert client.post("/search", json={"query": "x", "k": 101}).status_code == 422


def test_blank_query(client):
    assert client.post("/search", json={"query": "   "}).status_code == 422


def test_query_too_long(client):
    assert client.post("/search", json={"query": "a" * 1001}).status_code == 422


JSON = {"content-type": "application/json"}


@pytest.mark.parametrize("path", ["/search", "/ask"])
def test_oversized_body_is_refused_before_it_is_parsed(client, path):
    body = b'{"query": [' + b"[]," * 10_000 + b"[]]}"
    chunks = (body[i : i + 1000] for i in range(0, len(body), 1000))  # no Content-Length
    for content in (body, chunks):
        r = client.post(path, content=content, headers=JSON)
        assert r.status_code == 413 and "too large" in r.json()["detail"]["message"]


def test_declared_length_is_refused_without_reading_the_body():
    import asyncio

    from ragscope.api.body import BodyLimit

    sent = []

    async def never(*args):
        raise AssertionError("must not be called")

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "headers": [(b"content-length", b"99999999")]}
    asyncio.run(BodyLimit(never)(scope, never, send))
    assert sent[0]["status"] == 413


def test_longest_allowed_query_fits_the_body_limit(client):
    emoji = b"\\ud83d\\ude00"  # one character, 12 bytes when escaped
    body = b'{"query": "' + emoji * 1000 + b'"}'
    assert client.post("/search", content=body, headers=JSON).status_code == 200


@pytest.mark.parametrize(
    ("body", "field"),
    [
        (b'{"query": "\\ud800"}', "query"),
        (b'{"query": "x", "dense_weight": NaN}', "dense_weight"),
        (b'{"query": "x", "\\ud800": 1}', None),
        (b'{"query": "x", "rrf_k": 10001}', "rrf_k"),
    ],
)
def test_invalid_values_are_a_422_without_the_input(client, body, field):
    r = client.post("/search", content=body, headers=JSON)
    assert r.status_code == 422
    (error,) = r.json()["detail"]
    assert set(error) == {"type", "loc", "msg"} and error["loc"] == ["body"] + [field] * bool(field)
    assert error["msg"]  # the page shows this


def test_unknown_field(client):
    assert client.post("/search", json={"query": "x", "top_k": 5}).status_code == 422


def test_search_rewrite_without_llm_422(client):
    r = client.post("/search", json={"query": "fusion", "rewrite": "hyde"})
    detail = r.json()["detail"]
    assert r.status_code == 422 and "rewrite" in detail["message"]
    assert detail["options"]["rewrite"] == ["none"]


def test_search_unknown_rewrite_mode_422(client):
    assert client.post("/search", json={"query": "x", "rewrite": "magic"}).status_code == 422


def test_unloaded_dense_model(client):
    r = client.post(
        "/search",
        json={"query": "fusion", "retriever": "dense", "dense_model": "BAAI/bge-base-en-v1.5"},
    )
    assert r.status_code == 422
    assert r.json()["detail"]["options"]["dense_model"] == []


def test_dense_without_model_rejected(client):
    r = client.post("/search", json={"query": "fusion", "retriever": "dense"})
    assert r.status_code == 422 and "needs dense_model" in r.json()["detail"]["message"]


def test_unloaded_dense_model_rejected_for_bm25(client):
    r = client.post("/search", json={"query": "fusion", "retriever": "bm25", "dense_model": "junk"})
    assert r.status_code == 422 and "junk" in r.json()["detail"]["message"]


def test_unloaded_reranker(client):
    r = client.post("/search", json={"query": "fusion", "rerank_model": "no/such-reranker"})
    assert r.status_code == 422 and "no/such-reranker" in r.json()["detail"]["message"]
    assert r.json()["detail"]["options"]["rerank_model"] == [None]


def test_stopword_query_empty_results(client):
    r = client.post("/search", json={"query": "the"})
    assert r.status_code == 200 and r.json()["results"] == []


def test_trace_depth_zero(client):
    r = client.post("/search", json={"query": "reciprocal rank fusion", "trace_depth": 0})
    assert r.status_code == 200
    assert r.json()["trace"]["stages"] == {} and r.json()["results"][0]["doc_id"] == "d07"


def test_health_and_config(client):
    health = client.get("/health").json()
    assert health == {
        "status": "ok",
        "n_docs": 30,
        "bm25": True,
        "dense_models": [],
        "rerank_models": [],
        "qdrant": None,
    }
    config = client.get("/config").json()
    assert config["options"]["rewrite"] == ["none"] and config["options"]["k_max"] == 100
    assert config["options"]["retriever"] == ["bm25"]
    assert config["options"]["rerank_model"] == [None]
    assert config["defaults"]["retriever"] == "bm25" and config["defaults"]["k"] == 10


def test_cut_authors():
    assert cut_authors(None) is None
    assert cut_authors("A. One, B. Two") == "A. One, B. Two"
    long = ", ".join(f"Author{i:05d}" for i in range(5000))  # 64,998 characters
    cut = cut_authors(long)
    assert cut.endswith(" et al.") and len(cut) <= 300 + len(" et al.")
    assert cut.removesuffix(" et al.") == long[: long.rfind(", ", 0, 300)]
    assert not cut.removesuffix(" et al.").endswith(",")
    assert cut_authors("x" * 400) == "x" * 300 + " et al."  # no ", " before 300


# --- Settings that need a reranker or a dense model: stubs injected into a fresh pipeline. ---


class StubReranker:  # reverses the top_n
    def rerank(self, query, ranking, docs, top_n):
        top = list(ranking)[:top_n]
        return merge_reranked(ranking, top, [float(i) for i in range(len(top))])


class StubEncoder:
    def encode_queries(self, texts):
        return np.zeros((len(texts), 2))

    encode_passages = encode_queries  # hyde embeds the generated text as a passage


class StubIndex:
    def search(self, vector, k):
        return {}


def _stub_client(tmp_path, **defaults) -> TestClient:
    cfg = PipelineConfig(name="api", dataset=str(FIXTURE), cache_dir=tmp_path, k=10)
    pipeline = Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny"))
    pipeline.rerankers["stub"] = StubReranker()
    pipeline.encoders["stub"] = StubEncoder()
    pipeline.indexes["stub"] = StubIndex()
    return TestClient(create_app(pipeline, cfg.model_copy(update=defaults)))


def test_explicit_null_reranker_turns_reranking_off(tmp_path):
    client = _stub_client(tmp_path, rerank=RerankConfig(model="stub", top_n=3))
    query = {"query": "retrieval"}

    default = client.post("/search", json=query).json()  # omitted: the default reranker runs
    assert default["settings"]["rerank_model"] == "stub"
    assert "reranked" in default["trace"]["stages"] and default["trace"]["rerank_moves"]

    off = client.post("/search", json=query | {"rerank_model": None}).json()
    assert off["settings"]["rerank_model"] is None
    assert "reranked" not in off["trace"]["stages"] and off["trace"]["rerank_moves"] == []


def test_settings_dense_model_null_for_bm25(tmp_path):
    hybrid = RetrievalConfig(method="hybrid", dense_model="stub")
    client = _stub_client(tmp_path, retrieval=hybrid)
    assert client.post("/search", json={"query": "fusion"}).json()["settings"]["dense_model"] == (
        "stub"
    )
    for body in ({"retriever": "bm25"}, {"retriever": "bm25", "dense_model": "stub"}):
        r = client.post("/search", json={"query": "fusion"} | body)
        assert r.status_code == 200 and r.json()["settings"]["dense_model"] is None


# --- /ask and rewrite in /search: FakeLLM through client_factory, no network ---

OLLAMA = LLMConfig(backend="ollama", model="local-m")
GEMINI = LLMConfig(backend="gemini", model="flash-lite")
VARIANTS = "1. fusion of rankings\n2. rrf method\n3. merge ranked lists"


def llm_app(tmp_path, monkeypatch, reply, *, gemini_key=False, reachable=True, rewrite=OLLAMA):
    """An app with an Ollama + a Gemini generator, all clients FakeLLM, nothing real reachable."""
    monkeypatch.chdir(tmp_path)  # a real .env in the repo must not leak a Gemini key
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    if gemini_key:
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr("ragscope.api.app.backend_reachable", lambda base_url: reachable)
    cfg = PipelineConfig(name="api", dataset=str(FIXTURE), cache_dir=tmp_path, k=10)
    pipeline = Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny"))
    llms = {}

    def factory(llm_cfg):
        return llms.setdefault(llm_cfg.model, FakeLLM(reply, model=llm_cfg.model))

    app = create_app(
        pipeline,
        cfg,
        llm_configs={"ollama:local-m": OLLAMA, "gemini:flash-lite": GEMINI},
        rewrite_config=rewrite,
        client_factory=factory,
    )
    return TestClient(app), llms


def answer_reply(prompt, system):
    if "Question:" in prompt:
        return "RRF merges ranked lists [1]."
    return VARIANTS


def test_ask_returns_answer_with_citations(tmp_path, monkeypatch):
    c, _ = llm_app(tmp_path, monkeypatch, answer_reply)
    r = c.post("/ask", json={"query": "reciprocal rank fusion", "k_context": 3})
    assert r.status_code == 200
    body = r.json()
    top = body["results"][0]["doc_id"]
    assert body["answer"] == "RRF merges ranked lists [1]."
    assert body["citations"] == [
        {"n": 1, "doc_id": top, "title": body["results"][0]["title"], "url": None}
    ]
    assert len(body["results"]) == 3 and body["invalid_citations"] == []
    assert body["abstained"] is False and body["uncited"] is False
    assert {"bm25", "generation", "total"} <= set(body["timings_ms"])
    assert body["settings"]["generator"] == "ollama:local-m" and body["settings"]["k_context"] == 3


def test_ask_points_at_the_sentence_with_the_most_shared_words(tmp_path, monkeypatch):
    c, _ = llm_app(tmp_path, monkeypatch, answer_reply)  # a server without a dense model
    body = c.post("/ask", json={"query": "reciprocal rank fusion"}).json()
    [found] = body["evidence"]
    abstract = body["results"][0]["abstract"]
    assert "ranked lists" in abstract[found["start"] : found["end"]] and found["n"] == 1
    assert "evidence" in body["timings_ms"]


def test_ask_uses_each_backends_measured_prompt(tmp_path, monkeypatch):
    systems = []

    def reply(prompt, system):
        systems.append(system)
        return answer_reply(prompt, system)

    c, _ = llm_app(tmp_path, monkeypatch, reply, gemini_key=True)
    for generator in ("ollama:local-m", "gemini:flash-lite"):
        c.post("/ask", json={"query": "reciprocal rank fusion", "generator": generator})
    assert systems == [SYSTEMS["cite-check"], SYSTEMS["cite-rule"]]


def test_ask_unknown_generator_422_lists_options(tmp_path, monkeypatch):
    c, _ = llm_app(tmp_path, monkeypatch, answer_reply)
    r = c.post("/ask", json={"query": "fusion", "generator": "ollama:nope"})
    detail = r.json()["detail"]
    assert r.status_code == 422 and "ollama:nope" in detail["message"]
    assert detail["options"]["generator"] == ["ollama:local-m"]


def test_ask_gemini_hidden_without_key(tmp_path, monkeypatch):
    c, _ = llm_app(tmp_path, monkeypatch, answer_reply)
    assert c.get("/config").json()["options"]["generator"] == ["ollama:local-m"]
    r = c.post("/ask", json={"query": "fusion", "generator": "gemini:flash-lite"})
    assert r.status_code == 503  # configured, but down
    c, _ = llm_app(tmp_path, monkeypatch, answer_reply, gemini_key=True)
    assert "gemini:flash-lite" in c.get("/config").json()["options"]["generator"]


def test_ask_abstention_flag(tmp_path, monkeypatch):
    c, _ = llm_app(tmp_path, monkeypatch, lambda p, s: "Not enough evidence in the corpus.")
    body = c.post("/ask", json={"query": "fusion"}).json()
    assert body["abstained"] is True and body["uncited"] is False and body["citations"] == []


def test_ask_says_when_the_answer_was_cut(tmp_path, monkeypatch):
    c, _ = llm_app(tmp_path, monkeypatch, lambda p, s: "word " * 512)  # FakeLLM: a word, a token
    assert c.post("/ask", json={"query": "fusion"}).json()["truncated"] is True
    c, _ = llm_app(tmp_path, monkeypatch, answer_reply)
    assert c.post("/ask", json={"query": "fusion"}).json()["truncated"] is False


def test_ask_backend_down_503_not_500(tmp_path, monkeypatch):
    def down(prompt, system):
        raise LLMUnavailable("http://localhost:11434/v1", "refused")

    c, _ = llm_app(tmp_path, monkeypatch, down)
    r = c.post("/ask", json={"query": "fusion"})
    assert r.status_code == 503 and "localhost:11434" in r.json()["detail"]["message"]


def test_search_rewrite_backend_down_503(tmp_path, monkeypatch):
    def down(prompt, system):
        raise LLMUnavailable("http://localhost:11434/v1", "refused")

    c, _ = llm_app(tmp_path, monkeypatch, down)
    r = c.post("/search", json={"query": "fusion", "rewrite": "rewrite"})
    assert r.status_code == 503 and "rewrite" in r.json()["detail"]["message"]


def test_search_multi_query_trace_has_queries(tmp_path, monkeypatch):
    c, _ = llm_app(tmp_path, monkeypatch, answer_reply)
    body = c.post("/search", json={"query": "fusion", "rewrite": "multi_query"}).json()
    assert body["trace"]["queries"][0] == "fusion" and len(body["trace"]["queries"]) == 4
    assert "rewrite_fused" in body["trace"]["stages"] and "rewrite" in body["timings_ms"]
    assert body["settings"]["rewrite"] == "multi_query"


def test_config_lists_generators_and_rewrite_modes(tmp_path, monkeypatch):
    c, _ = llm_app(tmp_path, monkeypatch, answer_reply, gemini_key=True)
    options = c.get("/config").json()["options"]
    assert options["rewrite"] == ["none", "rewrite", "multi_query", "hyde"]
    assert options["generator"] == ["ollama:local-m", "gemini:flash-lite"]
    c, _ = llm_app(tmp_path, monkeypatch, answer_reply, reachable=False)
    assert c.get("/config").json()["options"]["generator"] == []


def test_probe_with_non_json_body_is_unreachable_not_500(tmp_path, monkeypatch):
    c, _ = llm_app(tmp_path, monkeypatch, answer_reply)

    def bad_json(url, timeout):
        raise ValueError("Expecting value")

    monkeypatch.undo()  # drop llm_app's patches; set up the ones this test needs
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("ragscope.api.app.get_json", bad_json)
    assert c.get("/config").json()["options"]["generator"] == []
    r = c.post("/ask", json={"query": "fusion", "generator": "ollama:local-m"})
    assert r.status_code == 503  # configured, but down


def test_ask_and_search_hold_run_lock(tmp_path, monkeypatch):
    from ragscope.service import RUN_LOCK

    seen = []

    def reply(prompt, system):
        seen.append(RUN_LOCK.locked())
        return answer_reply(prompt, system)

    c, _ = llm_app(tmp_path, monkeypatch, reply)
    assert c.post("/ask", json={"query": "fusion", "rewrite": "rewrite"}).status_code == 200
    assert seen == [True, True] and not RUN_LOCK.locked()


def test_ask_context_when_k_below_k_context(tmp_path, monkeypatch):
    c, _ = llm_app(tmp_path, monkeypatch, answer_reply)
    body = c.post("/ask", json={"query": "reciprocal rank fusion", "k": 1, "k_context": 3}).json()
    assert len(body["results"]) == 3 and body["settings"]["k"] == 1


# --- Evidence gate in /ask: hybrid pipeline with a stub encoder/index and a stub scorer. ---


class GateIndex:
    def search(self, vector, k):
        return {"d07": 0.9, "d01": 0.5}


def gate_app(
    tmp_path,
    monkeypatch,
    *,
    threshold,
    gate_config=True,
    scorer_calls=None,
    signal="rerank_top",
    k_context=5,
    run_calls=None,
    gate_dataset="tiny",
):
    from ragscope.gate.gate import GateConfig, retrieval_fields

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("ragscope.api.app.backend_reachable", lambda base_url: True)
    retrieval = RetrievalConfig(
        method="hybrid", dense_model="stub", fusion="weighted", dense_weight=0.7
    )
    cfg = PipelineConfig(name="api", dataset=str(FIXTURE), cache_dir=tmp_path, k=10)
    pipeline = Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny"))
    cfg = cfg.model_copy(update={"retrieval": retrieval})  # the stub encoder is added below
    pipeline.encoders["stub"] = StubEncoder()
    pipeline.indexes["stub"] = GateIndex()
    if run_calls is not None:  # record (query, rewrite mode) of every pipeline.run
        real_run = pipeline.run

        def run(query, *args, **kwargs):
            rewrite = kwargs.get("rewrite")
            run_calls.append((query, rewrite.mode if rewrite else None))
            return real_run(query, *args, **kwargs)

        pipeline.run = run
    llms = {}

    def factory(llm_cfg):
        return llms.setdefault(llm_cfg.model, FakeLLM(answer_reply, model=llm_cfg.model))

    def scorer(question, doc_ids):
        if scorer_calls is not None:
            scorer_calls.append(doc_ids)
        return [0.5] * len(doc_ids)

    logistic = (
        {"weights": [1.0, 1.0, 1.0], "bias": 0.0, "mean": [0.0] * 3, "std": [1.0] * 3}
        if signal == "logistic"
        else {}
    )
    gate = (
        GateConfig(
            signal=signal,
            threshold=threshold,
            target_met=True,
            calib_sha256="x",
            k_context=k_context,
            dataset=gate_dataset,
            retrieval=retrieval_fields(retrieval),
            **logistic,
        )
        if gate_config
        else None
    )
    app = create_app(
        pipeline,
        cfg,
        llm_configs={"ollama:local-m": OLLAMA},
        rewrite_config=OLLAMA,
        client_factory=factory,
        gate_config=gate,
        gate_scorer=scorer if gate else None,
    )
    return TestClient(app), llms


def test_ask_gate_abstains_without_llm(tmp_path, monkeypatch):
    c, llms = gate_app(tmp_path, monkeypatch, threshold=9.0)
    body = c.post("/ask", json={"query": "reciprocal rank fusion", "gate": True}).json()
    assert body["abstained"] is True and body["abstain_reason"] == "gate"
    assert body["answer"] == "Not enough evidence in the corpus." and body["citations"] == []
    assert body["evidence_score"] == 0.5 and body["results"]
    assert body["gate"] == {
        "signal": "rerank_top",
        "threshold": 9.0,
        "passed": False,
        "calibrated": True,
    }
    assert "gate" in body["timings_ms"] and llms == {}  # no client was even built


def test_ask_gate_passes_calls_llm(tmp_path, monkeypatch):
    c, llms = gate_app(tmp_path, monkeypatch, threshold=0.1)
    body = c.post("/ask", json={"query": "reciprocal rank fusion", "gate": True}).json()
    assert body["gate"]["passed"] is True and body["abstain_reason"] is None
    assert body["answer"] == "RRF merges ranked lists [1]." and llms["local-m"].calls == 1


@pytest.mark.parametrize("agent", [False, True])
def test_ask_gate_with_no_paper_found_abstains(tmp_path, monkeypatch, agent):
    c, llms = gate_app(tmp_path, monkeypatch, threshold=0.1)
    # dense weight 0: only BM25 counts, and no paper shares a word with the question
    reply = c.post(
        "/ask", json={"query": "zzzz qqqq", "dense_weight": 0, "gate": True, "agent": agent}
    )
    assert reply.status_code == 200
    body = reply.json()
    assert body["abstained"] and body["abstain_reason"] == "no_papers" and body["results"] == []
    assert body["gate"] is None and llms == {}  # nothing to score; the agent cannot pass the gate


def test_ask_gate_scores_only_context_docs(tmp_path, monkeypatch):
    calls = []
    c, _ = gate_app(tmp_path, monkeypatch, threshold=0.1, scorer_calls=calls)
    body = c.post(
        "/ask", json={"query": "reciprocal rank fusion", "gate": True, "trace_depth": 3}
    ).json()
    assert calls == [[s["doc_id"] for s in body["results"]]] and len(calls[0]) == 5
    assert all(len(v) <= 3 for v in body["trace"]["stages"].values())  # requested depth kept


@pytest.mark.parametrize("extra", [{}, {"gate": False}, {"gate": None}])
def test_ask_gate_is_off_unless_asked_for(tmp_path, monkeypatch, extra):
    calls = []
    c, _ = gate_app(tmp_path, monkeypatch, threshold=9.0, scorer_calls=calls)
    body = c.post("/ask", json={"query": "reciprocal rank fusion"} | extra).json()
    assert body["evidence_score"] is None and body["gate"] is None and calls == []
    assert body["abstained"] is False and "gate" not in body["timings_ms"]


def test_ask_gate_with_rewrite_not_calibrated(tmp_path, monkeypatch):
    c, _ = gate_app(tmp_path, monkeypatch, threshold=0.1)
    body = c.post(
        "/ask", json={"query": "reciprocal rank fusion", "gate": True, "rewrite": "hyde"}
    ).json()
    assert body["gate"]["calibrated"] is False


def test_ask_gate_other_retrieval_not_calibrated(tmp_path, monkeypatch):
    c, _ = gate_app(tmp_path, monkeypatch, threshold=0.1)
    body = c.post(
        "/ask", json={"query": "reciprocal rank fusion", "gate": True, "fusion": "rrf"}
    ).json()
    assert body["gate"]["calibrated"] is False


def test_ask_gate_true_without_config_422(tmp_path, monkeypatch):
    c, _ = gate_app(tmp_path, monkeypatch, threshold=0.1, gate_config=False)
    r = c.post("/ask", json={"query": "fusion", "gate": True})
    assert r.status_code == 422 and "gate" in r.json()["detail"]["message"]
    body = c.post("/ask", json={"query": "fusion"}).json()  # omitted: no gate, M3 behaviour
    assert body["gate"] is None and body["evidence_score"] is None


def test_ask_gate_needs_hybrid(tmp_path, monkeypatch):
    c, _ = gate_app(tmp_path, monkeypatch, threshold=0.1)
    r = c.post("/ask", json={"query": "fusion", "retriever": "bm25", "gate": True})
    message = r.json()["detail"]["message"]
    assert r.status_code == 422 and "hybrid" in message and "'bm25'" in message


def test_ask_gate_with_multi_query_scores_the_original_query(tmp_path, monkeypatch):
    calls, runs = [], []
    c, _ = gate_app(tmp_path, monkeypatch, threshold=0.1, scorer_calls=calls, run_calls=runs)
    req = {"query": "reciprocal rank fusion", "gate": True, "rewrite": "multi_query"}
    r = c.post("/ask", json=req)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["gate"]["passed"] is True and body["gate"]["calibrated"] is False
    assert body["evidence_score"] == 0.5
    # sources and the answer come from the multi_query run; one extra plain run feeds the signals
    assert runs == [(req["query"], "multi_query"), (req["query"], None)]
    assert calls == [[s["doc_id"] for s in body["results"]]]
    assert "rewrite_fused" in body["trace"]["stages"]


def test_ask_total_includes_gate_time(tmp_path, monkeypatch):
    c, _ = gate_app(tmp_path, monkeypatch, threshold=9.0)
    t = c.post("/ask", json={"query": "reciprocal rank fusion", "gate": True}).json()["timings_ms"]
    stages = sum(v for s, v in t.items() if s != "total")
    assert t["gate"] > 0 and t["total"] == pytest.approx(stages, abs=0.01)


def test_ask_gate_rrf_k_not_calibrated(tmp_path, monkeypatch):
    c, _ = gate_app(tmp_path, monkeypatch, threshold=0.1)
    body = c.post("/ask", json={"query": "reciprocal rank fusion", "gate": True, "rrf_k": 7}).json()
    assert body["gate"]["calibrated"] is False


def test_ask_gate_uses_its_own_k_context(tmp_path, monkeypatch):
    c, _ = gate_app(tmp_path, monkeypatch, threshold=0.1, k_context=3)
    ask = {"query": "reciprocal rank fusion", "gate": True}
    assert c.post("/ask", json=ask | {"k_context": 3}).json()["gate"]["calibrated"] is True
    assert c.post("/ask", json=ask | {"k_context": 5}).json()["gate"]["calibrated"] is False


@pytest.mark.parametrize("signal", ["margin", "agreement"])
def test_ask_gate_skips_scorer_when_signal_needs_none(tmp_path, monkeypatch, signal):
    calls = []
    c, _ = gate_app(tmp_path, monkeypatch, threshold=-1.0, scorer_calls=calls, signal=signal)
    body = c.post("/ask", json={"query": "reciprocal rank fusion", "gate": True}).json()
    assert calls == [] and body["gate"]["signal"] == signal and body["gate"]["passed"] is True
    assert body["evidence_score"] is not None


def test_ask_logistic_gate_calls_scorer(tmp_path, monkeypatch):
    calls = []
    c, _ = gate_app(tmp_path, monkeypatch, threshold=0.0, scorer_calls=calls, signal="logistic")
    body = c.post("/ask", json={"query": "reciprocal rank fusion", "gate": True}).json()
    assert len(calls) == 1 and 0.0 < body["evidence_score"] < 1.0


def test_ask_gate_abstention_needs_no_generator(tmp_path, monkeypatch):
    c, _ = gate_app(tmp_path, monkeypatch, threshold=9.0)
    monkeypatch.setattr("ragscope.api.app.backend_reachable", lambda base_url: False)
    body = c.post("/ask", json={"query": "reciprocal rank fusion", "gate": True}).json()
    assert body["abstain_reason"] == "gate"


def test_ask_model_abstention_reason(tmp_path, monkeypatch):
    c, _ = llm_app(tmp_path, monkeypatch, lambda p, s: "Not enough evidence in the corpus.")
    body = c.post("/ask", json={"query": "fusion"}).json()
    assert body["abstain_reason"] == "model" and body["gate"] is None


def test_ask_gate_other_k_context_not_calibrated(tmp_path, monkeypatch):
    c, _ = gate_app(tmp_path, monkeypatch, threshold=0.1)
    body = c.post(
        "/ask", json={"query": "reciprocal rank fusion", "gate": True, "k_context": 3}
    ).json()
    assert body["gate"]["calibrated"] is False


def test_ask_gate_true_without_scorer_422(tmp_path, monkeypatch):
    from ragscope.gate.gate import GateConfig

    cfg = PipelineConfig(name="api", dataset=str(FIXTURE), cache_dir=tmp_path, k=10)
    gate = GateConfig(signal="rerank_top", threshold=0.1, target_met=True, calib_sha256="x")
    app = create_app(Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny")), cfg, gate_config=gate)
    r = TestClient(app).post("/ask", json={"query": "fusion", "gate": True})
    assert r.status_code == 422 and "scorer" in r.json()["detail"]["message"]


def test_ask_gate_unknown_generator_rejected_before_retrieval(tmp_path, monkeypatch):
    calls = []
    c, _ = gate_app(tmp_path, monkeypatch, threshold=9.0, scorer_calls=calls)
    r = c.post("/ask", json={"query": "fusion", "generator": "ollama:nope"})
    assert r.status_code == 422 and "ollama:nope" in r.json()["detail"]["message"]
    assert calls == []


GEMINI_ONLY = LLMConfig(backend="gemini", model="remote-m")


def _remote_app(tmp_path, monkeypatch, reply):
    monkeypatch.setattr("ragscope.api.app._usable", lambda cfg: True)
    cfg = PipelineConfig(name="api", dataset=str(FIXTURE), cache_dir=tmp_path, k=10)
    app = create_app(
        Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny")),
        cfg,
        llm_configs={"gemini:remote-m": GEMINI_ONLY},
        rewrite_config=GEMINI_ONLY,
        client_factory=lambda c: FakeLLM(reply, model=c.model),
    )
    return TestClient(app)


def test_remote_llm_calls_do_not_hold_the_run_lock(tmp_path, monkeypatch):
    """A slow Gemini call must not block /search for everyone else."""
    from ragscope.service import RUN_LOCK

    seen = []

    def reply(prompt, system):
        seen.append(RUN_LOCK.locked())
        return answer_reply(prompt, system)

    c = _remote_app(tmp_path, monkeypatch, reply)
    assert c.post("/ask", json={"query": "fusion", "rewrite": "rewrite"}).status_code == 200
    assert seen == [False, False] and not RUN_LOCK.locked()


def test_llm_outage_is_a_503(tmp_path, monkeypatch):
    def down(prompt, system):
        raise LLMUnavailable("http://llm")

    r = _remote_app(tmp_path, monkeypatch, down).post("/ask", json={"query": "fusion"})
    assert r.status_code == 503 and "generation" in r.json()["detail"]["message"]


@pytest.mark.parametrize("path", ["/search", "/ask"])
def test_qdrant_outage_is_a_503(tmp_path, monkeypatch, path):
    from qdrant_client.http.exceptions import ResponseHandlingException

    c, _ = gate_app(tmp_path, monkeypatch, threshold=0.1)

    def down(self, vector, k):
        raise ResponseHandlingException(ConnectionError("refused"))

    monkeypatch.setattr(GateIndex, "search", down)
    r = c.post(path, json={"query": "reciprocal rank fusion"})
    assert r.status_code == 503 and "Qdrant" in r.json()["detail"]["message"]


def test_gate_from_another_corpus_is_not_calibrated(tmp_path, monkeypatch):
    c, _ = gate_app(tmp_path, monkeypatch, threshold=0.1, gate_dataset="arxiv")
    body = c.post("/ask", json={"query": "reciprocal rank fusion", "gate": True}).json()
    assert body["gate"]["calibrated"] is False


def test_health_is_503_when_qdrant_is_down(tmp_path, monkeypatch):
    c, _ = gate_app(tmp_path, monkeypatch, threshold=0.1)
    monkeypatch.setattr("ragscope.api.app.HEALTH_SECONDS", 0)

    class Client:
        def get_collections(self):
            raise ConnectionError("refused")

    monkeypatch.setattr(GateIndex, "client", Client(), raising=False)
    r = c.get("/health")
    assert r.status_code == 503 and r.json()["qdrant"] is False
    found = SimpleNamespace(collections=[SimpleNamespace(name="another")])
    monkeypatch.setattr(Client, "get_collections", lambda self: found)
    monkeypatch.setattr(GateIndex, "collection", "tiny__stub", raising=False)
    assert c.get("/health").status_code == 503  # Qdrant answers, but the collection is gone
    found.collections.append(SimpleNamespace(name="tiny__stub"))
    assert c.get("/health").status_code == 200


def test_a_hanging_qdrant_is_asked_once_not_by_every_health_call(tmp_path, monkeypatch):
    c, _ = gate_app(tmp_path, monkeypatch, threshold=0.1)
    calls, hang = [], threading.Event()

    class Client:
        def get_collections(self):
            calls.append(1)
            if len(calls) > 1:
                hang.wait(10)
            return SimpleNamespace(collections=[SimpleNamespace(name="tiny__stub")])

    monkeypatch.setattr(GateIndex, "client", Client(), raising=False)
    monkeypatch.setattr(GateIndex, "collection", "tiny__stub", raising=False)
    assert [c.get("/health").status_code for _ in range(3)] == [200] * 3 and len(calls) == 1
    monkeypatch.setattr("ragscope.api.app.HEALTH_SECONDS", 0)  # the result is old: ask again
    with ThreadPoolExecutor(1) as pool:
        slow = pool.submit(c.get, "/health")
        deadline = time.monotonic() + 5
        while len(calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(calls) == 2
        assert c.get("/health").status_code == 200 and len(calls) == 2  # did not wait
        hang.set()
        assert slow.result().status_code == 200


def test_measurements_are_served(client):
    body = client.get("/measurements").json()
    assert set(body["datasets"]) == {"scifact", "nfcorpus", "fiqa"} and body["runs"]


class AgentLLM(FakeLLM):
    """Abstains unless the fusion paper is among the sources; its agent searches for it."""

    def __init__(self, model):
        super().__init__(
            lambda p, s: "RRF merges lists [1]." if "[1] Reciprocal" in p else ABSTAIN_PHRASE, model
        )

    def chat(self, messages, tools):
        from ragscope.llm.base import ChatResult, ToolCall

        done = len(messages) > 2
        args = "{}" if done else '{"query": "reciprocal rank fusion", "mode": "bm25"}'
        return ChatResult("", [ToolCall("c", "finish" if done else "search", args)], 1, 1, 0.5)


def _agent_app(tmp_path, monkeypatch, generator=OLLAMA, scorer=True):
    monkeypatch.setattr("ragscope.api.app._usable", lambda cfg: True)
    cfg = PipelineConfig(name="api", dataset=str(FIXTURE), cache_dir=tmp_path, k=10)

    def score(text, doc_ids):
        return [float(d == "d07") for d in doc_ids]

    app = create_app(
        Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny")),
        cfg,
        llm_configs={"g": generator},
        client_factory=lambda c: AgentLLM(c.model),
        gate_scorer=score if scorer else None,
    )
    return TestClient(app)


def test_ask_agent_searches_again_after_an_abstention(tmp_path, monkeypatch):
    c = _agent_app(tmp_path, monkeypatch)
    ask = {"query": "cooking pasta quickly", "k_context": 2}
    plain = c.post("/ask", json=ask).json()
    assert plain["abstained"] is True and "agent" not in plain
    body = c.post("/ask", json=ask | {"agent": True}).json()
    assert body["abstained"] is False and body["citations"][0]["doc_id"] == "d07"
    assert body["results"][0]["doc_id"] == "d07" and body["results"][0]["rank"] == 1
    assert body["agent"]["stop"] == "finish" and body["agent"]["searches"] == 1
    assert [s["tool"] for s in body["agent"]["steps"]] == ["search", "finish"]
    t = body["timings_ms"]
    assert t["agent"] == 1000.0 and t["agent_search"] > 0
    stages = sum(v for s, v in t.items() if s != "total")
    assert t["total"] == pytest.approx(stages, abs=0.01)


@pytest.mark.parametrize("fails", ["first call", "second call", "second answer", "search"])
def test_ask_keeps_the_first_answer_when_the_agent_fails(tmp_path, monkeypatch, fails):
    from ragscope.service import Unavailable

    c = _agent_app(tmp_path, monkeypatch)
    ask = {"query": "cooking pasta quickly", "k_context": 2}
    first = c.post("/ask", json=ask).json()
    chat, generate, search = AgentLLM.chat, AgentLLM.generate, SearchService.search
    down = LLMUnavailable("http://llm")

    def failing_chat(self, messages, tools):
        if fails == "first call" or (fails == "second call" and len(messages) > 2):
            raise down
        return chat(self, messages, tools)

    def failing_generate(self, prompt, *, system=None):
        if fails == "second answer" and "[1] Reciprocal" in prompt:
            raise down
        return generate(self, prompt, system=system)

    def failing_search(self, query, *args, **kwargs):
        if fails == "search" and query == "reciprocal rank fusion":
            raise Unavailable("Qdrant does not answer")
        return search(self, query, *args, **kwargs)

    monkeypatch.setattr(AgentLLM, "chat", failing_chat)
    monkeypatch.setattr(AgentLLM, "generate", failing_generate)
    monkeypatch.setattr(SearchService, "search", failing_search)
    r = c.post("/ask", json=ask | {"agent": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == first["answer"] and body["results"] == first["results"]
    assert body["abstained"] is True and body["citations"] == []
    done = {"second call": ["search"], "second answer": ["search", "finish"]}.get(fails, [])
    agent = body["agent"]
    assert agent["used"] is True and agent["stop"] == "error" and agent["bad_calls"] == 0
    assert [s["tool"] for s in agent["steps"]] == done
    assert agent["searches"] == done.count("search")
    t = body["timings_ms"]
    assert t["agent"] > 0
    assert t["total"] == pytest.approx(sum(v for s, v in t.items() if s != "total"), abs=0.01)


def test_ask_agent_is_not_used_when_the_model_answers(tmp_path, monkeypatch):
    c = _agent_app(tmp_path, monkeypatch)
    body = c.post("/ask", json={"query": "reciprocal rank fusion", "agent": True}).json()
    assert body["abstained"] is False and body["agent"] == {"used": False}


def test_ask_agent_that_cannot_run_is_a_422(tmp_path, monkeypatch):
    c = _agent_app(tmp_path, monkeypatch, scorer=False)
    r = c.post("/ask", json={"query": "cooking pasta quickly", "agent": True})
    assert r.status_code == 422 and "cross-encoder" in r.json()["detail"]["message"]


def test_stored_examples_have_the_shape_the_page_needs(client):
    examples = client.get("/examples").json()
    assert examples and any(e["reply"]["abstained"] for e in examples)  # one shows a refusal
    for e in examples:
        assert e["question"] and {"answer", "results", "citations", "trace"} <= set(e["reply"])


def test_openapi_reports_package_version(client):
    assert client.get("/openapi.json").json()["info"]["version"] == __version__


def test_ask_gate_with_k_one_uses_true_margin(tmp_path, monkeypatch):
    c, _ = gate_app(tmp_path, monkeypatch, threshold=0.9, signal="margin")
    body = c.post(
        "/ask", json={"query": "reciprocal rank fusion", "k": 1, "k_context": 1, "gate": True}
    ).json()
    full = c.post(
        "/ask", json={"query": "reciprocal rank fusion", "k": 10, "k_context": 1, "gate": True}
    ).json()
    assert body["evidence_score"] == pytest.approx(full["evidence_score"])
    assert body["evidence_score"] < 1.0


def test_ask_gate_rejects_bm25_before_rewrite(tmp_path, monkeypatch):
    c, llms = gate_app(tmp_path, monkeypatch, threshold=0.1)
    r = c.post(
        "/ask",
        json={"query": "fusion", "retriever": "bm25", "rewrite": "rewrite", "gate": True},
    )
    assert r.status_code == 422 and "hybrid" in r.json()["detail"]["message"]
    assert llms == {}


def test_config_hides_agent_on_gemini_only_and_gate_on_bm25_only(tmp_path, monkeypatch):
    # Gemini-only server with a gate_scorer must not advertise agent: true.
    g_dir = tmp_path / "g"
    g_dir.mkdir()
    c_gem, _ = llm_app(g_dir, monkeypatch, answer_reply, gemini_key=True)
    monkeypatch.setattr("ragscope.api.app._usable", lambda cfg: cfg.backend == "gemini")
    cfg = PipelineConfig(name="api", dataset=str(FIXTURE), cache_dir=tmp_path / "g2", k=10)
    app_gem = create_app(
        Pipeline(cfg, load_beir_dir(FIXTURE, name="tiny")),
        cfg,
        llm_configs={"gemini:flash-lite": GEMINI},
        gate_scorer=lambda q, ds: [0.5] * len(ds),
    )
    assert TestClient(app_gem).get("/config").json()["agent"] is False

    # BM25-only server with a gate_config must not advertise gate: true.
    cfg_b = PipelineConfig(name="api", dataset=str(FIXTURE), cache_dir=tmp_path / "b", k=10)
    from ragscope.gate.gate import GateConfig

    app_b = create_app(
        Pipeline(cfg_b, load_beir_dir(FIXTURE, name="tiny")),
        cfg_b,
        gate_config=GateConfig(signal="margin", threshold=0.1, target_met=True, calib_sha256="x"),
    )
    assert TestClient(app_b).get("/config").json()["gate"] is False
    assert c_gem.get("/config").json()["agent"] is False
