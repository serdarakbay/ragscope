"""The HTTP API: one preloaded `Pipeline` behind POST /search, GET /health and GET /config.

Each /search request may override the server's default settings (any field left out takes
the default, and so does null where it is allowed; only an explicit `"rerank_model": null` means
"no reranking"). The response
carries the ranking with display metadata, a trace of each stage's top docs, per-stage
milliseconds and the settings that were actually used.
POST /ask adds a cited answer from the top `k_context` results; /search and /ask can rewrite the
query first with the server's rewrite LLM. GET / is the web page. The searching itself lives in
`ragscope.service`; this module holds the requests, the LLM calls and the status codes.
With `gate: true`, /ask first scores the retrieval evidence and abstains without calling the LLM
when it is below the gate's threshold. Without a single paper found, it abstains the same way
(`abstain_reason` "no_papers").
The gate is off by default: as calibrated it refuses most answerable questions (DECISIONS, M4).
With `agent: true`, a model that abstains gets to search again (ragscope.agent) and answers from the
papers it found; the steps are in `agent`. This needs a local generator, for the tool calls.
If that second attempt fails, the first answer stands and `agent.stop` is "error".
`evidence` gives, for each citation in the answer, the sentence of the cited abstract with
the most shared words (generate/evidence.py): `at` is the bracket's position in the answer, `start`
and `end` are those of the sentence in the abstract, `score` is the share of words found.
With rewrite multi_query the signals come from one extra run of the original query (the
BM25 and dense stages are not traced per rewritten text).
`categories`, `date_from` and `date_to` limit the search to matching papers (retrieve/filters.py).
A 422 `detail` is FastAPI's validation list for a malformed body, and `{"message", "options"}`
for settings the server cannot run. A body over 16 KB is a 413 (ragscope.api.body).
"""

import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from datetime import date
from functools import partial
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from ragscope import __version__
from ragscope.agent import AgentConfig, AgentResult, run_agent
from ragscope.api.body import BodyLimit
from ragscope.api.limits import Limiter, LimitReached, LimitsConfig, NotInDemo
from ragscope.config import (
    LLMConfig,
    PipelineConfig,
    RerankConfig,
    RetrievalConfig,
)
from ragscope.gate.gate import GateConfig
from ragscope.gate.signals import K_AGREE
from ragscope.generate.answer import (
    ABSTAIN_PHRASE,
    GEMINI_VERSION,
    LOCAL_VERSION,
    Answer,
    answer_question,
)
from ragscope.generate.evidence import closest_sentences
from ragscope.llm import (
    BudgetExceeded,
    LLMBadResponse,
    LLMClient,
    LLMHTTPError,
    LLMUnavailable,
    QuotaExhausted,
    make_client,
    read_env_key,
)
from ragscope.llm.http import get_json
from ragscope.pipeline import Pipeline
from ragscope.retrieve.filters import PaperFilter
from ragscope.rewrite import REWRITE_MODES, rewrite_query
from ragscope.service import (
    RUN_LOCK,
    SCORER_SIGNALS,
    BadRequest,
    SearchService,
    Unavailable,
)

log = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"
K_MAX = 100
QUERY_MAX = 1000
HEALTH_SECONDS = 10.0  # one Qdrant check serves every /health call of this time
SERVE_RETRY_WAITS = (1.0, 2.0, 4.0)  # a person is waiting; batch runs retry for 15 minutes
NO_PAPERS = Answer(ABSTAIN_PHRASE, [], [], True, False, 0.0, False, "", "")  # no LLM call
LLM_DOWN = (LLMUnavailable, LLMHTTPError, LLMBadResponse, QuotaExhausted, BudgetExceeded)


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=QUERY_MAX)
    ]
    retriever: Literal["bm25", "dense", "hybrid"] | None = None
    dense_model: str | None = None
    fusion: Literal["rrf", "weighted"] | None = None
    rrf_k: int | None = Field(None, ge=1, le=10_000)
    dense_weight: float | None = Field(None, ge=0.0, le=1.0)
    rerank_model: str | None = None
    rerank_top_n: int | None = Field(None, ge=1, le=100)
    rewrite: str = "none"
    k: int | None = Field(None, ge=1, le=K_MAX)
    categories: list[Annotated[str, StringConstraints(max_length=30)]] = Field([], max_length=10)
    date_from: date | None = None
    date_to: date | None = None
    trace_depth: int = Field(20, ge=0, le=100)

    @field_validator("rewrite")
    @classmethod
    def _known_rewrite_mode(cls, value: str) -> str:
        if value not in REWRITE_MODES:
            raise ValueError(f"rewrite must be one of {list(REWRITE_MODES)}")
        return value

    @model_validator(mode="after")
    def _dates_in_order(self):
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from is after date_to")
        return self

    def paper_filter(self) -> PaperFilter | None:
        if not (self.categories or self.date_from or self.date_to):
            return None
        day = lambda d: d and d.isoformat()  # noqa: E731
        return PaperFilter(tuple(self.categories), day(self.date_from), day(self.date_to))


class AskRequest(SearchRequest):
    generator: str | None = None  # a name from /config options; None takes the first available
    k_context: int = Field(5, ge=1, le=10)
    gate: bool | None = None  # off unless true
    agent: bool | None = None  # off unless true: search again when the model abstains


def _given(**values) -> dict:
    """The fields the request set (null means: take the default)."""
    return {key: v for key, v in values.items() if v is not None}


def _settings(r: RetrievalConfig, rerank: RerankConfig, k: int, rewrite: str) -> dict:
    return {
        "retriever": r.method,
        "dense_model": r.dense_model if r.method != "bm25" else None,  # BM25 uses no model
        "fusion": r.fusion,
        "rrf_k": r.rrf_k,
        "dense_weight": r.dense_weight,
        "rerank_model": rerank.model,
        "rerank_top_n": rerank.top_n,
        "k": k,
        "rewrite": rewrite,
    }


def backend_reachable(base_url: str) -> bool:
    """True when a local LLM server answers GET {base_url}/models within 1 s."""
    try:
        get_json(f"{base_url.rstrip('/')}/models", timeout=1.0)
        return True
    except (LLMUnavailable, LLMHTTPError, ValueError):  # ValueError: a 200 that is not JSON
        return False


def _usable(cfg: LLMConfig) -> bool:
    """Gemini needs its key; a local backend needs to answer."""
    if cfg.backend == "gemini":
        return read_env_key(cfg.api_key_env) is not None
    return backend_reachable(cfg.base_url)


def _default_client_factory(defaults: PipelineConfig) -> Callable[[LLMConfig], LLMClient]:
    return partial(
        make_client,
        cache_dir=defaults.cache_dir,
        retry_waits=SERVE_RETRY_WAITS,
        retry_timeouts=False,
    )


def _llm_lock(cfg: LLMConfig) -> AbstractContextManager:
    """A local LLM shares the GPU with retrieval, so it takes the run lock. Gemini runs elsewhere:
    a slow call there must not hold up other requests."""
    return nullcontext() if cfg.backend == "gemini" else RUN_LOCK


def create_app(
    pipeline: Pipeline,
    defaults: PipelineConfig,
    *,
    llm_configs: dict[str, LLMConfig] | None = None,
    rewrite_config: LLMConfig | None = None,
    client_factory: Callable[[LLMConfig], LLMClient] | None = None,
    gate_config: GateConfig | None = None,
    gate_scorer: Callable[[str, list[str]], list[float]] | None = None,
    agent_config: AgentConfig | None = None,
    limits: LimitsConfig | None = None,
) -> FastAPI:
    """`llm_configs` maps generator names ("<backend>:<model>") to configs; `rewrite_config` is
    the LLM used for query rewriting. Clients are built on first use and kept.
    `gate_config` lets /ask requests turn the evidence gate on; `gate_scorer(question, doc_ids)`
    returns the cross-encoder score of each context doc; the agent uses it too.
    `limits` makes it a public demo server (api/limits.py)."""
    app = FastAPI(title="ragscope", version=__version__)
    app.add_middleware(BodyLimit)
    limiter = Limiter(limits) if limits else None
    service = SearchService(pipeline, defaults, gate_config, gate_scorer)
    filters = service.filter_options()
    llm_configs = llm_configs or {}
    client_factory = client_factory or _default_client_factory(defaults)
    clients: dict[str, LLMClient] = {}
    clients_lock = threading.Lock()
    bm25, dense = pipeline.bm25 is not None, bool(pipeline.encoders)
    fixed_options = {
        "retriever": [
            m for m, ok in (("bm25", bm25), ("dense", dense), ("hybrid", bm25 and dense)) if ok
        ],
        "dense_model": list(pipeline.encoders),
        "fusion": ["rrf", "weighted"],
        "rerank_model": [None, *pipeline.rerankers],
        "rewrite": list(REWRITE_MODES) if rewrite_config and not limits else ["none"],
        "k_max": limits.max_k if limits else K_MAX,
    }

    def available_generators() -> list[str]:
        # Checked on every call: a server can come up or go down while the API runs.
        return [name for name, cfg in llm_configs.items() if _usable(cfg)]

    def current_options() -> dict:
        return {**fixed_options, "generator": available_generators()}

    @app.exception_handler(RequestValidationError)
    def invalid_body(_: Request, exc: RequestValidationError) -> JSONResponse:
        """Without the rejected input: NaN or half a surrogate pair cannot be sent back as JSON."""
        detail = [{key: e[key] for key in ("type", "loc", "msg")} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.exception_handler(BadRequest)
    def bad_request(_: Request, exc: BadRequest) -> JSONResponse:
        detail = {"message": str(exc), "options": current_options()}
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.exception_handler(LimitReached)
    def limit_reached(_: Request, exc: LimitReached) -> JSONResponse:
        return JSONResponse(
            status_code=429,
            content={"detail": {"message": str(exc)}},
            headers={"Retry-After": str(exc.retry_after)},
        )

    def check_demo_options(req: SearchRequest) -> None:
        heavy = isinstance(req, AskRequest) and bool(req.agent or req.gate)
        try:
            limiter.check_options(req.k, req.rewrite, heavy)
        except NotInDemo as exc:
            raise BadRequest(str(exc)) from exc

    def visitor_of(request: Request) -> str:
        client = request.client.host if request.client else None
        # A proxy may add its own header line instead of extending the visitor's.
        forwarded = ",".join(request.headers.getlist("x-forwarded-for"))
        return limiter.visitor(forwarded, client)

    @app.exception_handler(Unavailable)
    def unavailable(_: Request, exc: Unavailable) -> JSONResponse:
        message = str(exc)
        if limiter:  # upstream errors name addresses and accounts: those are for the log only
            log.warning("%s", exc)
            message = "The server cannot answer right now. Please try again in a few minutes."
        return JSONResponse(status_code=503, content={"detail": {"message": message}})

    def client_for(name: str, cfg: LLMConfig) -> LLMClient:
        with clients_lock:
            if name not in clients:
                clients[name] = client_factory(cfg)
            return clients[name]

    def default_generator() -> str:
        # The first that answers: asking every backend costs a second for each one that is down.
        for name, cfg in llm_configs.items():
            if _usable(cfg):
                return name
        raise Unavailable("no generator is available")

    @contextmanager
    def llm_errors(what: str, cfg: LLMConfig) -> Iterator[None]:
        """Run one LLM step under the right lock and say which step failed."""
        try:
            with _llm_lock(cfg):
                yield
        except LLM_DOWN as exc:
            raise Unavailable(f"{what} failed: {exc}") from exc
        except ValueError as exc:
            error = Unavailable if limiter else BadRequest  # not something a visitor can fix
            raise error(f"{what} failed: {exc}") from exc

    def settings_of(req: SearchRequest) -> tuple[RetrievalConfig, RerankConfig]:
        rerank_fields = _given(top_n=req.rerank_top_n)
        if "rerank_model" in req.model_fields_set:  # an explicit null turns reranking off
            rerank_fields["model"] = req.rerank_model
        return service.settings(
            _given(
                method=req.retriever,
                dense_model=req.dense_model,
                fusion=req.fusion,
                rrf_k=req.rrf_k,
                dense_weight=req.dense_weight,
            ),
            rerank_fields,
        )

    def run_search(req: SearchRequest, min_k: int = 0, min_trace: int = 0):
        """Resolve the settings, rewrite the query if asked, search. Retrieves max(k, min_k)
        docs; the returned k is the requested one. Traces max(req.trace_depth, min_trace) docs per
        stage."""
        retrieval, rerank = settings_of(req)
        k = req.k if req.k is not None else defaults.k
        rewrite = None
        if req.rewrite != "none":
            if rewrite_config is None:
                raise BadRequest(f"rewrite {req.rewrite!r} needs a rewrite LLM; none is configured")
            with llm_errors("rewrite", rewrite_config):
                llm = client_for("rewrite", rewrite_config)
                rewrite = rewrite_query(llm, req.query, req.rewrite)
        depth = max(req.trace_depth, min_trace)
        only = req.paper_filter()
        res = service.search(req.query, retrieval, rerank, max(k, min_k), depth, rewrite, only)
        return res, retrieval, rerank, k

    def trace_of(res, rewrite: str, depth: int) -> dict:
        stages = {
            stage: [
                {"rank": i, "doc_id": doc_id, "score": float(score)}
                for i, (doc_id, score) in enumerate(ranking[:depth], start=1)
            ]
            for stage, ranking in res.stages.items()
        }
        trace = {"stages": stages, "rerank_moves": res.rerank_moves}
        if rewrite != "none":
            trace["queries"] = res.queries
        return trace

    @app.post("/search")
    def search(req: SearchRequest, request: Request) -> dict:
        if limiter:
            check_demo_options(req)
            limiter.count_search(visitor_of(request))
        res, retrieval, rerank, k = run_search(req)
        return {
            "results": service.documents(res.ranking),
            "trace": trace_of(res, req.rewrite, req.trace_depth),
            "timings_ms": {stage: round(s * 1000, 3) for stage, s in res.timings.items()},
            "settings": _settings(retrieval, rerank, k, req.rewrite),
        }

    def generate(name: str, question: str, sources: list[dict]) -> Answer:
        context = [
            {"doc_id": s["doc_id"], "title": s["title"], "text": s["abstract"]} for s in sources
        ]
        cfg = llm_configs[name]
        version = GEMINI_VERSION if cfg.backend == "gemini" else LOCAL_VERSION
        with llm_errors(f"generation with {name!r}", cfg):
            return answer_question(client_for(name, cfg), question, context, version)

    def search_again(
        name: str,
        question: str,
        first_ids: list[str],
        k_context: int,
        on_step: Callable[[dict], None],
    ) -> AgentResult:
        cfg = llm_configs[name]
        settings = (agent_config or AgentConfig()).model_copy(update={"k_context": k_context})
        return run_agent(
            service,
            service.score,
            client_for(name, cfg),
            question,
            first_ids,
            settings,
            llm_lock=lambda: _llm_lock(cfg),
            on_step=on_step,
        )

    @app.post("/ask")
    def ask(req: AskRequest, request: Request) -> dict:
        if limiter is None:
            check_ask(req)
            return run_ask(req)
        # A question that cannot run does not count; one that fails upstream does.
        check_demo_options(req)
        visitor = visitor_of(request)
        if req.paper_filter():  # checking it reads every paper
            limiter.count_search(visitor)
        check_ask(req)
        if req.generator is None:
            default_generator()
        with limiter.ask_slot():
            limiter.count_ask(visitor)
            return run_ask(req)

    def check_ask(req: AskRequest) -> None:
        """Raise BadRequest for what this server cannot run."""
        retrieval, _ = settings_of(req)
        if only := req.paper_filter():
            service.check_filter(only)
        if (req.gate or req.agent) and req.paper_filter():
            raise BadRequest("the gate and the agent cannot search with a filter")
        if req.gate:
            service.check_gate_ready()
            if retrieval.method != "hybrid":
                raise BadRequest(
                    "the gate needs hybrid retrieval (BM25 and dense stages); "
                    f"this request uses retriever {retrieval.method!r}"
                )
        if req.generator is not None and (
            req.generator not in llm_configs or not _usable(llm_configs[req.generator])
        ):
            error = Unavailable if req.generator in llm_configs else BadRequest
            raise error(f"generator {req.generator!r} is not available")
        if req.agent and gate_scorer is None:
            raise BadRequest("agent requested but the server has no cross-encoder")

    def run_ask(req: AskRequest) -> dict:
        res, retrieval, rerank, k = run_search(
            req,
            min_k=max(req.k_context, 2 if req.gate else 1),
            min_trace=K_AGREE if req.gate else 0,
        )
        sources = service.documents(res.ranking, req.k_context)
        timings = {stage: round(s * 1000, 3) for stage, s in res.timings.items()}
        gate = gate_out = None
        if req.gate and sources:  # no paper found: nothing to score, abstains below
            context_ids = [s["doc_id"] for s in sources]
            gate = service.run_gate(
                req.query, res, retrieval, rerank, context_ids, req.k_context, req.rewrite != "none"
            )
            timings["gate"] = round(gate.seconds * 1000, 3)
            timings["total"] = round(timings["total"] + timings["gate"], 3)
            gate_out = {
                "signal": gate_config.signal,
                "threshold": gate_config.threshold,
                "passed": gate.passed,
                "calibrated": gate.calibrated,
            }
        base = {
            "evidence_score": gate.score if gate else None,
            "gate": gate_out,
            "results": sources,
            "trace": trace_of(res, req.rewrite, req.trace_depth),
        }
        settings = _settings(retrieval, rerank, k, req.rewrite) | {"k_context": req.k_context}
        if gate is not None and not gate.passed:
            return {
                "answer": ABSTAIN_PHRASE,
                "citations": [],
                "evidence": [],
                "invalid_citations": [],
                "abstained": True,
                "abstain_reason": "gate",
                "uncited": False,
                "truncated": False,
                **base,
                "timings_ms": timings,
                "settings": settings | {"generator": None},
            }
        name = req.generator or default_generator()  # a gate abstention never needs one
        answer = generate(name, req.query, sources) if sources else NO_PAPERS
        timings["generation"] = round(answer.seconds * 1000, 3)
        # With the gate on, no paper is no evidence: like a closed gate, it stops the agent too.
        use_agent = req.agent and (bool(sources) or not req.gate)
        if use_agent:
            base["agent"] = {"used": answer.abstained}
        if use_agent and answer.abstained:
            steps: list[dict] = []
            started = time.perf_counter()
            try:
                if llm_configs[name].backend == "gemini":
                    raise BadRequest("the agent needs a local generator for tool calls")
                found = search_again(
                    name, req.query, list(res.ranking), req.k_context, steps.append
                )
                if found.context != [s["doc_id"] for s in sources]:
                    new_sources = [
                        service.document(n, d, res.ranking.get(d))
                        for n, d in enumerate(found.context, 1)
                    ]
                    answer = generate(name, req.query, new_sources)
                    base["results"] = sources = new_sources
                    timings["generation"] += round(answer.seconds * 1000, 3)
            except Exception as exc:  # whatever it was, the first answer stands
                log.warning("agent with %r failed: %s", name, exc, exc_info=True)
                base["agent"] |= {
                    "stop": "error",
                    "searches": sum(s["tool"] == "search" and not s.get("error") for s in steps),
                    "bad_calls": sum(bool(s.get("error")) for s in steps),
                    "steps": steps,
                }
                # The whole failed attempt: there is no result that splits it.
                timings["agent"] = round((time.perf_counter() - started) * 1000, 3)
            else:
                base["agent"] |= {
                    "stop": found.stop,
                    "searches": found.searches,
                    "bad_calls": found.bad_calls,
                    "steps": found.steps,
                }
                timings["agent"] = round(found.seconds * 1000, 3)
                timings["agent_search"] = round(found.tool_seconds * 1000, 3)
        by_id = {s["doc_id"]: (n, s) for n, s in enumerate(sources, start=1)}
        citations = [
            {
                "n": by_id[d][0],
                "doc_id": d,
                "title": by_id[d][1]["title"],
                "url": by_id[d][1]["url"],
            }
            for d in answer.cited_doc_ids
        ]
        evidence: list[dict] = []
        if citations and not answer.abstained:
            started = time.perf_counter()
            evidence = closest_sentences(answer.text, [s["abstract"] for s in sources])
            timings["evidence"] = round((time.perf_counter() - started) * 1000, 3)
        added = ("generation", "agent", "agent_search", "evidence")
        extra = sum(timings.get(s, 0.0) for s in added)
        timings["total"] = round(timings["total"] + extra, 3)
        return {
            "answer": answer.text,
            "citations": citations,
            "evidence": evidence,
            "invalid_citations": answer.invalid_citations,
            "abstained": answer.abstained,
            "abstain_reason": ("model" if sources else "no_papers") if answer.abstained else None,
            "uncited": answer.uncited,
            "truncated": answer.truncated,
            **base,
            "timings_ms": timings,
            "settings": settings | {"generator": name},
        }

    qdrant_lock = threading.Lock()
    last_check: list[tuple[float, bool]] = []  # when, and whether Qdrant answered

    def qdrant_answers() -> bool:
        """At most one check at a time and one per HEALTH_SECONDS; the others get the last result,
        so that many /health calls cannot take every worker thread while Qdrant hangs. A
        collection of this server that is gone counts as no answer."""
        fresh = last_check and time.monotonic() - last_check[0][0] < HEALTH_SECONDS
        if fresh or not qdrant_lock.acquire(blocking=not last_check):
            return last_check[0][1]
        try:
            if not (last_check and time.monotonic() - last_check[0][0] < HEALTH_SECONDS):
                try:
                    indexes = list(pipeline.indexes.values())
                    there = {c.name for c in indexes[0].client.get_collections().collections}
                    ok = all(index.collection in there for index in indexes)
                except Exception:  # any connection or HTTP error means Qdrant is not usable
                    ok = False
                last_check[:] = [(time.monotonic(), ok)]
            return last_check[0][1]
        finally:
            qdrant_lock.release()

    @app.get("/health")
    def health(response: Response) -> dict:
        # None: Qdrant is not used
        uses_qdrant = pipeline.indexes and pipeline.cfg.vector_store == "qdrant"
        qdrant = qdrant_answers() if uses_qdrant else None
        if qdrant is False:  # a container or load balancer reads the status code only
            response.status_code = 503
        return {
            "status": "ok"
            if qdrant is not False
            else "qdrant does not answer, or a collection is gone",
            "n_docs": len(pipeline.docs),
            "bm25": bm25,
            "dense_models": list(pipeline.encoders),
            "rerank_models": list(pipeline.rerankers),
            "qdrant": qdrant,
        }

    @app.get("/config")
    def config() -> dict:
        return {
            "defaults": _settings(defaults.retrieval, defaults.rerank, defaults.k, "none"),
            "options": current_options(),
            "gate": gate_config is not None
            and limits is None
            and bm25
            and dense
            and (gate_scorer is not None or gate_config.signal not in SCORER_SIGNALS),
            "agent": gate_scorer is not None
            and limits is None
            and any(c.backend != "gemini" for c in llm_configs.values()),
            "demo": limits is not None,
            "filters": filters,
        }

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:  # async: needs no worker thread
        return FileResponse(STATIC / "index.html")

    @app.get("/measurements", include_in_schema=False)
    def measurements() -> FileResponse:
        """Written by scripts/make_report.py from results/."""
        return FileResponse(STATIC / "measurements.json")

    @app.get("/examples", include_in_schema=False)
    def examples() -> Response:
        """Stored /ask replies (scripts/make_examples.py); an empty list before the first run."""
        path = STATIC / "examples.json"
        return FileResponse(path) if path.is_file() else JSONResponse([])

    return app
