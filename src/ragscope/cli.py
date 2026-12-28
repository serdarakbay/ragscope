"""Command-line entry point: `ragscope <command>`."""

from pathlib import Path

import typer

from ragscope import __version__
from ragscope.config import load_config

app = typer.Typer(help="ragscope: a RAG system that measures itself.", no_args_is_help=True)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"ragscope {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show the package version and exit.",
    ),
) -> None:
    pass


ConfigOption = typer.Option(..., "--config", "-c", help="Pipeline YAML config.")
SourceOption = typer.Option(Path("data/raw/archive.zip"), help="arxiv: Kaggle metadata zip.")
RewriteOption = typer.Option(None, help="Query rewrite mode: rewrite, multi_query or hyde.")
DEFAULT_GENERATOR_CONFIGS = [
    Path("configs/llm/ollama.yaml"),
    Path("configs/llm/vllm.yaml"),
    Path("configs/llm/gemini-flash-lite.yaml"),
]
ServeLLMConfigOption = typer.Option(
    Path("configs/llm/ollama.yaml"), help="LLM YAML config for query rewriting."
)
GeneratorConfigOption = typer.Option(
    DEFAULT_GENERATOR_CONFIGS, help="LLM YAML config for /ask; repeat for several."
)
LLMConfigOption = typer.Option(None, help="LLM YAML config; replaces the config's llm block.")
LimitsOption = typer.Option(None, help="Limits YAML; makes this a public demo server.")
AgentConfigOption = typer.Option(
    Path("configs/arxiv/agent.yaml"), help="Limits of the /ask agent; defaults without the file."
)
GateConfigOption = typer.Option(
    Path("configs/arxiv/gate.yaml"), help="Gate config for /ask; skipped when the file is absent."
)
ResultsDirOption = typer.Option(Path("results"), help="arxiv: where ingest.json goes.")
GatePathOption = typer.Option(Path("configs/arxiv/gate.yaml"), "--gate", help="Gate config.")
GateOutOption = typer.Option(Path("configs/arxiv/gate.yaml"), help="Where the gate config goes.")


@app.command()
def ingest(
    dataset: str = typer.Option(..., help="scifact, nfcorpus, fiqa or arxiv."),
    source: Path = SourceOption,
    results_dir: Path = ResultsDirOption,
    n_keep: int = typer.Option(200_000, help="arxiv: papers to keep."),
    n_queries: int = typer.Option(200, help="arxiv: latency queries to sample."),
) -> None:
    """Download a BEIR dataset (test and dev splits), or build the arXiv corpus from a zip."""
    if dataset == "arxiv":
        _ingest_arxiv(source, results_dir, n_keep, n_queries)
        return
    from ragscope.data.beir import load_dataset

    for split in ["test", "dev"]:
        ds = load_dataset(dataset, split)
        typer.echo(f"{dataset}/{split}: {len(ds.docs)} docs, {len(ds.queries)} judged queries")


def _ingest_arxiv(source: Path, results_dir: Path, n_keep: int, n_queries: int) -> None:
    import hashlib
    import json

    from ragscope.data import arxiv
    from ragscope.environment import environment

    if not source.is_file():
        typer.echo(f"arXiv zip not found: {source} (download it first, see docs/DECISIONS.md)")
        raise typer.Exit(code=1)
    try:
        stats = arxiv.ingest_arxiv(source, arxiv.ARXIV_DIR, n_keep=n_keep, n_queries=n_queries)
    except ValueError as exc:
        typer.echo(f"ingest failed: {exc}")
        raise typer.Exit(code=1) from exc
    sha = hashlib.sha256()
    with open(source, "rb") as f:
        while chunk := f.read(1 << 20):
            sha.update(chunk)
    record = {
        **stats,
        "zip_sha256": sha.hexdigest(),
        "source": source.as_posix(),
        "environment": environment(),
    }
    out = results_dir / "arxiv" / "ingest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1), encoding="utf-8")
    typer.echo(f"{out}\n{stats['n_kept']} of {stats['n_matched']} matching papers kept")


@app.command()
def index(config: Path = ConfigOption) -> None:
    """Build the BM25 index and/or encode the corpus and fill Qdrant (cached); save the times."""
    import json

    from ragscope.eval.runner import run_index

    path = run_index(load_config(config))
    record = json.loads(path.read_text(encoding="utf-8"))
    typer.echo(str(path))
    for stage, seconds in record["index_seconds"].items():
        typer.echo(f"{stage}: " + ("reused cache" if seconds is None else f"{seconds:.1f} s"))


@app.command("eval-retrieval")
def eval_retrieval(
    config: Path = ConfigOption,
    rewrite: str = RewriteOption,
    llm_config: Path = LLMConfigOption,
) -> None:
    """Run a retrieval config on its dataset and save per-query metrics to results/."""
    import json

    from ragscope.config import RewriteConfig, load_llm_config
    from ragscope.eval.runner import run_config
    from ragscope.rewrite import REWRITE_MODES

    cfg = load_config(config)
    if llm_config is not None:
        cfg.llm = load_llm_config(llm_config)
    if rewrite == "none" and cfg.rewrite.mode != "none":  # switches off the config's own rewrite
        cfg.rewrite.mode = "none"
        cfg.name = f"{cfg.name}__none"
    elif rewrite is not None and rewrite != "none":
        if rewrite not in REWRITE_MODES:
            typer.echo(f"Unknown --rewrite mode {rewrite!r}; choose one of {list(REWRITE_MODES)}")
            raise typer.Exit(code=1)
        if cfg.llm is None:
            typer.echo(f"--rewrite {rewrite} needs an LLM: pass --llm-config PATH")
            raise typer.Exit(code=1)
        cfg.rewrite = cfg.rewrite.model_copy(update={"mode": rewrite})
        cfg.name = f"{cfg.name}__{rewrite}"
        n = cfg.rewrite.n_variants
        if rewrite == "multi_query" and n != RewriteConfig().n_variants:
            cfg.name += f"_n{n}"  # keep the file of a default run
    path = run_config(cfg)
    result = json.loads(path.read_text(encoding="utf-8"))
    if "metrics" in result:
        line = "  ".join(f"{m}={v:.4f}" for m, v in result["metrics"].items())
    else:
        total = result["latency_ms"]["total"]
        line = f"latency total p50={total['p50']:.2f}ms p95={total['p95']:.2f}ms"
    typer.echo(f"{path}\n{line}")


@app.command("build-answer-set")
def build_answer_set_command(
    config: Path = ConfigOption,
    source: Path = SourceOption,
    results_dir: Path = ResultsDirOption,
) -> None:
    """Build the arXiv answer eval set (questions, traps, screening); resumable via LLM cache."""
    import json

    from ragscope.config import load_answer_eval_config, load_llm_config
    from ragscope.data import arxiv
    from ragscope.data.beir import load_dataset
    from ragscope.eval import answer_set
    from ragscope.llm import make_client
    from ragscope.pipeline import Pipeline

    cfg = load_answer_eval_config(config)
    if cfg.n_unindexed and not source.is_file():
        typer.echo(f"arXiv zip not found: {source}")
        raise typer.Exit(code=1)
    pipe_cfg = load_config(cfg.pipeline_config)
    dataset = load_dataset(pipe_cfg.dataset, pipe_cfg.split)
    exclude_ids: frozenset[str] = frozenset()
    indexed_ids = set(dataset.docs)
    if cfg.separate_set:  # leave out the other sets' indexed papers and their unindexed ones
        others = [
            json.loads(line)
            for name in cfg.disjoint_from
            for line in (arxiv.ARXIV_DIR / f"{name}_set.jsonl").read_text("utf-8").splitlines()
            if line.strip()
        ]
        exclude_ids = frozenset(i["source_id"] for i in others)
        indexed_ids |= {i["source_id"] for i in others if i["type"] == "unindexed"}
    question_llm = make_client(load_llm_config(cfg.question_llm), pipe_cfg.cache_dir)
    judge_llm = make_client(load_llm_config(cfg.judge_llm), pipe_cfg.cache_dir)
    unindexed, screen = [], lambda question: False
    if cfg.n_unindexed:  # only these need the zip and a search
        unindexed = arxiv.sample_unindexed(
            source, indexed_ids, cfg.n_unindexed, cfg.seed, cache_dir=pipe_cfg.cache_dir
        )
        pipeline = Pipeline(pipe_cfg, dataset)
        screen = answer_set.make_screen(pipeline, pipe_cfg, dataset, judge_llm, cfg.screen_top)
    items = answer_set.build_answer_set(cfg, dataset, unindexed, question_llm, screen, exclude_ids)

    prefix = f"{cfg.separate_set or 'answer'}_set"
    set_path = arxiv.ARXIV_DIR / f"{prefix}.jsonl"
    set_path.parent.mkdir(parents=True, exist_ok=True)
    arxiv._write_jsonl(set_path, items)
    stats = answer_set.answer_set_stats(items, question_llm, judge_llm)
    stats_path = results_dir / "arxiv" / f"{prefix}_stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=1), encoding="utf-8")
    typer.echo(
        f"{set_path}\n{stats_path}\n{stats['by_type']} flagged={stats['flagged']} "
        f"fallbacks={stats['fallbacks']}"
    )


@app.command("calibrate-gate")
def calibrate_gate_command(
    config: Path = ConfigOption,
    gate_out: Path = GateOutOption,
    results_dir: Path = ResultsDirOption,
) -> None:
    """Choose the evidence gate signal and threshold on the calibration set."""
    import json

    from ragscope.config import load_answer_eval_config
    from ragscope.data import arxiv
    from ragscope.data.beir import dataset_name
    from ragscope.eval.answers import load_calib_items
    from ragscope.gate import run as gate_run
    from ragscope.gate.gate import retrieval_fields, write_gate_config

    cfg = load_answer_eval_config(config)
    items = load_calib_items(cfg)
    pipeline, reranker, pipe_cfg = gate_run.build_parts(cfg)
    rows = gate_run.item_signals(pipeline, reranker, pipe_cfg, items, cfg.k_context)
    sha = gate_run.sha256_file(arxiv.ARXIV_DIR / "calib_set.jsonl")
    gate, report = gate_run.calibrate_gate(rows, sha, reranker.name, k_context=cfg.k_context)
    gate = gate.model_copy(
        update={
            "dataset": dataset_name(pipe_cfg.dataset),
            "retrieval": retrieval_fields(pipe_cfg.retrieval),
        }
    )
    write_gate_config(gate, gate_out)
    out = results_dir / "arxiv" / "gate" / "calibration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    best = report["candidates"][report["chosen"]]
    typer.echo(
        f"{gate_out}\n{out}\nchosen={report['chosen']} threshold={gate.threshold:.4f} "
        f"coverage={best['coverage']:.3f} risk={best['risk']:.3f} target_met={gate.target_met}"
    )


@app.command("eval-gate")
def eval_gate_command(
    config: Path = ConfigOption,
    generator: str = typer.Option(..., help="Generator name from the config's `generators`."),
    gate_path: Path = GatePathOption,
    results_dir: Path = ResultsDirOption,
) -> None:
    """Measure the evidence gate against the model's own abstention on the test split."""
    import json

    from ragscope.config import load_answer_eval_config
    from ragscope.eval.answers import load_items
    from ragscope.gate import run as gate_run
    from ragscope.gate.evaluate import evaluate_gate, faithfulness_by_qid
    from ragscope.gate.gate import load_gate_config

    cfg = load_answer_eval_config(config)
    if generator not in cfg.generators:
        typer.echo(f"eval-gate failed: unknown generator {generator!r}")
        raise typer.Exit(code=1)
    gate = load_gate_config(gate_path)
    answers_dir = results_dir / "arxiv" / "answers"
    answers_path = answers_dir / f"{generator}__test.json"
    if not answers_path.is_file():
        typer.echo(f"eval-gate failed: answers not found: {answers_path}")
        raise typer.Exit(code=1)
    answers = {
        r["qid"]: r for r in json.loads(answers_path.read_text(encoding="utf-8"))["per_question"]
    }
    cal_path = results_dir / "arxiv" / "gate" / "calibration.json"
    if not cal_path.is_file():
        typer.echo(f"eval-gate failed: calibration report not found: {cal_path}")
        raise typer.Exit(code=1)
    try:
        logistic = gate_run.logistic_gate(json.loads(cal_path.read_text(encoding="utf-8")))
        usable = load_items(cfg, "test")[1]
        pipeline, reranker, pipe_cfg = gate_run.build_parts(cfg)
        rows = gate_run.item_signals(pipeline, reranker, pipe_cfg, usable, cfg.k_context)
        faith = faithfulness_by_qid(answers_dir / f"{generator}__test__faithfulness.json")
        result = evaluate_gate(rows, gate, answers, faith, logistic)
    except ValueError as exc:
        typer.echo(f"eval-gate failed: {exc}")
        raise typer.Exit(code=1) from exc
    result["generator"] = generator
    out = results_dir / "arxiv" / "gate" / f"test__{generator}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    lines = [
        f"{n}: coverage={m['coverage']} risk={m['risk']}" for n, m in result["systems"].items()
    ]
    typer.echo("\n".join([str(out), *lines]))


@app.command("eval-answers")
def eval_answers(
    config: Path = ConfigOption,
    generator: str = typer.Option(..., help="Generator name from the config's `generators`."),
    split: str = typer.Option("test", help="Answer set split: dev or test."),
    repeat: int | None = typer.Option(None, help="Repeat number; salts the LLM cache key."),
    workers: int = typer.Option(1, min=1, help="Parallel generation threads."),
) -> None:
    """Generate cited answers for the arXiv answer set and score them; resumable via LLM cache."""
    import json

    from ragscope.config import load_answer_eval_config
    from ragscope.eval import answers
    from ragscope.llm import BudgetExceeded, LLMHTTPError, LLMUnavailable, QuotaExhausted

    cfg = load_answer_eval_config(config)
    try:
        path = answers.run_answers(cfg, generator, split, repeat, workers)
    except (LLMUnavailable, LLMHTTPError, QuotaExhausted, BudgetExceeded, ValueError) as exc:
        typer.echo(f"eval-answers failed: {exc}")
        raise typer.Exit(code=1) from exc
    metrics = json.loads(path.read_text(encoding="utf-8"))["metrics"]
    typer.echo(
        f"{path}\nhit_rate={metrics['hit_rate']} citation_recall={metrics['citation_recall']} "
        f"citation_precision={metrics['citation_precision']}"
    )


@app.command("variance")
def variance_command(
    config: Path = ConfigOption,
    generator: str = typer.Option(..., help="Generator name from the config's `generators`."),
    workers: int = typer.Option(1, min=1, help="Worker count the repeat runs used."),
    against: int | None = typer.Option(
        None, min=1, help="Compare with the repeats at this worker count (same repeat numbers)."
    ),
    results_dir: Path = ResultsDirOption,
) -> None:
    """Summarise how much answers change between the repeat runs of a generator."""
    import json
    import re

    from ragscope.config import load_answer_eval_config
    from ragscope.eval.variance import variance_summary

    cfg = load_answer_eval_config(config)
    if generator not in cfg.generators:
        typer.echo(f"variance failed: unknown generator {generator!r}")
        raise typer.Exit(code=1)
    answers_dir = results_dir / "arxiv" / "answers"

    def repeat_files(w: int) -> dict[int, Path]:
        pattern = re.compile(rf"{re.escape(generator)}__test__r(\d+)__c{w}\.json")
        return {
            int(m[1]): p for p in answers_dir.glob("*.json") if (m := pattern.fullmatch(p.name))
        }

    def rows(path: Path) -> list[dict]:
        return json.loads(path.read_text(encoding="utf-8"))["per_question"]

    found = sorted(repeat_files(workers).items())
    try:
        if against is None:
            if len(found) < 2:
                typer.echo(
                    f"variance failed: need at least 2 repeat files for {generator} "
                    f"(workers={workers}) in {answers_dir}, found {len(found)}"
                )
                raise typer.Exit(code=1)
            summary = variance_summary([rows(p) for _, p in found], [n for n, _ in found])
            summary["workers"] = workers
            name = f"{generator}__c{workers}.json"
        else:
            other = repeat_files(against)
            matched = [(n, p, other[n]) for n, p in found if n in other]
            if not matched:
                typer.echo(
                    f"variance failed: no repeat number of {generator} has both a c{workers} "
                    f"and a c{against} file in {answers_dir}"
                )
                raise typer.Exit(code=1)
            pairs = {
                f"r{n}c{workers}-r{n}c{against}": variance_summary([rows(a), rows(b)], [n, n])
                for n, a, b in matched
            }
            views = ("text_changed", "abstain_flipped", "citations_changed")
            summary = {
                "n_questions": next(iter(pairs.values()))["n_questions"],
                "n_pairs": len(pairs),
                "repeats": [n for n, _, _ in matched],
                **{v: sum(p[v] for p in pairs.values()) / len(pairs) for v in views},
                "pairs": {k: {v: p[v] for v in views} for k, p in pairs.items()},
                "workers": [workers, against],
            }
            name = f"{generator}__c{workers}_vs_c{against}.json"
    except ValueError as exc:
        typer.echo(f"variance failed: {exc}")
        raise typer.Exit(code=1) from exc
    summary["generator"] = generator
    out = results_dir / "arxiv" / "variance" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    typer.echo(
        f"{out}\ntext_changed={summary['text_changed']} "
        f"abstain_flipped={summary['abstain_flipped']} "
        f"citations_changed={summary['citations_changed']}"
    )


def _llm_errors() -> tuple[type[Exception], ...]:
    """Errors a judging command reports as a one-line message and exit code 1."""
    from ragscope.llm import BudgetExceeded, LLMHTTPError, LLMUnavailable, QuotaExhausted

    return (
        FileNotFoundError,
        ValueError,
        LLMUnavailable,
        LLMHTTPError,
        QuotaExhausted,
        BudgetExceeded,
    )


@app.command("judge-answers")
def judge_answers_command(
    config: Path = ConfigOption,
    generator: str = typer.Option(..., help="Generator name from the config's `generators`."),
    split: str = typer.Option("test", help="Answer set split: dev or test."),
) -> None:
    """Split answers into claims, judge each claim blind, and score NLI; resumable via LLM cache."""
    import json

    from ragscope.config import load_answer_eval_config
    from ragscope.eval import faithfulness

    try:
        path = faithfulness.judge_answers(load_answer_eval_config(config), generator, split)
    except _llm_errors() as exc:
        typer.echo(f"judge-answers failed: {exc}")
        raise typer.Exit(code=1) from exc
    saved = json.loads(path.read_text(encoding="utf-8"))
    typer.echo(
        f"{path}\nfaithfulness={saved['faithfulness']['all']} claims={saved['n_claims']} "
        f"unparseable={saved['n_unparseable']} fallback_answers={saved['n_fallback_answers']}"
    )


@app.command("cross-check")
def cross_check_command(config: Path = ConfigOption) -> None:
    """Re-judge a sample of judged claims with the cross-check LLM (stops at its budget)."""
    import json

    from ragscope.config import load_answer_eval_config
    from ragscope.eval import faithfulness

    try:
        path = faithfulness.cross_check(load_answer_eval_config(config))
    except _llm_errors() as exc:
        typer.echo(f"cross-check failed: {exc}")
        raise typer.Exit(code=1) from exc
    saved = json.loads(path.read_text(encoding="utf-8"))
    typer.echo(
        f"{path}\njudged {saved['n_judged']} of {saved['n_sampled']} "
        f"stopped_at_budget={saved['stopped_at_budget']} agreement={saved['agreement']}"
    )


def _load_llm_config_or_none(path: Path, load):
    """Load an LLM config; a missing file means "not configured", not a crash."""
    try:
        return load(path)
    except FileNotFoundError:
        typer.echo(f"LLM config {path} not found; skipping it")
        return None


@app.command("mcp")
def mcp_command(
    url: str = typer.Option("http://127.0.0.1:8000", help="Address of a running `ragscope serve`."),
) -> None:
    """Run the MCP server over stdio (started by an MCP client such as Claude Desktop)."""
    from ragscope.mcp_server import build_server

    build_server(url).run("stdio")


AlsoOption = typer.Option(
    [], help="A dense model to load as well, e.g. allenai/specter3-base (index it first)."
)


@app.command()
def serve(
    config: Path = ConfigOption,
    host: str = typer.Option("127.0.0.1", help="Address to listen on."),
    port: int = typer.Option(8000, help="Port to listen on."),
    llm_config: Path = ServeLLMConfigOption,
    generator_config: list[Path] = GeneratorConfigOption,
    gate_config: Path = GateConfigOption,
    agent_config: Path = AgentConfigOption,
    limits: Path = LimitsOption,
    all_models: bool = typer.Option(
        True, help="Preload every known dense model and reranker, or only the config's own."
    ),
    also: list[str] = AlsoOption,
) -> None:
    """Serve POST /search, POST /ask, GET /health and GET /config. Reads Qdrant, never writes it."""
    from functools import cache

    import uvicorn
    from qdrant_client.common.client_exceptions import ResourceExhaustedResponse
    from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

    from ragscope.agent import load_agent_config
    from ragscope.api.app import create_app
    from ragscope.api.limits import load_limits
    from ragscope.config import load_llm_config
    from ragscope.data.beir import load_dataset
    from ragscope.gate.gate import GateConfig, load_gate_config
    from ragscope.pipeline import Pipeline
    from ragscope.rerank.cross_encoder import CrossEncoderReranker
    from ragscope.retrieve.dense import CollectionFailed

    cfg = load_config(config)
    dataset = load_dataset(cfg.dataset, cfg.split)
    try:
        pipeline = Pipeline(cfg, dataset, preload_all=all_models, read_only=True, also=also)
    except ValueError as exc:
        typer.echo(f"serve failed: {exc}")
        raise typer.Exit(code=1) from exc
    except (
        ResponseHandlingException,
        UnexpectedResponse,
        ResourceExhaustedResponse,
        CollectionFailed,
        TimeoutError,
    ) as exc:
        typer.echo(f"serve failed: Qdrant at {cfg.qdrant_url}: {exc}")
        raise typer.Exit(code=1) from exc
    pipeline.warm_up()  # the first real request should not pay for cold CUDA kernels
    rewrite_config = _load_llm_config_or_none(llm_config, load_llm_config)
    generators = {}
    for path in generator_config:
        llm = _load_llm_config_or_none(path, load_llm_config)
        if llm is not None:
            generators[f"{llm.backend}:{llm.model}"] = llm
    gate = None
    if gate_config.is_file():
        gate = load_gate_config(gate_config)
    else:
        typer.echo(f"Gate config {gate_config} not found; /ask runs without the gate")
    scorer_model = gate.rerank_model if gate else GateConfig.model_fields["rerank_model"].default

    if not all_models and scorer_model not in pipeline.rerankers:
        # CPU/--no-all-models containers must not download a 1.1 GB reranker inside RUN_LOCK.
        gate_scorer = None
    else:

        @cache  # the gate and the agent are opt-in: load the model on the first request for either
        def scorer() -> CrossEncoderReranker:
            return pipeline.rerankers.get(scorer_model) or CrossEncoderReranker(scorer_model)

        def gate_scorer(question: str, doc_ids: list[str]) -> list[float]:
            return scorer().score(question, doc_ids, pipeline.docs)

    agent = load_agent_config(agent_config) if agent_config.is_file() else None
    app = create_app(
        pipeline,
        cfg,
        llm_configs=generators,
        rewrite_config=rewrite_config,
        gate_config=gate,
        gate_scorer=gate_scorer,
        agent_config=agent,
        limits=load_limits(limits) if limits else None,
    )
    uvicorn.run(app, host=host, port=port)
