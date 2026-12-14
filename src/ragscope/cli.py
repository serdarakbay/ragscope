"""Command-line entry point: `ragscope <command>`.

Commands of later milestones only validate their config and then exit with code 1,
so a script can never mistake a stub for a real run.
"""

from pathlib import Path

import typer

from ragscope.config import load_config

app = typer.Typer(help="ragscope: a RAG system that measures itself.", no_args_is_help=True)

ConfigOption = typer.Option(..., "--config", "-c", help="Pipeline YAML config.")


def _not_implemented(command: str, milestone: str) -> None:
    typer.echo(f"`{command}` is not implemented yet (planned for {milestone}).")
    raise typer.Exit(code=1)


@app.command()
def ingest(dataset: str = typer.Option(..., help="scifact, nfcorpus or fiqa.")) -> None:
    """Download a BEIR dataset (test and dev splits) and print its size."""
    from ragscope.data.beir import load_dataset

    for split in ["test", "dev"]:
        ds = load_dataset(dataset, split)
        typer.echo(f"{dataset}/{split}: {len(ds.docs)} docs, {len(ds.queries)} judged queries")


@app.command()
def index(config: Path = ConfigOption) -> None:
    """Build the BM25 index and/or encode the corpus and fill Qdrant (cached)."""
    from ragscope.data.beir import load_dataset
    from ragscope.pipeline import Pipeline

    cfg = load_config(config)
    pipeline = Pipeline(cfg, load_dataset(cfg.dataset, cfg.split))
    for stage, seconds in pipeline.index_seconds.items():
        typer.echo(f"{stage}: " + ("reused cache" if seconds is None else f"{seconds:.1f} s"))


@app.command("eval-retrieval")
def eval_retrieval(config: Path = ConfigOption) -> None:
    """Run a retrieval config on its dataset and save per-query metrics to results/."""
    import json

    from ragscope.eval.runner import run_config

    path = run_config(load_config(config))
    result = json.loads(path.read_text(encoding="utf-8"))
    metrics = "  ".join(f"{m}={v:.4f}" for m, v in result["metrics"].items())
    typer.echo(f"{path}\n{metrics}")


@app.command("eval-answers")
def eval_answers(config: Path = ConfigOption) -> None:
    """Evaluate generated answers (citations, faithfulness, abstention)."""
    load_config(config)
    _not_implemented("eval-answers", "M3")


@app.command()
def serve(config: Path = ConfigOption) -> None:
    """Start the FastAPI server."""
    load_config(config)
    _not_implemented("serve", "M2")
