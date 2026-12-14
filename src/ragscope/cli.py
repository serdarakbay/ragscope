"""Command-line entry point: `ragscope <command>`.

In M0 every command only validates its config and then exits with code 1,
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
def ingest(dataset: str = typer.Option(..., help="Dataset name, e.g. scifact.")) -> None:
    """Download and prepare a dataset."""
    _not_implemented("ingest", "M1")


@app.command()
def index(config: Path = ConfigOption) -> None:
    """Build the sparse/dense indexes a config needs."""
    load_config(config)
    _not_implemented("index", "M1")


@app.command("eval-retrieval")
def eval_retrieval(config: Path = ConfigOption) -> None:
    """Run a retrieval config on its dataset and save per-query metrics."""
    load_config(config)
    _not_implemented("eval-retrieval", "M1")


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
