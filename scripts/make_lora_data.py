"""Make the LoRA training data from the local model's own answers (M5 LoRA design, step 2).

    uv run python scripts/make_lora_data.py            # needs the local LLM server and Qdrant

Each question is searched once (kept in <out-dir>/sources.jsonl, so Qdrant is only needed for new
questions) and answered --samples times. Answers come from the LLM cache when the script runs
again, so a stopped run goes on where it was. The rules are in src/ragscope/generate/lora_data.py.

Writes train.jsonl, validation.jsonl and summary.json to --out-dir.
"""

import argparse
import datetime as dt
import json
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ragscope.config import load_answer_eval_config, load_config, load_llm_config
from ragscope.data import arxiv
from ragscope.data.beir import load_dataset
from ragscope.data.dataset import Doc, _read_jsonl
from ragscope.eval.answers import load_items
from ragscope.eval.faithfulness import nli_entailment
from ragscope.eval.sampling import NLI_THRESHOLD
from ragscope.generate.answer import PROMPT_VERSION, SYSTEMS, Answer, answer_question
from ragscope.generate.lora_data import check_disjoint, choose, plan, split_by_paper, to_example
from ragscope.llm import LLMClient, make_client

NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
OTHER_SETS = ("answer", "calib", "confirm")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, default=arxiv.ARXIV_DIR / "train_set.jsonl")
    parser.add_argument("--config", type=Path, default=Path("configs/arxiv/train_set.yaml"))
    parser.add_argument("--llm-config", type=Path, help="default: the config's local generator")
    parser.add_argument("--sources", type=Path, help="default: <out-dir>/sources.jsonl")
    parser.add_argument("--out-dir", type=Path, default=arxiv.ARXIV_DIR / "lora")
    parser.add_argument("--samples", type=int, default=4, help="answers per question")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--withheld-share", type=float, default=0.15, help="of all questions")
    parser.add_argument("--val-share", type=float, default=0.1, help="of the papers")
    parser.add_argument(
        "--sample-prompt", choices=SYSTEMS, default="cite-check", help="prompt for the answers"
    )
    parser.add_argument(
        "--train-prompt", choices=SYSTEMS, default=PROMPT_VERSION, help="prompt in the examples"
    )
    parser.add_argument("--nli-model", default=NLI_MODEL)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def papers_of_other_sets(arxiv_dir: Path) -> dict[str, set[str]]:
    """Papers behind the questions of every other set. A missing file is an error: without it
    nobody can say that the training papers are new."""
    return {
        name: {i["source_id"] for i in _read_jsonl(arxiv_dir / f"{name}_set.jsonl")}
        for name in OTHER_SETS
    }


def load_rankings(
    path: Path, items: list[dict], load_search: Callable[[], Callable[[str], list[str]]]
) -> dict[str, list[str]]:
    """Ranked paper ids of every item, from `path`; new questions are searched and added to it."""
    rows = _read_jsonl(path) if path.is_file() else []
    known = {(r["qid"], r["question"]): r["ranking"] for r in rows}
    new = [i for i in items if (i["qid"], i["question"]) not in known]
    if new:
        search = load_search()
        known |= {(i["qid"], i["question"]): search(i["question"]) for i in new}
        path.parent.mkdir(parents=True, exist_ok=True)
        arxiv._write_jsonl(
            path, [{"qid": q, "question": text, "ranking": r} for (q, text), r in known.items()]
        )
    return {i["qid"]: known[i["qid"], i["question"]] for i in items}


def make_samplers(llm_config: Path, cache_dir: Path, args: argparse.Namespace) -> list[LLMClient]:
    """One client per sample. Each has its own seed: with one seed the server would give the same
    answer every time."""
    cfg = load_llm_config(llm_config)
    return [
        make_client(
            cfg.model_copy(update={"temperature": args.temperature, "seed": cfg.seed + i}),
            cache_dir,
        )
        for i in range(args.samples)
    ]


def build(
    items: list[dict],
    rankings: dict[str, list[str]],
    docs: dict[str, Doc],
    llms: list[LLMClient],
    score: Callable[[list[tuple[str, str]]], list[float]],
    args: argparse.Namespace,
    k: int,
    exclude: frozenset[str] = frozenset(),
) -> dict:
    """Answer, filter, split and write everything; returns the summary."""
    questions, missed = plan(items, rankings, k, args.withheld_share, args.seed, exclude)

    def ask(llm: LLMClient, q: dict) -> Answer:
        sources = [
            {"doc_id": d, "title": docs[d].title, "text": docs[d].text} for d in q["context"]
        ]
        return answer_question(llm, q["question"], sources, version=args.sample_prompt)

    samples = []
    with ThreadPoolExecutor(args.workers) as pool:
        for n, llm in enumerate(llms, start=1):
            samples.append(list(pool.map(lambda q, m=llm: ask(m, q), questions)))
            print(f"sample {n}/{len(llms)}: {len(questions)} answers", flush=True)
    kept, by_kind = choose(questions, samples, docs, score)
    rows = [
        to_example(q, kept[q["qid"]], docs, args.train_prompt)
        for q in questions
        if q["qid"] in kept
    ]
    parts = dict(
        zip(("train", "validation"), split_by_paper(rows, args.val_share, args.seed), strict=True)
    )
    summary = {
        "questions": len(items),
        "right_paper_not_found": missed,
        "examples": {
            name: dict(sorted(Counter(r["kind"] for r in part).items()))
            for name, part in parts.items()
        },
        "by_kind": by_kind,
        "model": llms[0].model,
        "samples": len(llms),
        "temperature": args.temperature,
        "sample_prompt": args.sample_prompt,
        "train_prompt": args.train_prompt,
        "withheld_share": args.withheld_share,
        "val_share": args.val_share,
        "k_context": k,
        "nli_model": args.nli_model,
        "nli_threshold": NLI_THRESHOLD,
        "seed": args.seed,
        "finished_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        arxiv._write_jsonl(args.out_dir / f"{name}.jsonl", part)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()
    cfg = load_answer_eval_config(args.config)
    pipe_cfg = load_config(cfg.pipeline_config)
    # The usual rules for a usable question: it was parsed and is not a copy of the abstract.
    _, items = load_items(cfg, cfg.separate_set, args.questions.resolve())
    if not items:
        raise SystemExit(f"no usable question of split {cfg.separate_set!r} in {args.questions}")
    others = papers_of_other_sets(arxiv.ARXIV_DIR)
    check_disjoint(items, others)
    dataset = load_dataset(pipe_cfg.dataset, pipe_cfg.split)

    def load_search() -> Callable[[str], list[str]]:
        from ragscope.pipeline import Pipeline

        pipeline = Pipeline(pipe_cfg, dataset)
        run = (pipe_cfg.retrieval, pipe_cfg.rerank, pipe_cfg.k)
        return lambda question: list(pipeline.run(question, *run).ranking)

    summary = build(
        items,
        load_rankings(args.sources or args.out_dir / "sources.jsonl", items, load_search),
        dataset.docs,
        make_samplers(args.llm_config or cfg.generators["local"], pipe_cfg.cache_dir, args),
        lambda pairs: nli_entailment(args.nli_model, pairs),
        args,
        cfg.k_context,
        frozenset().union(*others.values()),
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
