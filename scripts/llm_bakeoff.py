"""Local LLM bake-off: rewrite format compliance, answer quality, speed and VRAM per candidate.

    uv run python scripts/llm_bakeoff.py --candidates configs/llm/candidates/*.yaml

Per candidate:
  * 30 rewrite prompts (10 seeded dev queries per BEIR set) in each mode -> format
    compliance = share of rewrites that did not fall back to the original query;
  * 30 answers on the arXiv dev slice (same retrieved context for every candidate) ->
    valid-citation rate, abstention rate per item type, claim faithfulness judged by Gemma;
  * tokens/s over uncached calls (None when every call came from the cache), peak VRAM.
Output: results/llm/bakeoff.json and a printed table. Every call goes through the cache.
"""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ragscope.config import load_answer_eval_config, load_config, load_llm_config
from ragscope.data.beir import load_dataset
from ragscope.eval.answers import load_items
from ragscope.eval.faithfulness import (
    _answer_claims,
    cited_source_text,
    faithfulness,
    judge_claims,
    split_claims,
)
from ragscope.generate.answer import answer_question
from ragscope.llm import LLMClient, LLMResult, make_client
from ragscope.llm.vram import PeakVRAM
from ragscope.pipeline import Pipeline
from ragscope.rewrite.rewrite import Rewrite, rewrite_query
from ragscope.seed import set_seed

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "llm" / "bakeoff.json"
BEIR = ["scifact", "nfcorpus", "fiqa"]
MODES = ["rewrite", "multi_query", "hyde"]
N_QUERIES = 10  # per BEIR set
N_ANSWERS = 30
SEED = 42


class Recorder:
    """Passes calls through and keeps every result, to measure tokens/s."""

    def __init__(self, inner: LLMClient) -> None:
        self.inner = inner
        self.backend = inner.backend
        self.model = inner.model
        self.results: list[LLMResult] = []

    def generate(self, prompt: str, *, system: str | None = None) -> LLMResult:
        res = self.inner.generate(prompt, system=system)
        self.results.append(res)
        return res


def compliance(rewrites: list[Rewrite]) -> dict[str, float]:
    """Per mode, the share of rewrites that parsed (did not fall back)."""
    out = {}
    for mode in dict.fromkeys(r.mode for r in rewrites):
        of_mode = [r for r in rewrites if r.mode == mode]
        out[mode] = sum(not r.fallback for r in of_mode) / len(of_mode)
    return out


def tokens_per_second(results: list[LLMResult]) -> float | None:
    fresh = [r for r in results if not r.cached]
    seconds = sum(r.seconds for r in fresh)
    return round(sum(r.output_tokens for r in fresh) / seconds, 2) if seconds > 0 else None


def dev_queries(seed: int = SEED) -> list[str]:
    queries = []
    for name in BEIR:
        dataset = load_dataset(name, "dev")
        ids = random.Random(seed).sample(sorted(dataset.queries), N_QUERIES)
        queries += [dataset.queries[q].text for q in ids]
    return queries


def answer_metrics(
    rows: list[dict], dataset, judge: LLMClient, seed: int, workers: int = 1
) -> dict:
    # An empty answer (blocked or failed generation) counts against citation validity.
    attempted = [r for r in rows if not r["abstained"]]
    answered = [r for r in attempted if r["answer"].strip()]
    valid = [r for r in answered if r["cited_doc_ids"] and not r["invalid_citations"]]
    types = sorted({r["type"] for r in rows})
    abstention = {
        t: sum(r["abstained"] for r in rows if r["type"] == t) / sum(r["type"] == t for r in rows)
        for t in types
    }

    claims = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        splits = list(pool.map(lambda row: split_claims(judge, row["answer"])[0], answered))
    for row, row_claims in zip(answered, splits, strict=True):
        claims += _answer_claims(row, row_claims)
    items = [
        {"claim": c["text"], "source_text": cited_source_text(dataset, c["cited_doc_ids"])}
        for c in claims
    ]
    verdicts = judge_claims(judge, items, seed, workers=workers)
    scores = []
    for row in answered:
        known = [v for c, v in zip(claims, verdicts, strict=True) if c["qid"] == row["qid"]]
        known = [v for v in known if v is not None]
        if known:
            scores.append(faithfulness(known))
    return {
        "n": len(rows),
        "n_empty": len(attempted) - len(answered),
        "valid_citation_rate": len(valid) / len(attempted) if attempted else None,
        "abstention_rate": abstention,
        "faithfulness": sum(scores) / len(scores) if scores else None,
        "n_scored": len(scores),
    }


def contexts(cfg) -> tuple:
    """The arXiv dataset and the first N_ANSWERS usable dev items with their retrieved sources."""
    pipe_cfg = load_config(cfg.pipeline_config)
    set_seed(pipe_cfg.seed)
    _, usable = load_items(cfg, "dev")
    dataset = load_dataset(pipe_cfg.dataset, pipe_cfg.split)
    pipeline = Pipeline(pipe_cfg, dataset)
    out = []
    for item in usable[:N_ANSWERS]:
        res = pipeline.run(
            item["question"], pipe_cfg.retrieval, pipe_cfg.rerank, max(pipe_cfg.k, cfg.k_context)
        )
        context = list(res.ranking)[: cfg.k_context]
        sources = [
            {"doc_id": d, "title": dataset.docs[d].title, "text": dataset.docs[d].text}
            for d in context
        ]
        out.append((item, context, sources))
    return pipe_cfg, dataset, out


def run_candidate(path: Path, queries, items, dataset, judge, cache_dir, workers: int) -> dict:
    llm_cfg = load_llm_config(path)
    llm = Recorder(make_client(llm_cfg, cache_dir))
    with PeakVRAM() as vram:
        rewrites = [rewrite_query(llm, q, mode) for mode in MODES for q in queries]
        rows = []
        for item, context, sources in items:
            answer = answer_question(llm, item["question"], sources)
            rows.append(
                {
                    "qid": item["qid"],
                    "type": item["type"],
                    "context": context,
                    "answer": answer.text,
                    "cited_doc_ids": answer.cited_doc_ids,
                    "invalid_citations": answer.invalid_citations,
                    "abstained": answer.abstained,
                }
            )
    return {
        "config": path.as_posix(),
        "backend": llm_cfg.backend,
        "model": llm_cfg.model,
        "compliance": compliance(rewrites),
        "answers": answer_metrics(rows, dataset, judge, SEED, workers),
        "tokens_per_s": tokens_per_second(llm.results),
        "n_cached": sum(r.cached for r in llm.results),
        # A run answered from the cache never loads the model, so it says nothing about VRAM.
        "peak_vram_mib": vram.peak_mib if any(not r.cached for r in llm.results) else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidates", nargs="+", required=True, type=Path)
    parser.add_argument(
        "--answer-config", type=Path, default=Path("configs/arxiv/answer_eval.yaml")
    )
    args = parser.parse_args()

    cfg = load_answer_eval_config(args.answer_config)
    queries = dev_queries()
    pipe_cfg, dataset, items = contexts(cfg)
    judge = make_client(load_llm_config(cfg.judge_llm), pipe_cfg.cache_dir)
    candidates = [
        run_candidate(p, queries, items, dataset, judge, pipe_cfg.cache_dir, cfg.llm_workers)
        for p in args.candidates
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"seed": SEED, "candidates": candidates}, indent=1), encoding="utf-8")
    print(
        f"{'model':<34}{'rw':>6}{'mq':>6}{'hyde':>6}{'cite':>7}{'faith':>7}{'tok/s':>8}{'MiB':>8}"
    )
    for c in candidates:
        comp, ans = c["compliance"], c["answers"]

        def fmt(v):
            return "-" if v is None else f"{v:.2f}"

        print(
            f"{c['model'][:33]:<34}{fmt(comp['rewrite']):>6}{fmt(comp['multi_query']):>6}"
            f"{fmt(comp['hyde']):>6}{fmt(ans['valid_citation_rate']):>7}"
            f"{fmt(ans['faithfulness']):>7}{c['tokens_per_s']!s:>8}{c['peak_vram_mib']!s:>8}"
        )
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
