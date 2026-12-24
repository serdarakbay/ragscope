"""Agent against a single search and against the same search budget without an LLM.

    uv run python scripts/eval_agent.py --split calib   # tuning; also dev, test
    uv run python scripts/eval_agent.py --split confirm # once, with everything frozen

Three systems answer every question with the same model and prompt:
  single   the server's search, top 5 papers;
  pooled   when `single` abstains: BM25, dense and hybrid searches of the question itself are
           pooled with the first search and the cross-encoder picks the best 5;
  agent    when `single` abstains: the agent searches (ragscope.agent), same pool rule and scorer.
A question `single` answers is the same in all three. The comparison that counts is agent minus
pooled (docs/EVAL_PROTOCOL.md, section 7): both see up to 3 more searches, only one has an LLM.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from ragscope.agent import AgentConfig, load_agent_config, run_agent
from ragscope.agent.tools import MODES, search_ids
from ragscope.config import load_answer_eval_config, load_config, load_llm_config
from ragscope.data.beir import load_dataset
from ragscope.eval.answers import load_items
from ragscope.eval.stats import paired_bootstrap_ci, paired_randomization_test
from ragscope.generate.answer import answer_question
from ragscope.llm import make_client
from ragscope.pipeline import Pipeline
from ragscope.rerank.cross_encoder import RERANK_MODELS, CrossEncoderReranker
from ragscope.service import SearchService

SYSTEMS = ("single", "pooled", "agent")
N_RESAMPLES = 10_000


def summarize(rows: list[dict], seed: int) -> dict:
    """Metrics per system, agent minus pooled, and where the agent's questions ended up."""
    answerable = [r for r in rows if r["type"] == "answerable"]

    def found(r: dict, s: str) -> float:
        return float(r["gold"] in r[s]["context"])

    def recall(r: dict, s: str) -> float:
        return float(not r[s]["abstained"] and r["gold"] in r[s]["cited"])

    def share(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    out: dict = {"n": len(rows), "n_answerable": len(answerable), "systems": {}}
    for s in SYSTEMS:
        cited = [r for r in answerable if r[s]["cited"] and not r[s]["abstained"]]
        out["systems"][s] = {
            "hit@5": share([found(r, s) for r in answerable]),
            "citation_recall": share([recall(r, s) for r in answerable]),
            "citation_precision": share(
                [r[s]["cited"].count(r["gold"]) / len(r[s]["cited"]) for r in cited]
            ),
            "abstention": {
                t: share([float(r[s]["abstained"]) for r in rows if group(r) == t])
                for t in ("answerable", "unindexed", "trap", "unindexed_flagged")
            },
        }
    if answerable:
        c, b = ([recall(r, s) for r in answerable] for s in ("agent", "pooled"))
        mean, low, high = paired_bootstrap_ci(c, b, N_RESAMPLES, seed)
        out["agent_minus_pooled_citation_recall"] = {
            "mean": mean,
            "ci_low": low,
            "ci_high": high,
            "p_raw": paired_randomization_test(c, b, N_RESAMPLES, seed),
            "wins": sum(x > y for x, y in zip(c, b, strict=True)),
            "losses": sum(x < y for x, y in zip(c, b, strict=True)),
        }
    runs = [r["run"] for r in rows if r["run"]]
    out["agent_runs"] = {
        "n": len(runs),
        "stop": dict(Counter(r["stop"] for r in runs)),
        "searches": share([r["searches"] for r in runs]),
        "tool_calls": share([len(r["steps"]) for r in runs]),
        "bad_calls": sum(r["bad_calls"] for r in runs),
        "seconds_p50": sorted(r["seconds"] for r in runs)[len(runs) // 2] if runs else None,
    }
    out["failures"] = {
        s: dict(Counter(fate(r, s) for r in answerable if r["run"])) for s in ("pooled", "agent")
    }
    return out


def group(r: dict) -> str:
    return "unindexed_flagged" if r["flagged"] else r["type"]


def fate(r: dict, s: str) -> str:
    """What happened to the right paper of a question the single search abstained on."""
    if r["gold"] not in r[s]["pool"]:
        return "never found"
    if r["gold"] not in r[s]["context"]:
        return "found, not in the final 5"
    return "cited" if r["gold"] in r[s]["cited"] else "in the final 5, not cited"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True, choices=["calib", "dev", "test", "confirm"])
    parser.add_argument("--config", type=Path, default=Path("configs/arxiv/confirm_set.yaml"))
    parser.add_argument("--serve-config", type=Path, default=Path("configs/arxiv/serve.yaml"))
    parser.add_argument("--agent-config", type=Path, default=Path("configs/arxiv/agent.yaml"))
    parser.add_argument("--llm-config", type=Path, default=Path("configs/llm/vllm.yaml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    cfg = load_answer_eval_config(args.config)
    serve = load_config(args.serve_config)
    agent = load_agent_config(args.agent_config) if args.agent_config.is_file() else AgentConfig()
    llm = make_client(load_llm_config(args.llm_config), serve.cache_dir)

    pipeline = Pipeline(serve, load_dataset(serve.dataset, serve.split), read_only=True)
    reranker = CrossEncoderReranker(RERANK_MODELS[0])
    service = SearchService(
        pipeline, serve, gate_scorer=lambda text, ids: reranker.score(text, ids, pipeline.docs)
    )
    retrieval, rerank = service.settings()

    def answer(question: str, context: list[str], pool: list[str]) -> dict:
        docs = pipeline.docs
        a = answer_question(
            llm,
            question,
            [{"doc_id": d, "title": docs[d].title, "text": docs[d].text} for d in context],
        )
        return {
            "context": context,
            "pool": pool,
            "text": a.text,
            "cited": a.cited_doc_ids,
            "abstained": a.abstained,
        }

    rows = []
    for n, item in enumerate(load_items(cfg, args.split)[1], 1):
        q = item["question"]
        first = list(service.search(q, retrieval, rerank, agent.k).ranking)
        single = answer(q, first[: agent.k_context], first)
        row = {k: item[k] for k in ("qid", "type", "gold", "flagged")} | {"question": q}
        row |= {"single": single, "pooled": single, "agent": single, "run": None}
        row["first_score"] = max(service.score(q, first))
        if single["abstained"]:
            pool = list(first)
            for mode in MODES[: agent.max_searches]:
                pool += [d for d in search_ids(service, q, mode, agent.k) if d not in pool]
            scores = dict(zip(pool, service.score(q, pool), strict=True))
            best = sorted(pool, key=lambda d: (-scores[d], d))[: agent.k_context]
            row["pooled"] = answer(q, best, pool)
            run = run_agent(service, service.score, llm, q, first, agent)
            row["agent"] = answer(q, run.context, run.pool)
            row["run"] = {
                k: getattr(run, k) for k in ("stop", "searches", "bad_calls", "steps", "seconds")
            }
            row["best_score"] = {"pooled": max(scores.values()), "agent": run.best_score}
        rows.append(row)
        if n % 25 == 0:
            print(n, flush=True)

    result = {"split": args.split, "agent_config": agent.model_dump(), **summarize(rows, cfg.seed)}
    out = args.results_dir / "arxiv" / f"agent__{args.split}.json"
    out.write_text(json.dumps(result | {"rows": rows}, indent=1), encoding="utf-8")
    print(out, json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
