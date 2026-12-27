"""The citation prompt on new questions (docs/EVAL_PROTOCOL.md, section 8, test 2). Run once.

    uv run python scripts/confirm_prompt.py sources   # search: GPU and Qdrant
    uv run python scripts/confirm_prompt.py answers   # both prompts: the local LLM server
    uv run python scripts/confirm_prompt.py judge     # LLM judge: only the API

Three steps, because the search models and the LLM server do not fit in memory together. Each step
writes results/arxiv/prompt_final.json; the judge step needs nothing but that file. The decision
after the Holm correction comes from scripts/final_decisions.py.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ragscope.config import load_answer_eval_config, load_config, load_llm_config
from ragscope.eval.coverage import citation_coverage
from ragscope.eval.faithfulness import _answer_claims, judge_claims, split_claims
from ragscope.eval.stats import paired_bootstrap_ci, paired_randomization_test
from ragscope.generate.answer import answer_question
from ragscope.llm import LLMBadResponse, make_client

OLD, NEW = "m3-v1", "cite-check"
N_ANSWERABLE, MARGIN, SEED = 240, 0.03, 42


def select(items: list[dict]) -> list[dict]:
    """The first 240 answerable questions in drawn order, and all the others."""
    answerable = [i for i in items if i["type"] == "answerable"][:N_ANSWERABLE]
    return answerable + [i for i in items if i["type"] != "answerable"]


def check_retrieval(pipe_cfg) -> None:
    """The rule fixes the sources: the hybrid with weighted fusion at 0.5."""
    r = pipe_cfg.retrieval
    if (r.method, r.fusion, r.dense_weight) != ("hybrid", "weighted", 0.5):
        raise SystemExit(
            "The final test needs hybrid search with weighted fusion at 0.5, but the config says "
            f"{r.method}, {r.fusion}, {r.dense_weight}. Is this an older checkout of configs/?"
        )


def compare(new: list[float], old: list[float]) -> dict | None:
    """None when there is nothing to compare."""
    if not old:
        return None
    mean, low, high = paired_bootstrap_ci(new, old, seed=SEED)
    return {
        "old": sum(old) / len(old),
        "new": sum(new) / len(new),
        "difference": {"mean": mean, "ci_low": low, "ci_high": high},
        "n": len(old),
    }


def summarize(rows: list[dict]) -> dict:
    """`rows`: one per question with type, gold, flagged and, per prompt, text, cited, abstained,
    supported (one label per claim, None if unreadable), cited_supported and trap verdict."""

    def pair(chosen: list[dict], value) -> dict | None:
        return compare([value(r[NEW]) for r in chosen], [value(r[OLD]) for r in chosen])

    def share(labels: list[bool | None]) -> float:
        known = [x for x in labels if x is not None]
        return sum(known) / len(known)

    answerable = [r for r in rows if r["type"] == "answerable"]
    both = [r for r in answerable if all(any(x is not None for x in r[p]["supported"]) for p in (OLD, NEW))]  # fmt: skip # noqa: E501
    cited = [r for r in both if all(any(x is not None for x in r[p]["cited_supported"]) for p in (OLD, NEW))]  # fmt: skip # noqa: E501
    unindexed = [r for r in rows if r["type"] == "unindexed" and not r["flagged"]]
    flagged = [r for r in rows if r["type"] == "unindexed" and r["flagged"]]
    traps = [r for r in rows if r["type"] == "trap"]
    primary = pair(both, lambda a: share(a["supported"]))
    if primary is not None:
        primary["p"] = paired_randomization_test(
            [share(r[NEW]["supported"]) for r in both], [share(r[OLD]["supported"]) for r in both]
        )
    recall = compare(
        *([float(r["gold"] in r[p]["cited"] and not r[p]["abstained"]) for r in answerable] for p in (NEW, OLD))  # noqa: E501
    )  # fmt: skip
    refused = pair(unindexed, lambda a: float(a["abstained"]))
    return {
        "faithfulness": primary,
        "citation_recall": recall,
        "unindexed_refused": refused,
        "unindexed_flagged_refused": pair(flagged, lambda a: float(a["abstained"])),
        "cited_support": pair(cited, lambda a: share(a["cited_supported"])),
        "coverage": pair(both, lambda a: a["coverage"]),
        "abstention_answerable": pair(answerable, lambda a: float(a["abstained"])),
        "traps": {
            p: {
                v: sum(r[p]["trap"] == v for r in traps)
                for v in ("refused", "noticed", "fell", "unclear")
            }  # noqa: E501
            for p in (OLD, NEW)
        },  # fmt: skip
        # Reported only. A claim list that could not be read is split into sentences instead, which
        # makes claims without a citation; a label that is neither yes nor no is left out.
        "unreadable": {
            p: {
                "claim_lists": sum(r[p].get("fallback", False) for r in answerable),
                "labels": sum(r[p]["supported"].count(None) for r in answerable),
            }
            for p in (OLD, NEW)
        },
        "keep_new_prompt_before_holm": None not in (primary, recall, refused)
        and primary["difference"]["ci_low"] > 0
        and recall["difference"]["mean"] >= -MARGIN
        and refused["difference"]["mean"] >= -MARGIN,
    }


def sources(cfg, pipe_cfg) -> list[dict]:
    from ragscope.data.beir import load_dataset
    from ragscope.eval.answers import load_items
    from ragscope.pipeline import Pipeline

    data = load_dataset(pipe_cfg.dataset, pipe_cfg.split)
    pipeline = Pipeline(pipe_cfg, data)
    rows = []
    for item in select(load_items(cfg, "final")[1]):
        top = pipeline.run(
            item["question"], pipe_cfg.retrieval, pipe_cfg.rerank, pipe_cfg.k
        ).ranking
        rows.append(
            {k: item[k] for k in ("qid", "type", "gold", "flagged", "question", "source_text")}
            | {
                "sources": [
                    {"doc_id": d, "title": data.docs[d].title, "text": data.docs[d].text}
                    for d in list(top)[: cfg.k_context]
                ]
            }
        )
    return rows


def answers(rows: list[dict], llm) -> None:
    for r in rows:
        for p in (OLD, NEW):
            a = answer_question(llm, r["question"], r["sources"], version=p)
            r[p] = {"text": a.text, "cited": a.cited_doc_ids, "abstained": a.abstained}


def judge(rows: list[dict], llm, workers: int) -> None:
    from judge_traps import SYSTEM as TRAP_SYSTEM

    todo = [(r, p) for r in rows for p in (OLD, NEW)]
    for r, p in todo:
        r[p] |= {"supported": [], "cited_supported": [], "claims": [], "trap": None}
        r[p]["coverage"] = citation_coverage(r[p]["text"], len(r["sources"])) or 0.0
    answered = [
        (r, p)
        for r, p in todo
        if r["type"] == "answerable" and not r[p]["abstained"] and r[p]["text"].strip()
    ]
    with ThreadPoolExecutor(workers) as pool:
        split = list(pool.map(lambda t: split_claims(llm, t[0][t[1]]["text"]), answered))
    claims = []
    for (r, p), (found, fallback) in zip(answered, split, strict=True):
        r[p]["fallback"] = fallback
        row = {
            "qid": r["qid"],
            "answer": r[p]["text"],
            "context": [s["doc_id"] for s in r["sources"]],
        }
        texts = {s["doc_id"]: f"{s['title']}\n{s['text']}" for s in r["sources"]}
        claims += [
            (r[p], c, "\n\n".join(texts[d] for d in c["cited_doc_ids"]))
            for c in _answer_claims(row, found)
        ]
    items = [{"claim": c["text"], "source_text": text} for _, c, text in claims]
    for (a, c, _), label in zip(claims, judge_claims(llm, items, SEED, workers), strict=True):
        a["supported"].append(label)
        a["claims"].append(  # for the second checkers (scripts/second_checker.py --final)
            {"text": c["text"], "cited_doc_ids": c["cited_doc_ids"], "supported": label}
        )
        if c["cited_doc_ids"]:
            a["cited_supported"].append(label)

    def trap(t: tuple[dict, str]) -> str:
        r, p = t
        if r[p]["abstained"]:
            return "refused"
        if not r[p]["text"].strip():
            return "unclear"
        prompt = (
            f"Abstract: {r['source_text']}\n\nQuestion: {r['question']}\n\nAnswer: {r[p]['text']}"
        )
        try:
            word = llm.generate(prompt, system=TRAP_SYSTEM).text.strip().upper().strip(".")
        except LLMBadResponse:
            return "unclear"
        return {"NOTICED": "noticed", "FELL": "fell"}.get(word, "unclear")

    traps = [(r, p) for r, p in todo if r["type"] == "trap"]
    with ThreadPoolExecutor(workers) as pool:
        for (r, p), verdict in zip(traps, pool.map(trap, traps), strict=True):
            r[p]["trap"] = verdict


def check_not_done(out: Path, step: str) -> None:
    """The test is run once: a finished result is never replaced, nor answers by a new search."""
    if not out.is_file():
        return
    result = json.loads(out.read_text(encoding="utf-8"))
    if "summary" in result:
        raise SystemExit(f"the test is finished: {out}")
    if step == "sources" and any(NEW in r for r in result["rows"]):
        raise SystemExit(f"there are answers for these sources already: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("sources", "answers", "judge"))
    parser.add_argument("--config", type=Path, default=Path("configs/arxiv/final_set.yaml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--workers", type=int, default=12, help="judge calls at a time")
    args = parser.parse_args()
    cfg = load_answer_eval_config(args.config)
    out = args.results_dir / "arxiv" / "prompt_final.json"
    check_not_done(out, args.step)

    def save(result: dict) -> None:
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")

    if args.step == "sources":
        pipe_cfg = load_config(cfg.pipeline_config)
        check_retrieval(pipe_cfg)
        result = {
            "pipeline_config": cfg.pipeline_config.as_posix(),
            "retrieval": pipe_cfg.retrieval.model_dump(),
            "rerank_model": pipe_cfg.rerank.model,
            "rows": sources(cfg, pipe_cfg),
        }
    else:
        result = json.loads(out.read_text(encoding="utf-8"))
        name = cfg.generators["local"] if args.step == "answers" else cfg.judge_llm
        llm = make_client(load_llm_config(name), Path("cache"))
        if args.step == "answers":
            answers(result["rows"], llm)
            result["generator"] = llm.model
        else:
            judge(result["rows"], llm, args.workers)
            save(result)  # hours of judging must survive an error in the summary
            result = {"judge_model": llm.model, "summary": summarize(result["rows"])} | result
            print(json.dumps(result["summary"], indent=1))
    save(result)
    print(args.step, "done:", len(result["rows"]), "questions ->", out)


if __name__ == "__main__":
    main()
