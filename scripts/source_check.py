"""Does the cited paper answer this question? A second look by the local model.

    uv run python scripts/source_check.py used       # the 445 stored answers
    uv run python scripts/source_check.py reused     # the 297 confirmation questions, once

Rule: the source check design doc. Needs the local LLM server; no search runs here, the sources are
the stored ones of the single search.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scipy.stats import binomtest

from ragscope.config import load_llm_config
from ragscope.data.arxiv import ARXIV_DIR
from ragscope.generate.answer import answer_question
from ragscope.llm import make_client

SYSTEM = "You compare a question with one paper abstract. Reply with yes or no only."
PROMPT = (
    "Does the abstract below answer exactly this question, about the same method, data and "
    "setting? Say no if it only treats a similar topic.\n\nQuestion: {question}\n\nTitle: {title}\n"
    "Abstract: {text}"
)
MIN_REMOVED, MAX_LOST = 0.5, 0.03


def outcome(row: dict) -> str:
    """`right`: cites the paper asked for. `different`: answered although that paper is missing."""
    if row["abstained"] or not row["cited"]:
        return "none"
    if row["type"] == "answerable":
        return "right" if row["gold"] in row["cited"] else "different"
    return "different" if row["type"] == "unindexed" and not row["flagged"] else "other"


def summarize(rows: list[dict]) -> dict:
    """`rows` with `refused_now`: the check said no to every cited paper."""
    by = {
        k: [r["refused_now"] for r in rows if outcome(r) == k]
        for k in ("right", "different", "other")
    }
    removed, lost = sum(by["different"]), sum(by["right"])
    test = binomtest(removed, removed + lost, 0.5).pvalue if removed + lost else 1.0
    return {
        "n": {k: len(v) for k, v in by.items()},
        "removed_different": removed,
        "lost_right": lost,
        "refused_other": sum(by["other"]),
        "share_removed": removed / max(len(by["different"]), 1),
        "share_lost": lost / max(len(by["right"]), 1),
        "p": float(test),
        "meets_rule": removed >= MIN_REMOVED * len(by["different"])
        and lost <= MAX_LOST * len(by["right"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("used", "reused"))
    parser.add_argument("--llm-config", type=Path, default=Path("configs/llm/vllm.yaml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    arxiv = args.results_dir / "arxiv"
    splits = ("calib", "test") if args.step == "used" else ("confirm",)
    questions = [
        r
        for s in splits
        for r in json.loads((arxiv / f"agent__{s}.json").read_text(encoding="utf-8"))["rows"]
    ]
    need = {d for r in questions for d in r["single"]["context"]}
    docs = {}
    with open(ARXIV_DIR / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            if p["id"] in need:
                docs[p["id"]] = {"doc_id": p["id"], "title": p["title"], "text": p["abstract"]}
    llm = make_client(load_llm_config(args.llm_config), Path("cache"))

    def look(r: dict) -> dict:
        sources = [docs[d] for d in r["single"]["context"]]
        a = answer_question(llm, r["question"], sources, version="cite-check")
        row = {k: r[k] for k in ("qid", "type", "gold", "flagged")}
        row |= {"abstained": a.abstained, "cited": a.cited_doc_ids, "says": {}, "seconds": 0.0}
        for d in [] if a.abstained else a.cited_doc_ids:
            prompt = PROMPT.format(
                question=r["question"], title=docs[d]["title"], text=docs[d]["text"]
            )
            reply = llm.generate(prompt, system=SYSTEM)
            row["says"][d] = reply.text.strip().lower()[:20]
            row["seconds"] += reply.seconds
        # An unreadable reply keeps the answer.
        said = row["says"].values()
        row["refused_now"] = bool(said) and all(s.startswith("no") for s in said)
        return row

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(look, questions))
    result = summarize(rows)
    checked = [r["seconds"] for r in rows if r["says"]]
    result["mean_seconds"] = sum(checked) / max(len(checked), 1)
    print(json.dumps(result, indent=1))
    out = arxiv / f"source_check_{args.step}.json"
    out.write_text(json.dumps(result | {"rows": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
