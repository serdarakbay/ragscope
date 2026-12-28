"""May the paper that was asked for be missing? Three signals for a warning.

    uv run python scripts/source_check.py llm used      # answers and two checks: local LLM server
    uv run python scripts/source_check.py rerank used   # Qwen3-Reranker: GPU, no server
    uv run python scripts/source_check.py decide used   # the rule
    ... then the same three with `reused --signal <winner>` for the 297 questions, once

Rule: the source check design doc. No search runs here: the sources are the stored ones of the
single search.
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scipy.stats import fisher_exact

from ragscope.config import load_llm_config
from ragscope.data.arxiv import ARXIV_DIR
from ragscope.generate.answer import answer_question
from ragscope.llm import make_client

CHECK_SYSTEM = "You compare a question with one paper abstract. Reply with yes or no only."
CHECK = (
    "Does the abstract below answer exactly this question, about the same method, data and "
    "setting? Say no if it only treats a similar topic.\n\nQuestion: {question}\n\n"
    "Title: {title}\nAbstract: {text}"
)
DETAILS_SYSTEM = "You compare a question with one paper abstract. Follow the format exactly."
DETAILS = (
    "List the specific things the question asks about (method, task, data, setting), at most "
    "four, one per line. After each write | present if the abstract below treats that very thing, "
    "or | missing if it does not. Write nothing else.\n\nQuestion: {question}\n\n"
    "Title: {title}\nAbstract: {text}"
)
SIGNALS = ("check", "details", "reranker")
MAX_FALSE, MIN_CAUGHT = 0.03, 0.5


def outcome(row: dict) -> str:
    """`right`: cites the paper asked for. `different`: answered although that paper is missing."""
    if row["abstained"] or not row["cited"]:
        return "none"
    if row["type"] == "answerable":
        return "right" if row["gold"] in row["cited"] else "different"
    return "different" if row["type"] == "unindexed" and not row["flagged"] else "other"


def says_no(reply: str) -> bool:
    return reply.strip().lower().startswith("no")


def misses(reply: str) -> bool:
    """At least one detail is marked missing. A reply without a mark counts as nothing missing."""
    return re.search(r"\|\s*missing\b", reply, flags=re.IGNORECASE) is not None


def cut_for(right: list[float]) -> float:
    """The highest cut below which at most 3% of the right answers fall."""
    ordered = sorted(right)
    return ordered[int(len(ordered) * MAX_FALSE)]


def warns(row: dict, signal: str, cut: float | None) -> bool:
    if signal == "check":
        return all(says_no(s) for s in row["check"].values())
    if signal == "details":
        return all(misses(s) for s in row["details"].values())
    return row["reranker"] < cut


def grade(rows: list[dict], signal: str, cut: float | None = None) -> dict:
    by = {
        k: [warns(r, signal, cut) for r in rows if outcome(r) == k]
        for k in ("different", "right", "other")
    }
    caught, false = sum(by["different"]), sum(by["right"])
    n_diff, n_right = len(by["different"]), len(by["right"])
    if n_diff and n_right:
        p = fisher_exact(
            [[caught, n_diff - caught], [false, n_right - false]], alternative="greater"
        ).pvalue
    else:
        p = 1.0
    return {
        "warned_different": [caught, len(by["different"])],
        "warned_right": [false, len(by["right"])],
        "warned_other": [sum(by["other"]), len(by["other"])],
        "cut": cut,
        "p": float(p),
        "passes": caught >= MIN_CAUGHT * len(by["different"])
        and false <= MAX_FALSE * len(by["right"]),
    }


def winner(grades: dict[str, dict]) -> str | None:
    ok = [s for s, g in grades.items() if g["passes"]]
    return max(
        ok,
        key=lambda s: (grades[s]["warned_different"][0], -grades[s]["warned_right"][0]),
        default=None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("llm", "rerank", "decide"))
    parser.add_argument("questions", choices=("used", "reused"))
    parser.add_argument("--signal", choices=SIGNALS, help="for reused: the winner")
    parser.add_argument("--llm-config", type=Path, default=Path("configs/llm/vllm.yaml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.questions == "reused" and args.signal is None:
        parser.error("the reused questions are for one signal: --signal")
    arxiv = args.results_dir / "arxiv"
    out = arxiv / f"source_check_{args.questions}.json"

    if args.step == "decide":
        result = json.loads(out.read_text(encoding="utf-8"))
        rows = [r for r in result["rows"] if outcome(r) != "none"]
        if args.questions == "used":
            cut = cut_for([r["reranker"] for r in rows if outcome(r) == "right"])
            grades = {s: grade(rows, s, cut if s == "reranker" else None) for s in SIGNALS}
            result |= {"grades": grades, "winner": winner(grades)}
        else:
            used = json.loads((arxiv / "source_check_used.json").read_text(encoding="utf-8"))
            if used["winner"] != args.signal:
                raise SystemExit(f"the winner on the used questions is {used['winner']}")
            g = grade(rows, args.signal, used["grades"][args.signal]["cut"])
            result |= {"grades": {args.signal: g}}
            result["show_warning"] = g["passes"] and g["p"] < 0.05
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        return

    splits = ("calib", "test") if args.questions == "used" else ("confirm",)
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

    if args.step == "llm":
        llm = make_client(load_llm_config(args.llm_config), Path("cache"))
        wanted = [s for s in ("check", "details") if args.signal in (None, s)]

        def look(r: dict) -> dict:
            sources = [docs[d] for d in r["single"]["context"]]
            a = answer_question(llm, r["question"], sources, version="cite-check")
            row = {k: r[k] for k in ("qid", "type", "gold", "flagged", "question")}
            row |= {"abstained": a.abstained, "cited": a.cited_doc_ids, "seconds": {}}
            for name in wanted:
                system, prompt = (
                    (CHECK_SYSTEM, CHECK) if name == "check" else (DETAILS_SYSTEM, DETAILS)
                )
                row[name], row["seconds"][name] = {}, 0.0
                for d in [] if a.abstained else a.cited_doc_ids:
                    text = prompt.format(
                        question=r["question"], title=docs[d]["title"], text=docs[d]["text"]
                    )
                    reply = llm.generate(text, system=system)
                    row[name][d] = reply.text
                    row["seconds"][name] += reply.seconds
            return row

        with ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(look, questions))
    else:
        import torch
        from sentence_transformers import CrossEncoder
        from try_models import RERANKER, TASK

        rows = json.loads(out.read_text(encoding="utf-8"))["rows"]
        model = CrossEncoder(
            RERANKER,
            local_files_only=True,
            max_length=1024,
            prompts={"papers": TASK},
            default_prompt_name="papers",
            model_kwargs={"dtype": torch.float16},
        )
        pairs = [(n, d) for n, r in enumerate(rows) if not r["abstained"] for d in r["cited"]]
        scores = model.predict(
            [
                (rows[n]["question"], f"Title: {docs[d]['title']}\n\nAbstract: {docs[d]['text']}")
                for n, d in pairs
            ],
            batch_size=16,
        )
        for (n, _), score in zip(pairs, scores, strict=True):
            rows[n]["reranker"] = max(rows[n].get("reranker", float("-inf")), float(score))
    out.write_text(json.dumps({"rows": rows}, indent=1), encoding="utf-8")
    print(args.step, args.questions, len(rows), "questions ->", out)


if __name__ == "__main__":
    main()
