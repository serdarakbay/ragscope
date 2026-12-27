"""The same questions with and without the papers: are the answers right? (EVAL_PROTOCOL.md, 11)

    python scripts/no_retrieval.py answers   # local LLM server and the free Gemini tier
    python scripts/no_retrieval.py check     # is the judge good enough? planted errors first
    python scripts/no_retrieval.py judge     # only if it is; run once

The answers with retrieval are the stored `cite-check` answers of prompt_final.json. Arms, prompts,
rule: docs/superpowers/specs/2026-12-27-no-retrieval-baseline-design.md.
"""

import argparse
import json
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from confirm_prompt import compare
from judge_probe import alter

from ragscope.config import load_llm_config
from ragscope.eval.stats import paired_randomization_test
from ragscope.generate.answer import answer_question, is_abstention
from ragscope.llm import LLMBadResponse, make_client

SEED, N_PLANTED = 42, 50  # planted errors of each of the two kinds, and right answers
ARMS = ("rag", "no_retrieval", "strong_no_retrieval")
VERDICTS = ("correct", "wrong", "none", "unreadable")
UNKNOWN = "I do not know"
ASK = (
    "Answer the question about a research paper from your own knowledge, in at most three "
    f"sentences. If you do not know the answer, reply exactly: {UNKNOWN}."
)
JUDGE = (
    "You grade an answer to a question about a research paper. You get the paper's abstract, the "
    "question and the answer. Reply CORRECT if the answer gives the main fact that the abstract "
    "gives for this question and contradicts nothing in the abstract. Details that the abstract "
    "does not mention do not matter. Reply WRONG if the answer gives something else. Compare every "
    "number, name and direction in the answer with the abstract: one that contradicts it makes the "
    "answer WRONG, even in a side detail. Reply NONE if the answer does not "
    "answer the question or says that it cannot. Reply with one word."
)
LIST_NUMBER = re.compile(r"^\s*\d+\.\s+", re.MULTILINE)
CITATION = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")
VAGUE = re.compile(
    r"the (proposed|presented|suggested|new|introduced) (method|approach|model|framework|system)"
    r"|this (study|paper|work|research)",
    re.IGNORECASE,
)


def grade(llm, items: list[dict], workers: int) -> list[str]:
    """One verdict per {question, source_text, text}, asked in a seeded random order."""

    def verdict(item: dict) -> str:
        text = CITATION.sub("", item["text"]).strip()
        if not text or is_abstention(text) or UNKNOWN.lower() in text.lower():
            return "none"
        prompt = (
            f"Abstract: {item['source_text']}\n\nQuestion: {item['question']}\n\nAnswer: {text}"
        )
        try:
            word = llm.generate(prompt, system=JUDGE).text.strip().strip(".").lower()
        except LLMBadResponse:
            return "unreadable"
        return word if word in VERDICTS[:3] else "unreadable"

    order = random.Random(SEED).sample(range(len(items)), len(items))
    with ThreadPoolExecutor(workers) as pool:
        found = dict(zip(order, pool.map(lambda i: verdict(items[i]), order), strict=True))
    return [found[i] for i in range(len(items))]


def plant_answers(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    """`n` answers with one number or direction changed, and `n` that belong to another question."""
    planted, rest = [], []
    for r in rng.sample(rows, len(rows)):
        text = CITATION.sub("", r["text"])
        changed = alter(LIST_NUMBER.sub("", text)) if len(planted) < n else None
        if changed:
            planted.append(r | {"kind": "altered", "text": changed})
        else:
            rest.append(r | {"text": text})
    if len(planted) < n or len(rest) < n + 1:
        raise SystemExit("not enough answers to plant errors in")
    texts = [r["text"] for r in rest[1 : n + 1]]
    planted += [
        r | {"kind": "other question", "text": t} for r, t in zip(rest[:n], texts, strict=True)
    ]
    return planted


def judge_passes(planted: list[str], right: list[str]) -> bool:
    return sum(v in ("wrong", "none") for v in planted) >= 0.9 * len(planted) and right.count(
        "correct"
    ) >= 0.9 * len(right)


def summarize(rows: list[dict]) -> dict:
    def arms(chosen: list[dict]) -> dict:
        counts = {a: Counter(r["verdicts"][a] for r in chosen) for a in ARMS}
        return {a: {v: c[v] for v in VERDICTS} for a, c in counts.items()}

    rag, base, strong = ([float(r["verdicts"][a] == "correct") for r in rows] for a in ARMS)
    primary = compare(rag, base)
    primary["p"] = paired_randomization_test(rag, base)
    missing = [r for r in rows if r["gold"] not in [s["doc_id"] for s in r["sources"]]]
    vague = [r for r in rows if VAGUE.search(r["question"])]
    return {
        "primary": primary,
        "retrieval_helps": primary["difference"]["ci_low"] > 0,
        "against_the_stronger_model": compare(rag, strong),
        "arms": arms(rows),
        "paper_missing": {"n": len(missing)} | arms(missing),
        "vague": {"n": len(vague)} | arms(vague),
    }


def confirm_rows(results: Path, sets: Path) -> list[dict]:
    """Stored answers to questions of the confirmation set that cite the right paper."""
    items = {}
    for line in (sets / "confirm_set.jsonl").read_text(encoding="utf-8").splitlines():
        i = json.loads(line)
        items[i["qid"]] = i
    stored = json.loads((results / "agent__confirm.json").read_text(encoding="utf-8"))["rows"]
    return [
        {k: items[r["qid"]][k] for k in ("qid", "gold", "question", "source_text")}
        | {"text": r["single"]["text"]}
        for r in stored
        if r["type"] == "answerable"
        and not r["single"]["abstained"]
        and r["gold"] in r["single"]["cited"]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("answers", "check", "judge"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--sets-dir", type=Path, default=Path("data/processed/arxiv"))
    parser.add_argument("--configs", type=Path, default=Path("configs/llm"))
    parser.add_argument("--workers", type=int, default=12, help="judge calls at a time")
    args = parser.parse_args()
    arxiv = args.results_dir / "arxiv"
    out = arxiv / "no_retrieval.json"
    result = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
    if "summary" in result or (args.step != "judge" and "check" in result):
        raise SystemExit(f"this step is finished: {out}")

    def client(name: str):
        return make_client(load_llm_config(args.configs / f"{name}.yaml"), Path("cache"))

    def save() -> None:
        out.write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")

    if args.step == "answers":
        final = json.loads((arxiv / "prompt_final.json").read_text(encoding="utf-8"))
        rows = [r for r in final["rows"] if r["type"] == "answerable"]
        texts = {"rag": [r["cite-check"]["text"] for r in rows]}
        models = {"rag": final["generator"]}
        for arm, name in zip(ARMS[1:], ("vllm", "gemini-flash-lite"), strict=True):
            llm = client(name)
            texts[arm] = [llm.generate(r["question"], system=ASK).text for r in rows]
            models[arm] = llm.model
            print(arm, "answered", len(rows), flush=True)
        # The right answers for the check of the judge: the strong model with the right abstract.
        others = random.Random(SEED).sample(confirm_rows(arxiv, args.sets_dir), N_PLANTED)
        right = [
            r
            | {
                "text": answer_question(
                    llm,
                    r["question"],
                    [{"doc_id": r["gold"], "title": "", "text": r["source_text"]}],
                ).text
            }
            for r in others
        ]
        result = {
            "models": models,
            "right_answers": right,
            "rows": [
                {k: r[k] for k in ("qid", "gold", "question", "source_text")}
                | {"sources": [{"doc_id": s["doc_id"]} for s in r["sources"]]}
                | {"answers": {a: texts[a][i] for a in ARMS}}
                for i, r in enumerate(rows)
            ],
        }
    else:
        llm = client("gemma-judge")
    if args.step == "check":
        planted = plant_answers(confirm_rows(arxiv, args.sets_dir), N_PLANTED, random.Random(SEED))
        verdicts = grade(llm, planted + result["right_answers"], args.workers)
        errors, right = verdicts[: len(planted)], verdicts[len(planted) :]
        result["check"] = {
            "judge_model": llm.model,
            "passes": judge_passes(errors, right),
            "altered": Counter(errors[:N_PLANTED]),
            "other question": Counter(errors[N_PLANTED:]),
            "right": Counter(right),
            "planted": [
                {k: p[k] for k in ("qid", "kind", "text")} | {"verdict": v}
                for p, v in zip(planted, errors, strict=True)
            ],
            "right_verdicts": right,
        }
        print(
            json.dumps(
                {k: v for k, v in result["check"].items() if "_" not in k and k != "planted"}
            )
        )  # noqa: E501
    if args.step == "judge":
        if not result.get("check", {}).get("passes"):
            raise SystemExit("the judge has not passed its check: no score is made")
        rows = result["rows"]
        items = [r | {"text": r["answers"][a]} for r in rows for a in ARMS]
        verdicts = iter(grade(llm, items, args.workers))
        for r in rows:
            r["verdicts"] = {a: next(verdicts) for a in ARMS}
        save()
        result = {"summary": summarize(rows)} | result
        print(json.dumps(result["summary"], indent=1))
    save()
    print(args.step, "done ->", out)


if __name__ == "__main__":
    main()
