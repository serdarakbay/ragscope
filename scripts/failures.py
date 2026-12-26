"""Where do the answers go wrong? Rules first, then an LLM for what rules cannot see.

    uv run python scripts/failures.py rules     # no model: only the result files
    uv run python scripts/failures.py causes    # LLM: needs the API, the corpus and the sets

Reads the `cite-check` answers of scripts/tune_prompt.py (the prompt the server uses for the local
model), their sources and the verdicts of scripts/judge_prompts.py and scripts/judge_traps.py. Both
steps write results/arxiv/failures.json; docs/FAILURES.md explains it.
"""

import argparse
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scipy.stats import beta

from ragscope.config import load_llm_config
from ragscope.llm import LLMBadResponse, make_client

PROMPT = "cite-check"
SEED = 42
N_CONTROLS = 30
# Fixed before the LLM ran: beyond either limit the document calls the causes weak.
MIN_SAME_TWICE, MAX_CONTROLS_WITH_CAUSE = 0.8, 0.1

DIFFERENT = "answerable, answered from a different paper"
DIFFERENT_UNINDEXED = "unindexed, answered from a different paper"
TRAP = "trap, fell for it (LLM verdict)"
NO_CITATION = "claim without a citation"
NOT_SUPPORTED = "claim not supported by the cited source"
NOT_CITED = "paper in the sources, not cited"
NEEDLESS_REFUSAL = "paper in the sources, refused"
SEARCH_MISS = "paper missing, refused (search miss)"
FLAGGED = "unindexed but flagged, answered"
ASK_CAUSE = (DIFFERENT, DIFFERENT_UNINDEXED, TRAP)
EXAMPLES = (DIFFERENT, DIFFERENT_UNINDEXED, NOT_SUPPORTED, SEARCH_MISS)

CAUSES = {
    "vague question": "the question does not say enough to know which paper it means",
    "another paper answers it equally well": "the answer uses another paper than the one the "
    "question was written from, and that paper answers the question just as well",
    "similar paper mistaken for the asked one": "the question points to one paper, but the answer "
    "takes its facts from a similar one",
    "broken question": "the question cannot be answered as written, for example because it "
    "contradicts itself or contains stray text",
    "unclear": "none of these, nothing went wrong, or it cannot be told",
}
SYSTEM = (
    "You review a system that answers questions from paper abstracts. You get a question, the "
    "abstract it was written from, the numbered sources the system had, and its answer. Many "
    "answers are fine. Choose the one description that fits best. Reply with JSON only: "
    '{"reason": "<one short sentence>", "cause": "<the description\'s name>"}'
)


def upper_bound(n: int, of: int) -> float:
    """Upper end of the exact (Clopper-Pearson) 95% interval of a share."""
    return 1.0 if n == of else float(beta.ppf(0.975, n + 1, of - n))


def group_of(a: dict, context: list[str], verdict: str | None) -> str | None:
    """The rule's group of one answer, None when nothing is wrong with it."""
    if a["type"] == "trap":
        return TRAP if verdict == "fell" else None
    if a["type"] == "unindexed":
        if a["abstained"]:
            return None
        return FLAGGED if a["flagged"] else DIFFERENT_UNINDEXED
    if a["gold"] in context:
        if a["abstained"]:
            return NEEDLESS_REFUSAL
        return None if a["gold"] in a["cited"] else NOT_CITED
    return SEARCH_MISS if a["abstained"] else DIFFERENT


def by_rule(answers: list[dict], search: dict, verdicts: dict, claims: list[dict]) -> dict:
    """`search`: qid to {question, context, pool}; `claims`: judged claims of any prompt."""
    rows = []
    for a in answers:
        s = search[a["qid"]]
        group = group_of(a, s["context"], verdicts.get(a["qid"]))
        if group:
            keep = {"qid": a["qid"], "group": group, "question": s["question"]}
            rows.append(keep | {"answer": a["text"], "cited": a["cited"]})
    judged = [c for c in claims if c["prompt"] == PROMPT]
    for c in judged:
        if not c["supported"]:
            group = NOT_SUPPORTED if c["cited_doc_ids"] else NO_CITATION
            question = search[c["qid"]]["question"]
            keep = {"qid": c["qid"], "group": group, "question": question}
            rows.append(keep | {"claim": c["text"], "cited": c["cited_doc_ids"]})

    answerable = [a for a in answers if a["type"] == "answerable"]
    found = [a for a in answerable if a["gold"] in search[a["qid"]]["context"]]
    missing = [a for a in answerable if a["gold"] not in search[a["qid"]]["context"]]
    unindexed = Counter(a["flagged"] for a in answers if a["type"] == "unindexed")
    of = {
        DIFFERENT: len(answerable),
        DIFFERENT_UNINDEXED: unindexed[False],
        TRAP: sum(a["type"] == "trap" for a in answers),
        NO_CITATION: len(judged),
        NOT_SUPPORTED: len(judged),
        NOT_CITED: len(found),
        NEEDLESS_REFUSAL: len(found),
        SEARCH_MISS: len(answerable),
        FLAGGED: unindexed[True],
    }
    n = Counter(r["group"] for r in rows)
    in_pool = sum(a["gold"] in search[a["qid"]]["pool"] for a in missing)
    rng = random.Random(SEED)
    examples = {}
    for group in EXAMPLES:
        if members := [r for r in rows if r["group"] == group]:
            examples[group] = rng.choice(members)["qid"]
    return {
        "prompt": PROMPT,
        "n_questions": len(answers),
        "counts": {
            g: {"n": n[g], "of": d, "upper_95": round(upper_bound(n[g], d), 4)}
            for g, d in of.items()
        },
        "missing_paper": {"rank 6 to 10": in_pool, "not in the first 10": len(missing) - in_pool},
        "examples": examples,
        "rows": rows,
    }


def pick_controls(answers: list[dict], claims: list[dict], n: int) -> list[dict]:
    """Answers that cite the right paper and have no claim the judge rejected."""
    rejected = {c["qid"] for c in claims if c["prompt"] == PROMPT and not c["supported"]}
    right = [
        a
        for a in answers
        if a["type"] == "answerable"
        and not a["abstained"]
        and a["gold"] in a["cited"]
        and a["qid"] not in rejected
    ]
    right.sort(key=lambda a: a["qid"])
    return random.Random(SEED).sample(right, min(n, len(right)))


def cause_prompt(
    question: str, answer: str, context: list[str], docs: dict, asked: str, turned: bool
) -> str:
    """`docs`: paper id to title and abstract; `asked`: the abstract behind the question."""
    names = list(CAUSES)[::-1] if turned else list(CAUSES)
    sources = "\n\n".join(f"[{i}] {docs[d]}" for i, d in enumerate(context, start=1))
    options = "\n".join(f"- {name}: {CAUSES[name]}" for name in names)
    return (
        f"Question: {question}\n\nWritten from this abstract:\n{asked}\n\n"
        f"Sources the system had:\n\n{sources}\n\nAnswer: {answer}\n\nDescriptions:\n{options}"
    )


def parse_cause(reply: str) -> dict:
    """{cause, reason}; cause is None when the reply names none of CAUSES."""
    try:
        data = json.loads(reply[reply.index("{") : reply.rindex("}") + 1])
    except ValueError:
        return {"cause": None, "reason": reply}
    cause = str(data.get("cause")).strip().lower()
    return {"cause": cause if cause in CAUSES else None, "reason": str(data.get("reason", ""))}


def ask(llm, prompt: str) -> dict:
    try:
        return parse_cause(llm.generate(prompt, system=SYSTEM).text)
    except LLMBadResponse as e:
        return {"cause": None, "reason": str(e)}


def summarize_causes(rows: list[dict]) -> dict:
    """A cause counts only when the LLM gave it in both orders of the options."""
    groups: dict[str, Counter] = {}
    for r in rows:
        same = r["first"]["cause"] is not None and r["first"]["cause"] == r["second"]["cause"]
        cause = r["first"]["cause"] if same else "no stable cause"
        groups.setdefault(r["group"], Counter())[cause] += 1
    stable = len(rows) - sum(c["no stable cause"] for c in groups.values())
    controls = groups.get("control", Counter())
    with_cause = controls.total() - controls["unclear"] - controls["no stable cause"]
    return {
        "same_twice": {"n": stable, "of": len(rows)},
        "groups": {g: dict(c) for g, c in groups.items()},
        "controls_with_a_cause": {"n": with_cause, "of": controls.total()},
        "weak": stable < MIN_SAME_TWICE * len(rows)
        or with_cause > MAX_CONTROLS_WITH_CAUSE * controls.total(),
    }


def save(path: Path, step: str, result: dict) -> None:
    """Replace one step's part of the file and keep the other's."""
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    new = old | {step: result}
    ordered = {k: new[k] for k in ("rules", "causes") if k in new}
    path.write_text(json.dumps(ordered, indent=1), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("rules", "causes"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--llm-config", type=Path, default=Path("configs/llm/gemini-flash-lite.yaml")
    )
    parser.add_argument("--sets-dir", type=Path, default=Path("data/processed/arxiv"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    arxiv = args.results_dir / "arxiv"

    def load(name: str) -> dict:
        return json.loads((arxiv / name).read_text(encoding="utf-8"))

    answers = load("prompt_tuning.json")["answers"][PROMPT]
    claims = load("prompt_judge.json")["claims"]
    verdicts = load("prompt_traps.json")["prompts"][PROMPT]["verdicts"]
    search = {
        r["qid"]: {"question": r["question"]} | {k: r["single"][k] for k in ("context", "pool")}
        for split in ("calib", "test")
        for r in load(f"agent__{split}.json")["rows"]
    }
    rules = by_rule(answers, search, verdicts, claims)
    if args.step == "rules":
        save(arxiv / "failures.json", "rules", rules)
        for group, c in rules["counts"].items():
            print(f"{c['n']:3} of {c['of']:3}  (95% upper bound {c['upper_95']:.1%})  {group}")
        print(rules["missing_paper"], rules["examples"])
        return

    rows = [(r["qid"], r["group"], r["answer"]) for r in rules["rows"] if r["group"] in ASK_CAUSE]
    rows += [(a["qid"], "control", a["text"]) for a in pick_controls(answers, claims, N_CONTROLS)]
    asked = {}
    for name in ("answer", "calib"):
        for line in (args.sets_dir / f"{name}_set.jsonl").read_text("utf-8").splitlines():
            item = json.loads(line)
            asked[item["qid"]] = item["source_text"]
    need = {d for qid, _, _ in rows for d in search[qid]["context"]}
    docs = {}
    with open(args.sets_dir / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            if p["id"] in need:
                docs[p["id"]] = f"{p['title']}\n{p['abstract']}"
    llm = make_client(load_llm_config(args.llm_config), Path("cache"))

    def label(row: tuple[str, str, str]) -> dict:
        qid, group, text = row
        s = search[qid]
        first, second = (
            ask(llm, cause_prompt(s["question"], text, s["context"], docs, asked[qid], turned))
            for turned in (False, True)
        )
        return {"qid": qid, "group": group, "first": first, "second": second}

    with ThreadPoolExecutor(args.workers) as pool:
        labelled = list(pool.map(label, rows))
    summary = summarize_causes(labelled)
    save(arxiv / "failures.json", "causes", {"model": llm.model} | summary | {"rows": labelled})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
