"""Is the sentence shown under a citation the right one? (rule: the evidence sentence design doc)

    uv run python scripts/evidence_quality.py    # Gemma judge (free API) and the dense model

One set of labels, a verdict for every sentence of the cited abstracts, scores all ways of choosing.
Replies are cached, so a stopped run goes on.
"""

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ragscope.config import load_llm_config
from ragscope.data.arxiv import ARXIV_DIR
from ragscope.eval.faithfulness import judge_claim
from ragscope.generate.evidence import MIN_SCORE, claims, spans
from ragscope.llm import make_client
from ragscope.retrieve.dense import DenseEncoder

MODEL, SEED, TARGET = "BAAI/bge-base-en-v1.5", 42, 0.9


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 3 or w.isdigit()}


def shared(claim: str, sentence: str) -> float:
    return len(words(claim) & words(sentence)) / max(len(words(claim)), 1)


def summarize(items: list[dict]) -> dict:
    """`items`: per claim the `labels` of its sentences, the `dense` and `shared` scores, and
    whether the `title` alone supports it."""
    usable = [i for i in items if not i["title"]]
    single = [i for i in usable if any(i["labels"])]

    def right(chosen: list[dict], key: str) -> float:
        return sum(i["labels"][i[key].index(max(i[key]))] for i in chosen) / max(len(chosen), 1)

    return {
        "claims": len(items),
        "title_is_enough": len(items) - len(usable),
        "needs_more_than_one": len(usable) - len(single),
        "right_sentence": {
            "dense model": right(usable, "dense"),
            "shared words": right(usable, "shared"),
            "random": sum(sum(i["labels"]) / len(i["labels"]) for i in usable)
            / max(len(usable), 1),
        },
        "right_sentence_if_there_is_one": {
            "dense model": right(single, "dense"),
            "shared words": right(single, "shared"),
        },
    }


def minimum(items: list[dict]) -> float | None:
    """The lowest cut at which TARGET of the shown sentences are right."""
    best = [(max(i["dense"]), i["labels"][i["dense"].index(max(i["dense"]))]) for i in items]
    for cut in sorted({s for s, _ in best}):
        shown = [ok for s, ok in best if s >= cut]
        if sum(shown) >= TARGET * len(shown):
            return cut
    return None


def at_cut(items: list[dict], cut: float) -> dict:
    shown = [i for i in items if max(i["dense"]) >= cut]
    ok = sum(i["labels"][i["dense"].index(max(i["dense"]))] for i in shown)
    return {"shown": len(shown), "of": len(items), "right": ok / max(len(shown), 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--llm-config", type=Path, default=Path("configs/llm/gemma-judge.yaml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--n", type=int, default=60, help="questions")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    arxiv = args.results_dir / "arxiv"
    answers = json.loads((arxiv / "prompt_tuning.json").read_text(encoding="utf-8"))["answers"]
    context = {
        r["qid"]: r["single"]["context"]
        for split in ("calib", "test")
        for r in json.loads((arxiv / f"agent__{split}.json").read_text(encoding="utf-8"))["rows"]
    }
    rng = random.Random(SEED)
    rows = [r for r in answers["cite-check"] if r["type"] == "answerable" and not r["abstained"]]
    rng.shuffle(rows)  # the first n of one order, so a larger n keeps the earlier questions
    picked = []
    for r in rows:
        found = claims(r["text"], len(context[r["qid"]]))
        if found and len(picked) < args.n:
            _, n, text = random.Random(f"{SEED}:{r['qid']}").choice(found)
            picked.append({"qid": r["qid"], "claim": text, "doc_id": context[r["qid"]][n - 1]})
    need = {p["doc_id"] for p in picked}
    docs = {}
    with open(ARXIV_DIR / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            if p["id"] in need:
                docs[p["id"]] = (p["title"], p["abstract"])

    llm = make_client(load_llm_config(args.llm_config), Path("cache"))

    def judge(jobs: list[tuple[str, str]]) -> list[bool]:
        with ThreadPoolExecutor(args.workers) as pool:
            return [v is True for v in pool.map(lambda j: judge_claim(llm, *j), jobs)]

    whole = judge([(p["claim"], "\n".join(docs[p["doc_id"]])) for p in picked])
    items = [p for p, ok in zip(picked, whole, strict=True) if ok]
    for item, ok in zip(
        items, judge([(i["claim"], docs[i["doc_id"]][0]) for i in items]), strict=True
    ):
        item["title"] = ok
    encoder = DenseEncoder(MODEL)
    jobs = []
    for item in items:
        title, abstract = docs[item["doc_id"]]
        parts = [abstract[s:e] for s, e in spans(abstract)]
        vectors = encoder.encode_passages([item["claim"], *parts])
        item["dense"] = [float(v @ vectors[0]) for v in vectors[1:]]
        item["shared"] = [shared(item["claim"], p) for p in parts]
        jobs += [(item["claim"], f"{title}\n{p}") for p in parts]
    print(f"{len(items)} of {len(picked)} claims accepted, {len(jobs)} sentences", flush=True)
    verdicts = iter(judge(jobs))
    for item in items:
        item["labels"] = [next(verdicts) for _ in item["dense"]]

    result = summarize(items)
    usable = [i for i in items if not i["title"]]
    cut = minimum(usable[::2])
    result["minimum"] = {
        "now": at_cut(usable[1::2], MIN_SCORE) | {"cut": MIN_SCORE},
        "chosen": None if cut is None else at_cut(usable[1::2], cut) | {"cut": cut},
    }
    print(json.dumps(result, indent=1))
    out = arxiv / "evidence_quality.json"
    out.write_text(json.dumps(result | {"items": items}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
