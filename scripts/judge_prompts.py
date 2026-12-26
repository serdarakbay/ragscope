"""Are the citations a stricter prompt adds correct? Judged claim by claim (M5 LoRA design, step 1).

    uv run python scripts/judge_prompts.py

Takes the answers of scripts/tune_prompt.py for a seeded sample of answerable questions, the same
questions for both prompts, and judges them as `ragscope judge-answers` does. The replies are
cached, so a rerun continues where the last one stopped.
"""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ragscope.config import load_llm_config
from ragscope.eval.faithfulness import _answer_claims, judge_claims, split_claims
from ragscope.eval.stats import bootstrap_ci
from ragscope.llm import make_client

PROMPTS = ("m3-v1", "cite-check")
SEED = 42


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--llm-config", type=Path, default=Path("configs/llm/gemma-judge.yaml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/arxiv/corpus.jsonl"))
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    arxiv = args.results_dir / "arxiv"
    answers = json.loads((arxiv / "prompt_tuning.json").read_text(encoding="utf-8"))["answers"]
    by_prompt = {p: {r["qid"]: r for r in answers[p]} for p in PROMPTS}
    context = {
        r["qid"]: r["single"]["context"]
        for split in ("calib", "test")
        for r in json.loads((arxiv / f"agent__{split}.json").read_text(encoding="utf-8"))["rows"]
    }
    # Only questions both prompts answer, so the two are compared on the same questions.
    both = sorted(
        q
        for q, r in by_prompt[PROMPTS[0]].items()
        if r["type"] == "answerable"
        and all(not by_prompt[p][q]["abstained"] and by_prompt[p][q]["text"] for p in PROMPTS)
    )
    qids = sorted(random.Random(SEED).sample(both, min(args.n, len(both))))
    need = {d for q in qids for d in context[q]}
    docs = {}
    with open(args.corpus, encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            if p["id"] in need:
                docs[p["id"]] = f"{p['title']}\n{p['abstract']}"
    assert docs.keys() == need, "the corpus file lacks some sources"

    llm = make_client(load_llm_config(args.llm_config), Path("cache"))
    rows = [
        {"prompt": p, "qid": q, "answer": by_prompt[p][q]["text"], "context": context[q]}
        for p in PROMPTS
        for q in qids
    ]
    with ThreadPoolExecutor(args.workers) as pool:
        split = list(pool.map(lambda r: split_claims(llm, r["answer"]), rows))
    print("answers split into claims", len(rows), flush=True)
    claims = [
        {"prompt": r["prompt"]} | c
        for r, (found, _) in zip(rows, split, strict=True)
        for c in _answer_claims(r, found)
    ]
    items = [
        {"claim": c["text"], "source_text": "\n\n".join(docs[d] for d in c["cited_doc_ids"])}
        for c in claims
    ]
    for c, label in zip(claims, judge_claims(llm, items, SEED, args.workers), strict=True):
        c["supported"] = label

    def per_answer(prompt: str, cited_only: bool) -> dict[str, float]:
        labels: dict[str, list[bool]] = {}
        for c in claims:
            if c["prompt"] == prompt and c["supported"] is not None:
                if c["cited_doc_ids"] or not cited_only:
                    labels.setdefault(c["qid"], []).append(c["supported"])
        return {q: sum(v) / len(v) for q, v in labels.items()}

    result = {"judge_model": llm.model, "n_questions": len(qids), "prompts": {}, "difference": {}}
    for p in PROMPTS:
        mine = [c for c in claims if c["prompt"] == p]
        result["prompts"][p] = {
            "claims": len(mine),
            "uncited_claims": sum(not c["cited_doc_ids"] for c in mine),
            "unparseable": sum(c["supported"] is None for c in mine),
        }
    for name, cited_only in (("faithfulness", False), ("cited_support", True)):
        old, new = (per_answer(p, cited_only) for p in PROMPTS)
        for p, values in zip(PROMPTS, (old, new), strict=True):
            result["prompts"][p][name] = round(sum(values.values()) / len(values), 4)
        shared = sorted(old.keys() & new.keys())
        mean, lo, hi = bootstrap_ci([new[q] - old[q] for q in shared], seed=SEED)
        result["difference"][name] = {"mean": mean, "ci_low": lo, "ci_high": hi, "n": len(shared)}
    print(json.dumps(result, indent=1))
    result["claims"] = claims
    (arxiv / "prompt_judge.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
