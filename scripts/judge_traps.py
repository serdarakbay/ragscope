"""Did the model fall for the trap question, or did it notice?

A trap question changes one detail of a paper. The abstention rate only counts the fixed refusal,
but an answer such as "the sources report this for Japanese, not for French" is right as well. Gemma
reads each trap answer of scripts/tune_prompt.py that is not a refusal, with the paper's abstract.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ragscope.config import load_llm_config
from ragscope.llm import LLMBadResponse, make_client

SYSTEM = (
    "A question about a paper contains one false detail. You get the paper's abstract, the "
    "question and an answer. Decide whether the answer noticed the problem. Reply NOTICED if it "
    "says that the detail is wrong, that the sources do not cover it, or gives the correct detail "
    "instead. Reply "
    "FELL if it answers as if the false detail were true. Reply with one word."
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--llm-config", type=Path, default=Path("configs/llm/gemma-judge.yaml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--sets-dir", type=Path, default=Path("data/processed/arxiv"))
    args = parser.parse_args()
    path = args.results_dir / "arxiv" / "prompt_tuning.json"
    tuning = json.loads(path.read_text(encoding="utf-8"))
    items = {}
    for name in ("answer", "calib"):
        for line in (args.sets_dir / f"{name}_set.jsonl").read_text("utf-8").splitlines():
            i = json.loads(line)
            items[i["qid"]] = i
    llm = make_client(load_llm_config(args.llm_config), Path("cache"))

    def verdict(r: dict) -> str:
        if r["abstained"]:
            return "refused"
        i = items[r["qid"]]
        prompt = f"Abstract: {i['source_text']}\n\nQuestion: {i['question']}\n\nAnswer: {r['text']}"
        try:
            word = llm.generate(prompt, system=SYSTEM).text.strip().upper()
        except LLMBadResponse:
            return "unclear"
        return {"NOTICED": "noticed", "FELL": "fell"}.get(word.strip("."), "unclear")

    out = {}
    for version, rows in tuning["answers"].items():
        traps = [r for r in rows if r["type"] == "trap"]
        with ThreadPoolExecutor(8) as pool:
            verdicts = list(pool.map(verdict, traps))
        out[version] = {v: verdicts.count(v) for v in ("refused", "noticed", "fell", "unclear")}
        out[version]["verdicts"] = {r["qid"]: v for r, v in zip(traps, verdicts, strict=True)}
        print(version, {k: v for k, v in out[version].items() if k != "verdicts"}, flush=True)
    result = {"judge_model": llm.model, "prompts": out}
    (path.parent / "prompt_traps.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
