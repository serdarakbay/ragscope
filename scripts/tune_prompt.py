"""Try other answer prompts on questions used before (M5 LoRA design, step 1).

    uv run python scripts/tune_prompt.py            # answers, needs the local LLM server
    uv run python scripts/tune_prompt.py --nli      # also: do the sources entail the sentences?

Sources are the ones of the single search in results/arxiv/agent__{calib,test}.json, so no search
runs here. Answers are made 8 at a time; the final comparison uses new questions, one at a time.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ragscope.config import load_llm_config
from ragscope.eval.coverage import citation_coverage, sentences
from ragscope.eval.faithfulness import nli_entailment
from ragscope.eval.sampling import NLI_THRESHOLD
from ragscope.generate.answer import answer_question, parse_citations
from ragscope.llm import make_client

NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
N_SOURCES = 5
# Keep M5 prompt tuning fixed so later experimental prompts in SYSTEMS are not auto-run.
VERSIONS = ("m3-v1", "cite-rule", "cite-example", "cite-check")


def mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def summarize(rows: list[dict]) -> dict:
    """`rows`: {type, gold, flagged, text, cited, abstained} of one prompt."""
    answered = [r for r in rows if not r["abstained"] and r["text"].strip()]
    answerable = [r for r in rows if r["type"] == "answerable"]
    cited = [r for r in answerable if r["cited"] and not r["abstained"]]
    cov = [c for r in answered if (c := citation_coverage(r["text"], N_SOURCES)) is not None]
    return {
        "coverage": mean(cov),
        "fully_covered": mean([float(c == 1) for c in cov]),
        "sentences": mean([float(len(sentences(r["text"]))) for r in answered]),
        "citation_recall": mean(
            [float(not r["abstained"] and r["gold"] in r["cited"]) for r in answerable]
        ),
        "citation_precision": mean([r["cited"].count(r["gold"]) / len(r["cited"]) for r in cited]),
        "abstention": {
            t: mean([float(r["abstained"]) for r in rows if r["type"] == t and not r["flagged"]])
            for t in ("answerable", "unindexed", "trap")
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--llm-config", type=Path, default=Path("configs/llm/vllm.yaml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/arxiv/corpus.jsonl"))
    parser.add_argument("--nli", action="store_true")
    args = parser.parse_args()
    arxiv = args.results_dir / "arxiv"
    questions = [
        r
        for split in ("calib", "test")
        for r in json.loads((arxiv / f"agent__{split}.json").read_text(encoding="utf-8"))["rows"]
    ]
    need = {d for r in questions for d in r["single"]["context"]}
    docs = {}
    with open(args.corpus, encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            if p["id"] in need:
                docs[p["id"]] = {"doc_id": p["id"], "title": p["title"], "text": p["abstract"]}
    llm = make_client(load_llm_config(args.llm_config), Path("cache"))

    def answer(version: str, r: dict) -> dict:
        a = answer_question(
            llm, r["question"], [docs[d] for d in r["single"]["context"]], version=version
        )
        keep = {k: r[k] for k in ("qid", "type", "gold", "flagged")}
        return keep | {"text": a.text, "cited": a.cited_doc_ids, "abstained": a.abstained}

    result = {"n_questions": len(questions), "prompts": {}, "answers": {}}
    for version in VERSIONS:
        with ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(lambda r, v=version: answer(v, r), questions))
        summary = summarize(rows)
        if args.nli:
            owners, pairs = [], []
            for r, q in zip(rows, questions, strict=True):
                for s in [] if r["abstained"] else sentences(r["text"]):
                    numbers = parse_citations(s, N_SOURCES)[0]
                    if numbers:
                        owners.append(len(numbers))
                    for n in numbers:
                        d = docs[q["single"]["context"][n - 1]]
                        pairs.append((f"{d['title']}\n{d['text']}", s))
            scores, best, i = nli_entailment(NLI_MODEL, pairs), [], 0
            for n in owners:
                best.append(max(scores[i : i + n]))
                i += n
            summary["cited_sentences"] = len(best)
            summary["nli_supported"] = mean([float(b >= NLI_THRESHOLD) for b in best])
        result["prompts"][version] = summary
        result["answers"][version] = rows
        print(version, json.dumps(summary), flush=True)
    (arxiv / "prompt_tuning.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
