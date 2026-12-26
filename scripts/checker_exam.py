"""Which small model notices claims that are wrong? (rule: the claim checker exam design doc).

    python scripts/checker_exam.py

Planted errors with a known answer, thresholds from one half of the questions, results on the other.
Local models only.
"""

import argparse
import json
import random
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
from judge_probe import NUMBER, WORD, alter

from ragscope.config import load_answer_eval_config
from ragscope.data.arxiv import ARXIV_DIR
from ragscope.eval.faithfulness import load_judged_claims
from ragscope.generate.evidence import spans

NLI = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
FACTCG, MINICHECK = "yaxili96/FactCG-DeBERTa-v3-Large", "lytang/MiniCheck-Flan-T5-Large"
SEED, PER_KIND, UNCHANGED = 42, 100, 300
CHANGED = ("number", "direction", "negation")
AUXILIARY = re.compile(r"\b(is|are|was|were|can|does|has|have|will)\b(?! not\b)")
Pairs = list[tuple[str, str]]  # (source text, claim)


def negate(claim: str) -> str | None:
    m = AUXILIARY.search(claim)
    return f"{claim[: m.end()]} not{claim[m.end() :]}" if m else None


def plant(claims: list[dict], rng: random.Random) -> list[dict]:
    """`claims`: {qid, text, cited, others}. Returns {qid, kind, text, docs}; every claim is changed
    at most once, so no two errors come from the same claim."""
    order = rng.sample(claims, len(claims))
    out = [
        {"qid": c["qid"], "kind": "unchanged", "text": c["text"], "docs": c["cited"]}
        for c in order[:UNCHANGED]
    ]
    left = dict.fromkeys(CHANGED, PER_KIND) | {"other source": 2 * PER_KIND}
    for c in order:
        has_number = NUMBER.search(c["text"]) is not None
        options = {
            "number": alter(c["text"]) if has_number else None,
            "direction": None if has_number or not WORD.search(c["text"]) else alter(c["text"]),
            "negation": negate(c["text"]),
            "other source": c["text"] if c["others"] else None,
        }
        # The rarest kind first, or common ones would use up its claims.
        for kind in ("number", "direction", "negation", "other source"):
            if left[kind] and options[kind] is not None:
                docs = [rng.choice(c["others"])] if kind == "other source" else c["cited"]
                out.append({"qid": c["qid"], "kind": kind, "text": options[kind], "docs": docs})
                left[kind] -= 1
                break
    return out


def threshold(unchanged: np.ndarray, reject: float = 0.10) -> float:
    """The highest cut at which at most `reject` of the unchanged claims score below it."""
    ordered = np.sort(unchanged)
    return float(ordered[int(len(ordered) * reject)])


def grade(scores: np.ndarray, kinds: np.ndarray, first_half: np.ndarray) -> dict:
    cut = threshold(scores[first_half & (kinds == "unchanged")])
    second, below = ~first_half, scores < cut

    def share(mask: np.ndarray) -> float:
        return float(below[second & mask].mean())

    return {
        "threshold": cut,
        "rejects_unchanged": share(kinds == "unchanged"),
        "catches_changed": share(np.isin(kinds, CHANGED)),
        "catches": {k: share(kinds == k) for k in (*CHANGED, "other source")},
    }


def passes(grades: dict[str, dict], name: str) -> bool:
    g, floor = grades[name], grades["word overlap"]
    return (
        g["rejects_unchanged"] <= 0.12
        and g["catches_changed"] >= 0.90
        and g["catches"]["other source"] >= 0.80
        and g["catches_changed"] > floor["catches_changed"]
        and g["catches"]["other source"] > floor["catches"]["other source"]
    )


def auc(rejected: np.ndarray, accepted: np.ndarray) -> float:
    """Chance that a rejected claim scores below an accepted one."""
    diff = accepted[:, None] - rejected[None, :]
    return float((diff > 0).mean() + (diff == 0).mean() / 2)


def overlap(pairs: Pairs) -> list[float]:
    def words(text: str) -> set[str]:
        return {w for w in re.findall(r"[a-z0-9.]+", text.lower()) if len(w) > 3 or w[0].isdigit()}

    return [len(words(c) & words(s)) / max(len(words(c)), 1) for s, c in pairs]


def nli(pairs: Pairs) -> list[float]:
    from ragscope.eval.faithfulness import nli_entailment

    return nli_entailment(NLI, pairs)


def nli_sentences(pairs: Pairs) -> list[float]:
    """The best single sentence of the source (its title is the first line)."""
    owner, parts = [], []
    for n, (source, claim) in enumerate(pairs):
        for start, end in spans(source):
            owner.append(n)
            parts.append((source[start:end], claim))
    best = [0.0] * len(pairs)
    for n, score in zip(owner, nli(parts), strict=True):
        best[n] = max(best[n], score)
    return best


def _batches(model, tokenizer, texts: list[str], read: Callable, size: int = 8) -> list[float]:
    import torch

    order = sorted(range(len(texts)), key=lambda n: len(texts[n]))
    out = [0.0] * len(texts)
    for i in range(0, len(order), size):
        at = order[i : i + size]
        batch = tokenizer(
            [texts[n] for n in at],
            padding=True,
            truncation=True,
            max_length=2048,
            return_tensors="pt",
        ).to(model.device)
        with torch.no_grad():
            for n, p in zip(at, read(model, batch).float().softmax(-1)[:, 1].tolist(), strict=True):
                out[n] = p
    return out


def factcg(pairs: Pairs) -> list[float]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(FACTCG, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        FACTCG, local_files_only=True, dtype=torch.float32
    )
    texts = [
        f"{source}\n\nChoose your answer: based on the paragraph above can we conclude that "
        f'"{claim}"?\n\nOPTIONS:\n- Yes\n- No\nI think the answer is '
        for source, claim in pairs
    ]
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return _batches(model, tokenizer, texts, lambda m, b: m(**b).logits)


def minicheck(pairs: Pairs) -> list[float]:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MINICHECK, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MINICHECK, local_files_only=True, dtype=torch.bfloat16
    )
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    texts = [f"predict: {source}{tokenizer.eos_token}{claim}" for source, claim in pairs]

    def read(m, batch):
        first = torch.zeros((len(batch["input_ids"]), 1), dtype=torch.long, device=m.device)
        return m(**batch, decoder_input_ids=first).logits[:, 0, [3, 209]]  # no support, support

    return _batches(model, tokenizer, texts, read)


def read_docs(need: set[str]) -> dict[str, str]:
    docs = {}
    with open(ARXIV_DIR / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            if p["id"] in need:
                docs[p["id"]] = f"{p['title']}\n{p['abstract']}"
    return docs


def second_exam(claims: list[dict], used: list[dict], arxiv: Path) -> None:
    """MiniCheck with its frozen threshold on claims the first exam did not see."""
    first = json.loads((arxiv / "checker_exam.json").read_text(encoding="utf-8"))["checkers"]
    seen = {i["qid"] + i["text"] for i in used}
    fresh = [
        c
        for c in claims
        if c["qid"] + c["text"] not in seen and not any(_variant(c, k) in seen for k in CHANGED)
    ]
    items = [
        i
        for i in plant([c | {"others": []} for c in fresh], random.Random(SEED + 1))
        if i["kind"] != "other source"
    ]
    docs = read_docs({d for i in items for d in i["docs"]})
    owner = [n for n, i in enumerate(items) for _ in i["docs"]]
    pairs = [(docs[d], i["text"]) for i in items for d in i["docs"]]
    kinds = np.array([i["kind"] for i in items])
    result: dict = {"n": {k: int((kinds == k).sum()) for k in dict.fromkeys(kinds.tolist())}}
    for name in ("word overlap", "MiniCheck"):
        best = np.zeros(len(items))
        for n, score in zip(owner, CHECKERS[name](pairs), strict=True):
            best[n] = max(best[n], score)
        below = best < first[name]["threshold"]
        result[name] = {
            "threshold": first[name]["threshold"],
            "rejects_unchanged": float(below[kinds == "unchanged"].mean()),
            "catches_changed": float(below[kinds != "unchanged"].mean()),
            "catches": {k: float(below[kinds == k].mean()) for k in CHANGED if (kinds == k).any()},
        }
    m, floor = result["MiniCheck"], result["word overlap"]
    result["passes"] = (
        m["rejects_unchanged"] <= 0.12
        and m["catches_changed"] >= 0.90
        and m["catches_changed"] > floor["catches_changed"]
    )
    print(json.dumps(result, indent=1))
    (arxiv / "checker_exam_second.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


def _variant(claim: dict, kind: str) -> str:
    """The text the first exam would have made of this claim, with its question."""
    text = negate(claim["text"]) if kind == "negation" else alter(claim["text"])
    return claim["qid"] + (text or "")


CHECKERS = {
    "word overlap": overlap,
    "NLI, whole abstract": nli,
    "NLI, best sentence": nli_sentences,
    "FactCG": factcg,
    "MiniCheck": minicheck,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--config", type=Path, default=Path("configs/arxiv/answer_eval.yaml"))
    parser.add_argument("--second", action="store_true", help="MiniCheck again, on unused claims")
    args = parser.parse_args()
    arxiv = args.results_dir / "arxiv"
    context = {
        r["qid"]: r["single"]["context"]
        for split in ("calib", "test")
        for r in json.loads((arxiv / f"agent__{split}.json").read_text(encoding="utf-8"))["rows"]
    }
    judged = json.loads((arxiv / "prompt_judge.json").read_text(encoding="utf-8"))["claims"]
    cited_by: dict[tuple[str, str], set[str]] = {}
    for c in judged:
        cited_by.setdefault((c["prompt"], c["qid"]), set()).update(c["cited_doc_ids"])
    claims = [
        {
            "qid": c["qid"],
            "text": c["text"],
            "cited": c["cited_doc_ids"],
            "others": [d for d in context[c["qid"]] if d not in cited_by[c["prompt"], c["qid"]]],
        }
        for c in {(c["qid"], c["text"]): c for c in judged}.values()
        if c["cited_doc_ids"] and c["supported"]
    ]
    items = plant(claims, random.Random(SEED))
    if args.second:
        second_exam(claims, items, arxiv)
        return

    flash = json.loads((arxiv / "cross_check.json").read_text(encoding="utf-8"))["items"]
    by_id = {
        (c["generator"], c["qid"], c["claim_index"]): c
        for c in load_judged_claims(load_answer_eval_config(args.config))
    }
    second = [
        by_id[i["generator"], i["qid"], i["claim_index"]] | {"flash": i["cross_check"]}
        for i in flash
        if i["cross_check"] is not None
    ]
    need = {d for i in items for d in i["docs"]} | {d for c in second for d in c["cited_doc_ids"]}
    docs = read_docs(need)

    # One score per (cited paper, claim); the best cited paper counts.
    everything = [(i["docs"], i["text"]) for i in items] + [
        (c["cited_doc_ids"], c["text"]) for c in second
    ]
    owner = [n for n, (ids, _) in enumerate(everything) for _ in ids]
    pairs = [(docs[d], text) for ids, text in everything for d in ids]
    qids = sorted({i["qid"] for i in items})
    half = set(random.Random(SEED).sample(qids, len(qids) // 2))
    first_half = np.array([i["qid"] in half for i in items])
    kinds = np.array([i["kind"] for i in items])
    flash_no = np.array([c["flash"] is False for c in second])
    result: dict = {"n": {k: int((kinds == k).sum()) for k in dict.fromkeys(kinds.tolist())}}
    grades: dict[str, dict] = {}
    for name, checker in CHECKERS.items():
        best = np.zeros(len(everything))
        for n, score in zip(owner, checker(pairs), strict=True):
            best[n] = max(best[n], score)
        exam, real = best[: len(items)], best[len(items) :]
        rng = np.random.default_rng(SEED)
        no, yes = real[flash_no], real[~flash_no]
        draws = [auc(rng.choice(no, len(no)), rng.choice(yes, len(yes))) for _ in range(2000)]
        grades[name] = grade(exam, kinds, first_half) | {
            "auc_flash": auc(no, yes),
            "auc_flash_ci": [float(x) for x in np.percentile(draws, [2.5, 97.5])],
        }
        print(name, json.dumps(grades[name]), flush=True)
    ok = [n for n in CHECKERS if n != "word overlap" and passes(grades, n)]
    mean = lambda n: grades[n]["catches_changed"] + grades[n]["catches"]["other source"]  # noqa: E731
    result |= {
        "n_flash": {"rejected": int(flash_no.sum()), "accepted": int((~flash_no).sum())},
        "checkers": grades,
        "passes": ok,
        "chosen": max(ok, key=mean, default=None),
    }
    print("passes:", ok, "chosen:", result["chosen"])
    (arxiv / "checker_exam.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
