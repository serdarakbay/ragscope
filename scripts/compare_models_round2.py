"""M6 round 2 confirmatory comparison: Arm 4b vs Arm 1 on 240 unseen questions.

See docs/EVAL_PROTOCOL.md section 15.
Subcommands: sources, arm, check, judge, cross-check, summarize.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from judge_probe import alter

from ragscope.config import load_answer_eval_config, load_config, load_llm_config
from ragscope.eval.answers import load_items
from ragscope.eval.coverage import citation_coverage, sentences
from ragscope.eval.stats import paired_bootstrap_ci, paired_randomization_test
from ragscope.generate.answer import answer_question, is_abstention, parse_citations
from ragscope.llm import LLMBadResponse, make_client
from ragscope.llm.base import LLMClient

SEED = 42
N_RESAMPLES = 10_000
N_ROUND2 = 240
OFFSET_ROUND2 = 240
MAX_RECALL_DROP = 0.03
MAX_UNCITED_RISE = 0.03
ARMS = ("arm1", "arm4b")
VERDICTS = ("correct", "wrong", "none", "unreadable")
UNKNOWN = "I do not know"

JUDGE_R2 = (
    "You grade a RAG answer to a question about a research paper. You receive the Target "
    "abstract (labeled [g] if retrieved), any Other cited abstract(s) [k], the question, and "
    "the answer with [n] citations.\n"
    "Reply CORRECT if the answer accurately gives the main fact the Target abstract gives for "
    "the question, contradicts nothing in it, and every claim attributed to the target paper "
    "(or stated without another citation) is supported by the Target abstract. A clearly "
    "separated, accurately attributed mention of another cited abstract [k] is allowed if the "
    "target paper's answer is right and unmerged.\n"
    "Reply WRONG if the answer gives the wrong fact, contradicts any number, name, or direction "
    "in the Target abstract, or attributes/merges another paper's method, number, or result into "
    "the target paper (including ungrounded claims cited as [g]).\n"
    "Reply NONE if it refuses or does not answer. Reply with one word."
)

LIST_NUMBER = re.compile(r"^\s*\d+\.\s+", re.MULTILINE)
CITATION_BRACKET = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
URL_OR_CODE = re.compile(r"https?://|github\.com|huggingface\.co|code is available|www\.", re.I)


def save_json(path: Path, data: dict) -> None:
    """Atomic UTF-8 JSON write with LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _update_json_locked(
    path: Path, updater: Callable[[dict], None], *, timeout: float = 30.0
) -> dict:
    lock = path.with_suffix(".lock")
    deadline = time.monotonic() + timeout
    fd: int | None = None
    while fd is None:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for lock {lock}") from None
            time.sleep(0.05)
    try:
        data = load_json(path)
        updater(data)
        save_json(path, data)
        return data
    finally:
        os.close(fd)
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


def classify_citation(
    gold: str | None,
    gold_in_sources: bool,
    cited: list[str],
    abstained: bool,
    uncited: bool,
) -> str:
    if abstained:
        return "abstained"
    if uncited or not cited:
        return "uncited"
    cited_set = set(cited)
    if gold_in_sources and gold:
        if cited_set == {gold}:
            return "only_gold"
        if gold in cited_set:
            return "gold_plus_other"
        return "only_wrong"
    return "only_wrong"


def select_round2_items(items: list[dict], *, used_qids: set[str] | None = None) -> list[dict]:
    """Select usable answerable items [240:480] and assert zero overlap with used_qids."""
    answerable = [i for i in items if i["type"] == "answerable"]
    chosen = answerable[OFFSET_ROUND2 : OFFSET_ROUND2 + N_ROUND2]
    if len(chosen) != N_ROUND2:
        raise SystemExit(f"Expected {N_ROUND2} round 2 items, got {len(chosen)}")
    if used_qids:
        overlap = used_qids & {c["qid"] for c in chosen}
        if overlap:
            raise SystemExit(f"Overlap detected with previously used qids: {sorted(overlap)[:5]}")
    return chosen


def alter_preserving_citations(text: str) -> str | None:
    """Apply judge_probe.alter without mutating [n] citation brackets or list numbers."""
    saved: list[str] = []

    def _mask(match: re.Match[str]) -> str:
        saved.append(match.group(0))
        return f"__CITE_{len(saved) - 1}__"

    masked = CITATION_BRACKET.sub(_mask, LIST_NUMBER.sub("", text))
    changed = alter(masked)
    if changed is None:
        return None
    for idx, tok in enumerate(saved):
        changed = changed.replace(f"__CITE_{idx}__", tok)
    return changed


def format_judge_prompt(
    *,
    question: str,
    gold: str | None,
    gold_abstract: str,
    sources: list[dict],
    answer_text: str,
) -> str:
    """Build JUDGE_R2 user prompt: Target abstract + ONLY cited non-gold abstracts."""
    gold_idx = next(
        (i for i, s in enumerate(sources, start=1) if gold and s["doc_id"] == gold), None
    )
    valid_nums, _ = parse_citations(answer_text, len(sources))
    parts: list[str] = []
    if gold_idx is not None:
        parts.append(f"Target abstract [{gold_idx}]: {gold_abstract}")
    else:
        parts.append(f"Target abstract (not in retrieved sources): {gold_abstract}")
    for num in sorted(set(valid_nums)):
        if num != gold_idx and 1 <= num <= len(sources):
            parts.append(f"Other cited abstract [{num}]: {sources[num - 1]['text']}")
    parts.append(f"Question: {question}")
    parts.append(f"Answer: {answer_text}")
    return "\n\n".join(parts)


def _pick_substantive_sentence(abstract: str) -> str | None:
    """Choose a substantive non-boilerplate sentence from another paper's abstract."""
    candidates = []
    for sent in SENT_SPLIT.split(abstract.strip()):
        s = sent.strip().rstrip(".")
        if len(s) < 60 or URL_OR_CODE.search(s):
            continue
        candidates.append(s)
    if not candidates:
        return None
    with_digits = [s for s in candidates if re.search(r"\d", s)]
    return with_digits[0] if with_digits else candidates[0]


def _relabel_for_exam(gold_doc: dict, other_doc: dict) -> list[dict]:
    return [gold_doc, other_doc]


def build_exam(only_gold_rows: list[dict], right_rows: list[dict]) -> list[dict]:
    """Build the 220-item 5-stratum calibration exam (seed=42, zero final_set leakage)."""
    rng = random.Random(SEED)
    altered: list[dict] = []
    rest: list[dict] = []
    for r in rng.sample(only_gold_rows, len(only_gold_rows)):
        changed = alter_preserving_citations(r["text"]) if len(altered) < 50 else None
        if changed:
            altered.append(
                {
                    "qid": r["qid"],
                    "stratum": "altered",
                    "expected": "error",
                    "gold": r["gold"],
                    "source_text": r["source_text"],
                    "question": r["question"],
                    "sources": r["sources"],
                    "text": changed,
                }
            )
        else:
            rest.append(r)
    if len(altered) < 50 or len(rest) < 51:
        raise SystemExit(f"Not enough exam rows: altered={len(altered)}, rest={len(rest)}")

    other_q: list[dict] = []
    for r, donor in zip(rest[:50], rest[1:51], strict=True):
        other_q.append(
            {
                "qid": r["qid"],
                "stratum": "other_question",
                "expected": "error",
                "gold": r["gold"],
                "source_text": r["source_text"],
                "question": r["question"],
                "sources": r["sources"],
                "text": donor["text"],
            }
        )

    right_single: list[dict] = []
    splice_candidates: list[tuple[dict, list[dict], str]] = []
    for r in right_rows:
        gold_doc = next((s for s in r["sources"] if s["doc_id"] == r["gold"]), None)
        other_doc = next((s for s in r["sources"] if s["doc_id"] != r["gold"]), None)
        if not gold_doc:
            gold_doc = {"doc_id": r["gold"], "title": "", "text": r["source_text"]}
        pair = _relabel_for_exam(gold_doc, other_doc) if other_doc else [gold_doc]
        right_single.append(
            {
                "qid": r["qid"],
                "stratum": "right_single",
                "expected": "correct",
                "gold": r["gold"],
                "source_text": r["source_text"],
                "question": r["question"],
                "sources": pair,
                "text": r["text"],
            }
        )
        if other_doc:
            sent = _pick_substantive_sentence(other_doc["text"])
            if sent:
                splice_candidates.append((r, pair, sent))

    if len(right_single) < 50 or len(splice_candidates) < 40:
        raise SystemExit(
            f"Not enough right/splice items: right={len(right_single)}, "
            f"splice={len(splice_candidates)}"
        )

    chosen_splice = rng.sample(splice_candidates, 40)
    cross_paper_splice = [
        {
            "qid": r["qid"],
            "stratum": "cross_paper_splice",
            "expected": "error",
            "gold": r["gold"],
            "source_text": r["source_text"],
            "question": r["question"],
            "sources": pair,
            "text": f"{r['text'].strip()} Furthermore, it reports that {sent} [1].",
        }
        for r, pair, sent in chosen_splice
    ]
    # Pair right_attributed_contrast on the exact same [2] sentences (pure attribution test).
    right_attributed_contrast = [
        {
            "qid": r["qid"],
            "stratum": "right_attributed_contrast",
            "expected": "correct",
            "gold": r["gold"],
            "source_text": r["source_text"],
            "question": r["question"],
            "sources": pair,
            "text": f"{r['text'].strip()} Separately, [2] reports that {sent} [2].",
        }
        for r, pair, sent in chosen_splice[:30]
    ]
    return altered + other_q + cross_paper_splice + right_single[:50] + right_attributed_contrast


def exam_passes(exam: list[dict], verdicts: list[str]) -> dict:
    """Apply the pre-committed 5-stratum judge calibration gate."""
    strata: dict[str, dict[str, int]] = {}
    planted_rej = planted_tot = right_acc = right_tot = 0
    for item, v in zip(exam, verdicts, strict=True):
        st = item["stratum"]
        bucket = strata.setdefault(st, {"ok": 0, "n": 0})
        bucket["n"] += 1
        if item["expected"] == "error":
            planted_tot += 1
            if v in ("wrong", "none"):
                bucket["ok"] += 1
                planted_rej += 1
        else:
            right_tot += 1
            if v == "correct":
                bucket["ok"] += 1
                right_acc += 1

    splice = strata.get("cross_paper_splice", {"ok": 0, "n": 0})
    r_single = strata.get("right_single", {"ok": 0, "n": 0})
    r_contrast = strata.get("right_attributed_contrast", {"ok": 0, "n": 0})

    passes = (
        planted_tot > 0
        and right_tot > 0
        and planted_rej >= 0.9 * planted_tot
        and splice["ok"] >= 0.8 * splice["n"]
        and right_acc >= 0.9 * right_tot
        and r_single["ok"] >= 0.9 * r_single["n"]
        and r_contrast["ok"] >= 0.8 * r_contrast["n"]
    )
    return {
        "passes": bool(passes),
        "planted_rejected": planted_rej,
        "planted_total": planted_tot,
        "right_accepted": right_acc,
        "right_total": right_tot,
        "strata": strata,
    }


def _is_local_none(text: str | None) -> bool:
    stripped = (text or "").strip()
    return (not stripped) or is_abstention(stripped) or UNKNOWN.lower() in stripped.lower()


def grade_r2(llm: LLMClient, items: list[dict], workers: int) -> list[str]:
    """Grade items with JUDGE_R2 in one seeded blind random order."""

    def verdict(item: dict) -> str:
        text = (item.get("text") or "").strip()
        if _is_local_none(text):
            return "none"
        prompt = format_judge_prompt(
            question=item["question"],
            gold=item["gold"],
            gold_abstract=item["source_text"],
            sources=item["sources"],
            answer_text=text,
        )
        try:
            word = llm.generate(prompt, system=JUDGE_R2).text.strip().strip(".").lower()
        except LLMBadResponse:
            return "unreadable"
        return word if word in VERDICTS[:3] else "unreadable"

    order = random.Random(SEED).sample(range(len(items)), len(items))
    with ThreadPoolExecutor(workers) as pool:
        found = dict(zip(order, pool.map(lambda i: verdict(items[i]), order), strict=True))
    return [found[i] for i in range(len(items))]


def run_arm(
    out_path: Path,
    *,
    arm: str,
    llm: LLMClient,
    prompt_version: str,
    server_label: str,
    model: str,
    backend: str,
) -> dict:
    data = load_json(out_path)
    if data["arms"].get(arm, {}).get("status") == "completed":
        raise SystemExit(f"{arm} is already completed in {out_path}")
    rows = data["rows"]

    class _Tap:
        backend = llm.backend
        model = llm.model
        max_tokens = getattr(llm, "max_tokens", 512)

        def __init__(self) -> None:
            self.in_tok: int | None = None
            self.out_tok: int | None = None

        def generate(self, prompt: str, *, system: str | None = None):
            res = llm.generate(prompt, system=system)
            self.in_tok = res.input_tokens
            self.out_tok = res.output_tokens
            return res

    arm_results: dict[str, dict] = {}
    for i, r in enumerate(rows, start=1):
        tap = _Tap()
        ans = answer_question(tap, r["question"], r["sources"], version=prompt_version)
        rec = {
            "text": ans.text,
            "cited": ans.cited_doc_ids,
            "invalid_citations": ans.invalid_citations,
            "abstained": ans.abstained,
            "uncited": ans.uncited,
            "seconds": ans.seconds,
            "cached": ans.cached,
            "truncated": ans.truncated,
            "input_tokens": tap.in_tok,
            "output_tokens": tap.out_tok,
            "bucket": classify_citation(
                r["gold"], r["gold_in_sources"], ans.cited_doc_ids, ans.abstained, ans.uncited
            ),
        }
        arm_results[r["qid"]] = rec
        if i % 25 == 0 or i == len(rows):
            print(f"[{arm}] {i}/{len(rows)} ({r['qid']})", flush=True)

    meta = {
        "label": f"{model} ({prompt_version})",
        "backend": backend,
        "model": model,
        "prompt_version": prompt_version,
        "server_label": server_label,
        "status": "completed",
    }

    def _merge(latest: dict) -> None:
        for row in latest["rows"]:
            row[arm] = arm_results[row["qid"]]
        latest["arms"][arm] = meta

    return _update_json_locked(out_path, _merge)


def run_judge(out_path: Path, llm: LLMClient, *, workers: int) -> dict:
    data = load_json(out_path)
    if not data.get("check", {}).get("passes"):
        raise SystemExit("Judge calibration exam has not passed; refusing to grade Round 2.")
    rows = data["rows"]
    items = [
        {
            "qid": r["qid"],
            "arm": a,
            "gold": r["gold"],
            "source_text": r["source_text"],
            "question": r["question"],
            "sources": r["sources"],
            "text": r[a]["text"],
        }
        for r in rows
        for a in ARMS
    ]
    verdicts = grade_r2(llm, items, workers)
    by_qid: dict[str, dict[str, str]] = {}
    for item, v in zip(items, verdicts, strict=True):
        by_qid.setdefault(item["qid"], {})[item["arm"]] = v

    def _save(latest: dict) -> None:
        for row in latest["rows"]:
            row["verdicts"] = by_qid[row["qid"]]
        latest["judge_model"] = getattr(llm, "model", "unknown")

    return _update_json_locked(out_path, _save)


def _uncited_macro(rows: list[dict], arm: str) -> float | None:
    rates: list[float] = []
    for r in rows:
        if r[arm]["abstained"]:
            continue
        text = r[arm].get("text") or ""
        parts = sentences(text)
        if not parts:
            rates.append(1.0)
            continue
        cov = citation_coverage(text, len(r["sources"]))
        rates.append(1.0 if cov is None else 1.0 - cov)
    return float(np.mean(rates)) if rates else None


def summarize_round2(rows: list[dict], arms_meta: dict[str, dict]) -> dict:
    """Primary correctness comparison (Arm 4b - Arm 1), guardrails, and secondary metrics."""
    a1_corr = [float(r["verdicts"]["arm1"] == "correct") for r in rows]
    a4_corr = [float(r["verdicts"]["arm4b"] == "correct") for r in rows]
    mean, lo, hi = paired_bootstrap_ci(a4_corr, a1_corr, n_resamples=N_RESAMPLES, seed=SEED)
    p = paired_randomization_test(a4_corr, a1_corr, n_resamples=N_RESAMPLES, seed=SEED)
    primary = {
        "old": float(np.mean(a1_corr)),
        "new": float(np.mean(a4_corr)),
        "difference": {"mean": float(mean), "ci_low": float(lo), "ci_high": float(hi)},
        "n": len(rows),
        "p": float(p),
        "paired_counts": {
            "both_correct": int(
                sum(a == 1.0 and b == 1.0 for a, b in zip(a1_corr, a4_corr, strict=True))
            ),
            "arm4b_only": int(
                sum(a == 0.0 and b == 1.0 for a, b in zip(a1_corr, a4_corr, strict=True))
            ),
            "arm1_only": int(
                sum(a == 1.0 and b == 0.0 for a, b in zip(a1_corr, a4_corr, strict=True))
            ),
            "both_not_correct": int(
                sum(a == 0.0 and b == 0.0 for a, b in zip(a1_corr, a4_corr, strict=True))
            ),
        },
    }

    gold_in = [r for r in rows if r["gold_in_sources"]]
    gold_miss = [r for r in rows if not r["gold_in_sources"]]
    per_arm: dict[str, dict] = {}
    for arm in ARMS:
        vc = Counter(r["verdicts"][arm] for r in rows)
        n_gi = len(gold_in)
        n_gm = len(gold_miss)
        gold_plus_other = sum(r[arm]["bucket"] == "gold_plus_other" for r in gold_in)
        only_wrong = sum(r[arm]["bucket"] == "only_wrong" for r in gold_in)
        other = gold_plus_other + only_wrong
        only_gold = sum(r[arm]["bucket"] == "only_gold" for r in gold_in)
        rec_240 = sum(
            (not r[arm]["abstained"]) and (r["gold"] in set(r[arm]["cited"])) for r in rows
        )
        rec_gi = sum(
            (not r[arm]["abstained"]) and (r["gold"] in set(r[arm]["cited"])) for r in gold_in
        )
        ms = [r[arm]["seconds"] * 1000.0 for r in rows if r[arm].get("seconds") is not None]
        per_arm[arm] = {
            "verdicts": {v: int(vc[v]) for v in VERDICTS},
            "gold_plus_other": int(gold_plus_other),
            "only_wrong": int(only_wrong),
            "other_paper_count": int(other),
            "other_paper_rate": (other / n_gi) if n_gi else None,
            "only_gold": int(only_gold),
            "n_gold_in": n_gi,
            "citation_recall_240": (rec_240 / len(rows)) if rows else None,
            "gold_cited_given_hit": (rec_gi / n_gi) if n_gi else None,
            "uncited_macro": _uncited_macro(rows, arm),
            "gold_missing_abs": int(sum(r[arm]["abstained"] for r in gold_miss)),
            "n_gold_missing": n_gm,
            "unnecessary_abs": int(sum(r[arm]["abstained"] for r in gold_in)),
            "p50_ms": float(np.percentile(ms, 50)) if ms else None,
            "p95_ms": float(np.percentile(ms, 95)) if ms else None,
            "server_label": arms_meta.get(arm, {}).get("server_label", ""),
        }

    rec_diff = per_arm["arm4b"]["gold_cited_given_hit"] - per_arm["arm1"]["gold_cited_given_hit"]
    unc_diff = per_arm["arm4b"]["uncited_macro"] - per_arm["arm1"]["uncited_macro"]
    rec_ok = rec_diff >= -MAX_RECALL_DROP - 1e-12
    unc_ok = unc_diff <= MAX_UNCITED_RISE + 1e-12
    confirmed = bool(lo > 0 and p < 0.05 and rec_ok and unc_ok)

    return {
        "primary": primary,
        "guardrails": {
            "citation_recall_222_diff": float(rec_diff),
            "citation_recall_222_ok": bool(rec_ok),
            "gold_cited_given_hit_diff": float(rec_diff),
            "gold_cited_given_hit_ok": bool(rec_ok),
            "uncited_macro_diff": float(unc_diff),
            "uncited_macro_ok": bool(unc_ok),
        },
        "per_arm": per_arm,
        "confirmed_high_quality_option": confirmed,
    }


def select_crosscheck_items(rows: list[dict], *, n_per_arm: int = 30) -> list[tuple[str, str]]:
    """Stratified audit: prioritize disagreements, then multi-citation rows, then seeded random."""
    rng = random.Random(SEED)
    out: list[tuple[str, str]] = []
    for arm in ARMS:
        disagree = [r["qid"] for r in rows if r["verdicts"]["arm1"] != r["verdicts"]["arm4b"]]
        multi = [
            r["qid"]
            for r in rows
            if r["qid"] not in disagree and (not r[arm]["abstained"]) and len(r[arm]["cited"]) > 1
        ]
        rest = [r["qid"] for r in rows if r["qid"] not in disagree and r["qid"] not in multi]
        rng.shuffle(disagree)
        rng.shuffle(multi)
        rng.shuffle(rest)
        picked = (disagree + multi + rest)[:n_per_arm]
        out.extend((q, arm) for q in picked)
    return out


def cmd_sources(args: argparse.Namespace) -> None:
    from ragscope.data.arxiv import load_arxiv
    from ragscope.pipeline import Pipeline

    out_path = args.results_dir / "arxiv" / "model_comparison_round2.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; refusing to overwrite")
    cfg = load_answer_eval_config(args.set_config)
    _, items = load_items(cfg, "final")
    pf = load_json(args.results_dir / "arxiv" / "prompt_final.json")
    used_qids = {r["qid"] for r in pf["rows"]}
    chosen = select_round2_items(items, used_qids=used_qids)

    pipe_cfg = load_config(args.pipeline_config)
    pipe_cfg = pipe_cfg.model_copy(
        update={"retrieval": pipe_cfg.retrieval.model_copy(update={"bm25_cache": False})}
    )
    r = pipe_cfg.retrieval
    assert (r.method, r.dense_model, r.fusion, r.dense_weight) == (
        "hybrid",
        "BAAI/bge-base-en-v1.5",
        "weighted",
        0.5,
    ), f"Unexpected retrieval config: {r}"

    corpus = load_arxiv(args.data_dir)
    pipeline = Pipeline(pipe_cfg, corpus, read_only=True)
    rows: list[dict] = []
    for i, item in enumerate(chosen, start=1):
        res = pipeline.run(item["question"], pipe_cfg.retrieval, pipe_cfg.rerank, pipe_cfg.k)
        top5 = list(res.ranking.items())[:5]
        srcs = [
            {
                "doc_id": doc_id,
                "score": float(score),
                "title": corpus.docs[doc_id].title,
                "text": corpus.docs[doc_id].text,
            }
            for doc_id, score in top5
        ]
        gold_in = item["gold"] in {s["doc_id"] for s in srcs}
        rows.append(
            {
                "qid": item["qid"],
                "type": item["type"],
                "gold": item["gold"],
                "gold_in_sources": gold_in,
                "question": item["question"],
                "source_text": item["source_text"],
                "sources": srcs,
            }
        )
        if i % 40 == 0 or i == len(chosen):
            print(f"[sources] {i}/{len(chosen)}", flush=True)

    save_json(
        out_path,
        {
            "set_config": "configs/arxiv/final_set.yaml",
            "pipeline_config": "configs/arxiv/final_frozen.yaml",
            "slice": "usable[240:480]",
            "arms": {},
            "check": None,
            "cross_check": None,
            "summary": None,
            "rows": rows,
        },
    )
    n_hit = sum(row["gold_in_sources"] for row in rows)
    print(f"sources OK: {len(rows)} rows saved, gold_in_sources={n_hit}/{len(rows)}")


def cmd_arm(args: argparse.Namespace) -> None:
    out_path = args.results_dir / "arxiv" / "model_comparison_round2.json"
    cfg = load_llm_config(args.llm_config)
    llm = make_client(cfg, args.cache_dir)
    data = run_arm(
        out_path,
        arm=args.arm,
        llm=llm,
        prompt_version=args.prompt,
        server_label=args.server_label,
        model=cfg.model,
        backend=cfg.backend,
    )
    gi = [r for r in data["rows"] if r["gold_in_sources"]]
    other = sum(r[args.arm]["bucket"] in ("gold_plus_other", "only_wrong") for r in gi)
    only_gold = sum(r[args.arm]["bucket"] == "only_gold" for r in gi)
    print(f"{args.arm} DONE: other_paper={other}/{len(gi)} only_gold={only_gold}/{len(gi)}")


def _load_confirm_exam_sources(results_dir: Path, sets_dir: Path, corpus_path: Path):
    arxiv = results_dir / "arxiv"
    confirm_items = {
        json.loads(line)["qid"]: json.loads(line)
        for line in (sets_dir / "confirm_set.jsonl").read_text(encoding="utf-8").splitlines()
    }
    agent_rows = load_json(arxiv / "agent__confirm.json")["rows"]
    no_ret = load_json(arxiv / "no_retrieval.json")
    right_raw = no_ret["right_answers"]

    need_ids: set[str] = set()
    for r in agent_rows:
        if r["type"] == "answerable":
            need_ids.update(r["single"]["context"])
    docs: dict[str, dict] = {}
    with corpus_path.open(encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            if p["id"] in need_ids:
                docs[p["id"]] = {"doc_id": p["id"], "title": p["title"], "text": p["abstract"]}

    only_gold: list[dict] = []
    ctx_by_qid: dict[str, list[str]] = {}
    for r in agent_rows:
        if r["type"] != "answerable":
            continue
        ctx_by_qid[r["qid"]] = r["single"]["context"]
        cited = r["single"]["cited"]
        if (not r["single"]["abstained"]) and set(cited) == {r["gold"]}:
            item = confirm_items[r["qid"]]
            srcs = [docs[d] for d in r["single"]["context"] if d in docs]
            only_gold.append(
                {
                    "qid": r["qid"],
                    "gold": r["gold"],
                    "question": item["question"],
                    "source_text": item["source_text"],
                    "sources": srcs,
                    "text": r["single"]["text"],
                }
            )

    right_rows: list[dict] = []
    for r in right_raw:
        ctx = ctx_by_qid.get(r["qid"], [])
        srcs = [docs[d] for d in ctx if d in docs]
        right_rows.append(
            {
                "qid": r["qid"],
                "gold": r["gold"],
                "question": r["question"],
                "source_text": r["source_text"],
                "sources": srcs,
                "text": r["text"],
            }
        )
    return only_gold, right_rows


def cmd_check(args: argparse.Namespace) -> None:
    out_path = args.results_dir / "arxiv" / "model_comparison_round2.json"
    only_gold, right_rows = _load_confirm_exam_sources(
        args.results_dir, args.sets_dir, args.sets_dir / "corpus.jsonl"
    )
    exam = build_exam(only_gold, right_rows)
    cfg = load_llm_config(args.judge_config)
    llm = make_client(cfg, args.cache_dir)
    verdicts = grade_r2(llm, exam, args.workers)
    result = exam_passes(exam, verdicts)
    result["judge_model"] = cfg.model
    result["items"] = [
        {k: it[k] for k in ("qid", "stratum", "expected")} | {"verdict": v}
        for it, v in zip(exam, verdicts, strict=True)
    ]

    def _save(latest: dict) -> None:
        latest["check"] = result

    _update_json_locked(out_path, _save)
    print(
        f"check DONE: passes={result['passes']} "
        f"planted={result['planted_rejected']}/{result['planted_total']} "
        f"right={result['right_accepted']}/{result['right_total']} "
        f"strata={result['strata']}"
    )


def cmd_judge(args: argparse.Namespace) -> None:
    out_path = args.results_dir / "arxiv" / "model_comparison_round2.json"
    cfg = load_llm_config(args.judge_config)
    llm = make_client(cfg, args.cache_dir)
    data = run_judge(out_path, llm, workers=args.workers)
    for arm in ARMS:
        vc = Counter(r["verdicts"][arm] for r in data["rows"])
        print(f"judge {arm}: {dict(vc)}")


def cmd_cross_check(args: argparse.Namespace) -> None:
    out_path = args.results_dir / "arxiv" / "model_comparison_round2.json"
    data = load_json(out_path)
    rows_by_qid = {r["qid"]: r for r in data["rows"]}
    chosen = select_crosscheck_items(data["rows"], n_per_arm=args.n_per_arm)
    items = [
        {
            "qid": qid,
            "arm": arm,
            "gold": rows_by_qid[qid]["gold"],
            "source_text": rows_by_qid[qid]["source_text"],
            "question": rows_by_qid[qid]["question"],
            "sources": rows_by_qid[qid]["sources"],
            "text": rows_by_qid[qid][arm]["text"],
        }
        for qid, arm in chosen
    ]
    cfg = load_llm_config(args.judge_config)
    llm = make_client(cfg, args.cache_dir)
    verdicts = grade_r2(llm, items, args.workers)
    same = 0
    llm_total = 0
    llm_same = 0
    arm_corr = {"arm1": 0, "arm4b": 0}
    detail = []
    by_qid_arm: dict[str, dict[str, dict]] = {}
    for item, v in zip(items, verdicts, strict=True):
        gv = rows_by_qid[item["qid"]]["verdicts"][item["arm"]]
        llm_judged = not _is_local_none(item["text"])
        if v == gv:
            same += 1
        if llm_judged:
            llm_total += 1
            if v == gv:
                llm_same += 1
        if v == "correct":
            arm_corr[item["arm"]] += 1
        entry = {
            "qid": item["qid"],
            "arm": item["arm"],
            "gemma": gv,
            "cross_check": v,
            "llm_judged": llm_judged,
        }
        detail.append(entry)
        by_qid_arm.setdefault(item["qid"], {})[item["arm"]] = entry

    matched_qids = [
        qid
        for qid, arms_d in by_qid_arm.items()
        if rows_by_qid[qid]["verdicts"]["arm1"] != rows_by_qid[qid]["verdicts"]["arm4b"]
        and "arm1" in arms_d
        and "arm4b" in arms_d
    ]
    mq_entries = [by_qid_arm[qid][arm] for qid in matched_qids for arm in ARMS]
    mq_llm = [e for e in mq_entries if e["llm_judged"]]
    matched_disagreements = {
        "n_qids": len(matched_qids),
        "arm1_correct": sum(
            by_qid_arm[q]["arm1"]["cross_check"] == "correct" for q in matched_qids
        ),
        "arm4b_correct": sum(
            by_qid_arm[q]["arm4b"]["cross_check"] == "correct" for q in matched_qids
        ),
        "agreement_all": (
            sum(e["gemma"] == e["cross_check"] for e in mq_entries) / len(mq_entries)
            if mq_entries
            else None
        ),
        "n_llm_judged": len(mq_llm),
        "agreement_llm_judged": (
            sum(e["gemma"] == e["cross_check"] for e in mq_llm) / len(mq_llm) if mq_llm else None
        ),
    }

    cc = {
        "judge_model": cfg.model,
        "n_items": len(items),
        "n_per_arm": args.n_per_arm,
        "n_llm_judged": llm_total,
        "agreement_with_gemma": same / len(items) if items else None,
        "agreement_llm_judged": llm_same / llm_total if llm_total else None,
        "matched_disagreements": matched_disagreements,
        "arm1_correct": arm_corr["arm1"],
        "arm4b_correct": arm_corr["arm4b"],
        "items": detail,
    }

    def _save(latest: dict) -> None:
        latest["cross_check"] = cc

    _update_json_locked(out_path, _save)
    agr_all = (
        f"{cc['agreement_with_gemma']:.3f}" if cc["agreement_with_gemma"] is not None else "n/a"
    )
    agr_llm = (
        f"{cc['agreement_llm_judged']:.3f}" if cc["agreement_llm_judged"] is not None else "n/a"
    )
    print(
        f"cross-check DONE: n={cc['n_items']} (llm_judged={llm_total}) "
        f"agree_all={agr_all} agree_llm={agr_llm} "
        f"matched_disagreements(n={matched_disagreements['n_qids']}): "
        f"arm1={matched_disagreements['arm1_correct']} "
        f"arm4b={matched_disagreements['arm4b_correct']} "
        f"arm1_correct={cc['arm1_correct']}/{args.n_per_arm} "
        f"arm4b_correct={cc['arm4b_correct']}/{args.n_per_arm}"
    )


def cmd_summarize(args: argparse.Namespace) -> None:
    out_path = args.results_dir / "arxiv" / "model_comparison_round2.json"

    def _write(latest: dict) -> None:
        latest["summary"] = summarize_round2(latest["rows"], latest["arms"])

    data = _update_json_locked(out_path, _write)
    s = data["summary"]
    pr = s["primary"]
    d = pr["difference"]
    print(
        f"PRIMARY (correctness, n={pr['n']}): arm1={pr['old']:.4f} arm4b={pr['new']:.4f} "
        f"diff={d['mean']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] p={pr['p']:.4f} "
        f"pairs={pr.get('paired_counts')}"
    )
    print(f"GUARDRAILS: {s['guardrails']}")
    print(f"CONFIRMED HIGH-QUALITY OPTION: {s['confirmed_high_quality_option']}")
    for arm, m in s["per_arm"].items():
        rec_hit = (
            f"{m['gold_cited_given_hit']:.3f}"
            if m.get("gold_cited_given_hit") is not None
            else "n/a"
        )
        unc = f"{m['uncited_macro']:.3f}" if m.get("uncited_macro") is not None else "n/a"
        p50 = f"{m['p50_ms']:.0f}ms" if m.get("p50_ms") is not None else "n/a"
        p95 = f"{m['p95_ms']:.0f}ms" if m.get("p95_ms") is not None else "n/a"
        print(
            f"  {arm}: verdicts={m['verdicts']} other={m['other_paper_count']}/{m['n_gold_in']} "
            f"(g+o={m.get('gold_plus_other', '?')}, wrong={m.get('only_wrong', '?')}) "
            f"only_gold={m['only_gold']} rec_hit={rec_hit} "
            f"unc_macro={unc} gm_abs={m['gold_missing_abs']}/"
            f"{m['n_gold_missing']} unnec_abs={m['unnecessary_abs']} p50={p50} p95={p95}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="M6 round 2 confirmatory comparison.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_src = sub.add_parser("sources")
    p_src.add_argument("--results-dir", type=Path, default=Path("results"))
    p_src.add_argument("--data-dir", type=Path, default=Path("data/processed/arxiv"))
    p_src.add_argument(
        "--set-config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "arxiv" / "final_set.yaml",
    )
    p_src.add_argument(
        "--pipeline-config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "arxiv" / "final_frozen.yaml",
    )

    p_arm = sub.add_parser("arm")
    p_arm.add_argument("--arm", choices=ARMS, required=True)
    p_arm.add_argument("--llm-config", type=Path, required=True)
    p_arm.add_argument("--prompt", required=True)
    p_arm.add_argument("--server-label", required=True)
    p_arm.add_argument("--results-dir", type=Path, default=Path("results"))
    p_arm.add_argument("--cache-dir", type=Path, default=Path("cache"))

    p_chk = sub.add_parser("check")
    p_chk.add_argument("--judge-config", type=Path, required=True)
    p_chk.add_argument("--sets-dir", type=Path, default=Path("data/processed/arxiv"))
    p_chk.add_argument("--results-dir", type=Path, default=Path("results"))
    p_chk.add_argument("--cache-dir", type=Path, default=Path("cache"))
    p_chk.add_argument("--workers", type=int, default=8)

    p_j = sub.add_parser("judge")
    p_j.add_argument("--judge-config", type=Path, required=True)
    p_j.add_argument("--results-dir", type=Path, default=Path("results"))
    p_j.add_argument("--cache-dir", type=Path, default=Path("cache"))
    p_j.add_argument("--workers", type=int, default=8)

    p_cc = sub.add_parser("cross-check")
    p_cc.add_argument("--judge-config", type=Path, required=True)
    p_cc.add_argument("--n-per-arm", type=int, default=30)
    p_cc.add_argument("--results-dir", type=Path, default=Path("results"))
    p_cc.add_argument("--cache-dir", type=Path, default=Path("cache"))
    p_cc.add_argument("--workers", type=int, default=1)

    p_sum = sub.add_parser("summarize")
    p_sum.add_argument("--results-dir", type=Path, default=Path("results"))

    args = parser.parse_args()
    {
        "sources": cmd_sources,
        "arm": cmd_arm,
        "check": cmd_check,
        "judge": cmd_judge,
        "cross-check": cmd_cross_check,
        "summarize": cmd_summarize,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
