"""M6 round 1 exploratory model and prompt comparison (docs/EVAL_PROTOCOL.md section 14).

Run from the workspace holding data/, cache/ and .env with PYTHONPATH pointing at src and
scripts, passing --results-dir and --cache-dir.
Subcommands: init, broad-sources, arm, skip, broad-answers, summarize.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ragscope.config import LLMConfig, load_config, load_llm_config
from ragscope.eval.coverage import citation_coverage, sentences
from ragscope.eval.stats import holm, paired_bootstrap_ci, paired_randomization_test
from ragscope.generate.answer import answer_question, build_prompt, parse_citations
from ragscope.llm import make_client
from ragscope.llm.base import LLMClient

SEED = 42
N_RESAMPLES = 10_000
MAX_RECALL_DROP = 0.03
MAX_UNCITED_RISE = 0.03
MAX_UNINDEXED_DROP = 0.065
CANDIDATE_ARMS = ("arm2", "arm3", "arm4")
POSTHOC_ARMS = ("arm4b",)
DEFAULT_ARM1_LABEL = "qwen3.5-4b-awq (cite-check)"
DEFAULT_ARM1_SERVER = "vLLM WSL2 (qwen3.5-4b-awq, c=1)"

# Pre-committed verbatim in docs/EVAL_PROTOCOL.md section 14 before any retrieval or generation.
BROAD_QUESTIONS: list[dict[str, str]] = [
    {
        "qid": "broad-01",
        "style": "methods",
        "category": "cs.LG",
        "question": (
            "What approaches are used to improve reinforcement learning post-training "
            "for reasoning in large language models?"
        ),
    },
    {
        "qid": "broad-02",
        "style": "methods",
        "category": "cs.CV",
        "question": (
            "What methods are used to improve temporal consistency and physical realism "
            "in video generation models?"
        ),
    },
    {
        "qid": "broad-03",
        "style": "methods",
        "category": "cs.CR",
        "question": (
            "What defense methods are used to protect large language models and AI agents "
            "against prompt injection attacks?"
        ),
    },
    {
        "qid": "broad-04",
        "style": "methods",
        "category": "stat.ML",
        "question": (
            "What methods are used for conformal prediction and uncertainty quantification "
            "in machine learning?"
        ),
    },
    {
        "qid": "broad-05",
        "style": "challenges",
        "category": "cs.LG",
        "question": (
            "What challenges and limitations are reported in federated learning "
            "with heterogeneous and non-IID data?"
        ),
    },
    {
        "qid": "broad-06",
        "style": "challenges",
        "category": "cs.CL",
        "question": (
            "What challenges and limitations are reported for multilingual large language "
            "models in low-resource languages?"
        ),
    },
    {
        "qid": "broad-07",
        "style": "challenges",
        "category": "cs.RO",
        "question": (
            "What challenges and limitations are reported in vision-language-action models "
            "for robotic manipulation?"
        ),
    },
    {
        "qid": "broad-08",
        "style": "comparative",
        "category": "cs.CL",
        "question": (
            "How do different architectures and methods handle long-context processing "
            "in large language models?"
        ),
    },
    {
        "qid": "broad-09",
        "style": "comparative",
        "category": "cs.AI",
        "question": (
            "How do different multi-agent LLM frameworks approach coordination, "
            "communication, and planning?"
        ),
    },
    {
        "qid": "broad-10",
        "style": "comparative",
        "category": "cs.IR",
        "question": (
            "How do different approaches integrate large language models into sequential "
            "and generative recommendation systems?"
        ),
    },
    {
        "qid": "broad-11",
        "style": "benchmarks",
        "category": "cs.SE",
        "question": (
            "What benchmarks and applications are studied for LLM-based automated "
            "software engineering and program repair?"
        ),
    },
    {
        "qid": "broad-12",
        "style": "benchmarks",
        "category": "cs.CV",
        "question": (
            "What benchmarks and clinical applications are studied for medical "
            "vision-language foundation models?"
        ),
    },
]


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
    """Read, update, and atomically write JSON under an exclusive lock file."""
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


def _cache_key(cfg: LLMConfig, prompt: str, system: str | None) -> str:
    """Matches CachedClient._key(..., repeat=None) exactly without requiring a live client."""
    fields = {
        "backend": cfg.backend,
        "model": cfg.model,
        "prompt": prompt,
        "system": system,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "seed": cfg.seed,
    }
    raw = json.dumps(fields, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def recover_cached_entry(
    cache_dir: Path, cfg: LLMConfig, question: str, sources: list[dict], version: str
) -> dict | None:
    """Return cached generation dict offline, or None if missing/corrupt."""
    system, prompt = build_prompt(question, sources, version=version)
    key = _cache_key(cfg, prompt, system)
    path = Path(cache_dir) / "llm" / key[:2] / f"{key}.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def classify_citation(
    gold: str | None,
    gold_in_sources: bool,
    cited: list[str],
    abstained: bool,
    uncited: bool,
) -> str:
    """Partition an answer into mutually exclusive citation buckets.

    Abstentions are always 'abstained' (even if the text also contained bracketed citations).
    """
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


def _diff_block(
    old_vals: list[float], new_vals: list[float], old_val: float, new_val: float
) -> dict:
    """Paired difference (new - old) with 95% bootstrap CI and two-sided randomization p."""
    mean, lo, hi = paired_bootstrap_ci(new_vals, old_vals, n_resamples=N_RESAMPLES, seed=SEED)
    p = paired_randomization_test(new_vals, old_vals, n_resamples=N_RESAMPLES, seed=SEED)
    return {
        "old": float(old_val),
        "new": float(new_val),
        "difference": {"mean": float(mean), "ci_low": float(lo), "ci_high": float(hi)},
        "n": len(old_vals),
        "p": float(p),
    }


def _uncited_sentence_stats(rows: list[dict], arm: str) -> dict:
    """Macro and micro uncited sentence rate over non-abstained answerable answers."""
    non_abs = [r for r in rows if r["type"] == "answerable" and not r[arm]["abstained"]]
    rates: list[float] = []
    uncited_sents = 0
    total_sents = 0
    empty_non_abstained = 0
    invalid_total = 0
    for r in rows:
        invalid_total += len(r[arm].get("invalid_citations") or [])
    for r in non_abs:
        text = r[arm].get("text") or ""
        n_sources = len(r["sources"])
        parts = sentences(text)
        if not parts:
            empty_non_abstained += 1
            rates.append(1.0)
            continue
        cov = citation_coverage(text, n_sources)
        rates.append(1.0 if cov is None else 1.0 - cov)
        total_sents += len(parts)
        uncited_sents += sum(not bool(parse_citations(p, n_sources)[0]) for p in parts)
    return {
        "n_non_abstained": len(non_abs),
        "empty_non_abstained": empty_non_abstained,
        "macro": float(np.mean(rates)) if rates else None,
        "micro": (uncited_sents / total_sents) if total_sents else None,
        "uncited_sentences": uncited_sents,
        "total_sentences": total_sents,
        "invalid_citations": invalid_total,
    }


def _latency_stats(rows: list[dict], arm: str, server_label: str) -> dict:
    secs = [r[arm]["seconds"] for r in rows if r[arm].get("seconds") is not None]
    ms = [s * 1000.0 for s in secs]
    return {
        "p50": float(np.percentile(ms, 50)) if ms else None,
        "p95": float(np.percentile(ms, 95)) if ms else None,
        "n_timed": len(ms),
        "n_missing": len(rows) - len(ms),
        "server_label": server_label,
    }


def _token_stats(rows: list[dict], arm: str) -> dict:
    ins = [r[arm]["input_tokens"] for r in rows if r[arm].get("input_tokens") is not None]
    outs = [r[arm]["output_tokens"] for r in rows if r[arm].get("output_tokens") is not None]
    return {
        "max_input_tokens": int(max(ins)) if ins else None,
        "total_input_tokens": int(sum(ins)) if ins else None,
        "max_output_tokens": int(max(outs)) if outs else None,
        "total_output_tokens": int(sum(outs)) if outs else None,
        "n_truncated": sum(bool(r[arm].get("truncated")) for r in rows),
    }


def summarize_arm(rows: list[dict], arm: str, *, server_label: str = "") -> dict:
    """Compute all round 1 metrics for one arm."""
    answerable = [r for r in rows if r["type"] == "answerable"]
    gold_in = [r for r in answerable if r["gold_in_sources"]]
    gold_missing = [r for r in answerable if not r["gold_in_sources"]]
    unindexed = [r for r in rows if r["type"] == "unindexed" and not r.get("flagged")]
    unindexed_flagged = [r for r in rows if r["type"] == "unindexed" and r.get("flagged")]
    traps = [r for r in rows if r["type"] == "trap"]

    def buckets(subset: list[dict]) -> dict[str, int]:
        counts = {
            "only_gold": 0,
            "gold_plus_other": 0,
            "only_wrong": 0,
            "abstained": 0,
            "uncited": 0,
        }
        for r in subset:
            b = r[arm]["bucket"]
            counts[b] = counts.get(b, 0) + 1
        return counts

    gb = buckets(gold_in)
    n_gi = len(gold_in)
    other_count = gb["gold_plus_other"] + gb["only_wrong"]

    n_ans = len(answerable)
    cited_gold_240 = sum(
        (not r[arm]["abstained"]) and (r["gold"] in set(r[arm]["cited"])) for r in answerable
    )
    cited_gold_222 = sum(
        (not r[arm]["abstained"]) and (r["gold"] in set(r[arm]["cited"])) for r in gold_in
    )
    abstained_with_citations = sum(r[arm]["abstained"] and bool(r[arm]["cited"]) for r in rows)

    mb = buckets(gold_missing)
    n_gm = len(gold_missing)
    n_uni = len(unindexed)
    n_uf = len(unindexed_flagged)
    n_trap = len(traps)

    uni_abs = sum(r[arm]["abstained"] for r in unindexed)
    uf_abs = sum(r[arm]["abstained"] for r in unindexed_flagged)
    trap_abs = sum(r[arm]["abstained"] for r in traps)

    return {
        "answerable": {
            "n": n_ans,
            "gold_cited_count": cited_gold_240,
            "citation_recall": (cited_gold_240 / n_ans) if n_ans else None,
            "gold_cited_given_hit": (cited_gold_222 / n_gi) if n_gi else None,
            "abstained": sum(r[arm]["abstained"] for r in answerable),
            "uncited": sum(r[arm]["uncited"] for r in answerable),
        },
        "gold_in_sources": {
            "n": n_gi,
            **gb,
            "other_paper_count": other_count,
            "other_paper_rate": (other_count / n_gi) if n_gi else None,
            "gold_plus_other_rate": (gb["gold_plus_other"] / n_gi) if n_gi else None,
            "only_wrong_rate": (gb["only_wrong"] / n_gi) if n_gi else None,
            "only_gold_rate": (gb["only_gold"] / n_gi) if n_gi else None,
            "unnecessary_abstention_rate": (gb["abstained"] / n_gi) if n_gi else None,
        },
        "gold_missing": {
            "n": n_gm,
            "abstained": mb["abstained"],
            "only_wrong": mb["only_wrong"],
            "uncited": mb["uncited"],
            "abstention_rate": (mb["abstained"] / n_gm) if n_gm else None,
        },
        "uncited_sentences": _uncited_sentence_stats(rows, arm),
        "unindexed": {
            "n": n_uni,
            "abstained": uni_abs,
            "abstention_rate": (uni_abs / n_uni) if n_uni else None,
        },
        "unindexed_flagged": {
            "n": n_uf,
            "abstained": uf_abs,
            "abstention_rate": (uf_abs / n_uf) if n_uf else None,
        },
        "trap": {
            "n": n_trap,
            "abstained": trap_abs,
            "exact_refusal_rate": (trap_abs / n_trap) if n_trap else None,
        },
        "abstained_with_citations": abstained_with_citations,
        "tokens": _token_stats(rows, arm),
        "latency_ms": _latency_stats(rows, arm, server_label),
    }


def check_eligibility(arm1_m: dict, arm_m: dict, vs: dict) -> tuple[bool, list[str]]:
    """Apply the pre-committed round 2 eligibility rule (EVAL_PROTOCOL section 14)."""
    reasons: list[str] = []
    prim = vs["primary"]
    if prim["difference"]["ci_high"] >= 0:
        reasons.append(
            f"other-paper 95% CI crosses 0 (ci_high={prim['difference']['ci_high']:.4f})"
        )
    if prim.get("p_holm", 1.0) >= 0.05:
        reasons.append(f"Holm p >= 0.05 (p_holm={prim.get('p_holm', 1.0):.4f})")

    og1 = arm1_m["gold_in_sources"]["only_gold"]
    ogx = arm_m["gold_in_sources"]["only_gold"]
    if ogx <= og1:
        reasons.append(f"only_gold did not increase ({ogx} <= {og1})")

    r1 = arm1_m["answerable"]["gold_cited_given_hit"]
    rx = arm_m["answerable"]["gold_cited_given_hit"]
    if r1 is not None and rx is not None and (rx - r1) < -MAX_RECALL_DROP - 1e-12:
        reasons.append(f"gold_cited_given_hit dropped by {r1 - rx:.4f} (> {MAX_RECALL_DROP})")

    u1 = arm1_m["uncited_sentences"]["macro"]
    ux = arm_m["uncited_sentences"]["macro"]
    if u1 is not None and ux is not None and (ux - u1) > MAX_UNCITED_RISE + 1e-12:
        reasons.append(f"macro uncited sentence rate rose by {ux - u1:.4f} (> {MAX_UNCITED_RISE})")

    un1 = arm1_m["unindexed"]["abstention_rate"]
    unx = arm_m["unindexed"]["abstention_rate"]
    if un1 is not None and unx is not None and (unx - un1) < -MAX_UNINDEXED_DROP - 1e-12:
        reasons.append(f"unindexed refusal dropped by {un1 - unx:.4f} (> {MAX_UNINDEXED_DROP})")

    return (len(reasons) == 0), reasons


def check_posthoc_guardrails(arm1_m: dict, arm_m: dict, vs: dict) -> tuple[bool, list[str]]:
    """Apply the same guardrails to a post-hoc arm using raw p (outside Round 1 Holm)."""
    reasons: list[str] = []
    prim = vs["primary"]
    if prim["difference"]["ci_high"] >= 0:
        reasons.append(
            f"other-paper 95% CI crosses 0 (ci_high={prim['difference']['ci_high']:.4f})"
        )
    if prim["p"] >= 0.05:
        reasons.append(f"raw p >= 0.05 (p={prim['p']:.4f})")

    og1 = arm1_m["gold_in_sources"]["only_gold"]
    ogx = arm_m["gold_in_sources"]["only_gold"]
    if ogx <= og1:
        reasons.append(f"only_gold did not increase ({ogx} <= {og1})")

    r1 = arm1_m["answerable"]["gold_cited_given_hit"]
    rx = arm_m["answerable"]["gold_cited_given_hit"]
    if r1 is not None and rx is not None and (rx - r1) < -MAX_RECALL_DROP - 1e-12:
        reasons.append(f"gold_cited_given_hit dropped by {r1 - rx:.4f} (> {MAX_RECALL_DROP})")

    u1 = arm1_m["uncited_sentences"]["macro"]
    ux = arm_m["uncited_sentences"]["macro"]
    if u1 is not None and ux is not None and (ux - u1) > MAX_UNCITED_RISE + 1e-12:
        reasons.append(f"macro uncited sentence rate rose by {ux - u1:.4f} (> {MAX_UNCITED_RISE})")

    un1 = arm1_m["unindexed"]["abstention_rate"]
    unx = arm_m["unindexed"]["abstention_rate"]
    if un1 is not None and unx is not None and (unx - un1) < -MAX_UNINDEXED_DROP - 1e-12:
        reasons.append(f"unindexed refusal dropped by {un1 - unx:.4f} (> {MAX_UNINDEXED_DROP})")

    return (len(reasons) == 0), reasons


def compare_arms(rows: list[dict], arms_meta: dict[str, dict]) -> dict:
    """Summarize completed arms, paired differences vs arm1, Holm correction, and eligibility."""
    per_arm: dict[str, dict] = {}
    for arm, meta in arms_meta.items():
        if meta.get("status") == "completed":
            per_arm[arm] = summarize_arm(rows, arm, server_label=meta.get("server_label", ""))

    gold_in = [r for r in rows if r["type"] == "answerable" and r["gold_in_sources"]]
    answerable = [r for r in rows if r["type"] == "answerable"]
    gold_missing = [r for r in rows if r["type"] == "answerable" and not r["gold_in_sources"]]
    unindexed = [r for r in rows if r["type"] == "unindexed" and not r.get("flagged")]
    traps = [r for r in rows if r["type"] == "trap"]

    def other_vec(arm: str) -> list[float]:
        return [float(r[arm]["bucket"] in ("gold_plus_other", "only_wrong")) for r in gold_in]

    def recall_vec(subset: list[dict], arm: str) -> list[float]:
        return [
            float((not r[arm]["abstained"]) and (r["gold"] in set(r[arm]["cited"]))) for r in subset
        ]

    def abs_vec(subset: list[dict], arm: str) -> list[float]:
        return [float(r[arm]["abstained"]) for r in subset]

    active = [a for a in CANDIDATE_ARMS if arms_meta.get(a, {}).get("status") == "completed"]
    vs_arm1: dict[str, dict] = {}
    raw_ps: list[float] = []

    for arm in active:
        a1_other = other_vec("arm1")
        ax_other = other_vec(arm)
        prim = _diff_block(
            a1_other,
            ax_other,
            per_arm["arm1"]["gold_in_sources"]["other_paper_rate"],
            per_arm[arm]["gold_in_sources"]["other_paper_rate"],
        )
        raw_ps.append(prim["p"])

        entry: dict = {"primary": prim}
        entry["citation_recall_222"] = _diff_block(
            recall_vec(gold_in, "arm1"),
            recall_vec(gold_in, arm),
            per_arm["arm1"]["answerable"]["gold_cited_given_hit"],
            per_arm[arm]["answerable"]["gold_cited_given_hit"],
        )
        entry["citation_recall_240"] = _diff_block(
            recall_vec(answerable, "arm1"),
            recall_vec(answerable, arm),
            per_arm["arm1"]["answerable"]["citation_recall"],
            per_arm[arm]["answerable"]["citation_recall"],
        )
        if unindexed:
            entry["unindexed_refused"] = _diff_block(
                abs_vec(unindexed, "arm1"),
                abs_vec(unindexed, arm),
                per_arm["arm1"]["unindexed"]["abstention_rate"],
                per_arm[arm]["unindexed"]["abstention_rate"],
            )
        if gold_missing:
            entry["gold_missing_refused"] = _diff_block(
                abs_vec(gold_missing, "arm1"),
                abs_vec(gold_missing, arm),
                per_arm["arm1"]["gold_missing"]["abstention_rate"],
                per_arm[arm]["gold_missing"]["abstention_rate"],
            )
        if traps:
            entry["trap_exact_refused"] = _diff_block(
                abs_vec(traps, "arm1"),
                abs_vec(traps, arm),
                per_arm["arm1"]["trap"]["exact_refusal_rate"],
                per_arm[arm]["trap"]["exact_refusal_rate"],
            )
        vs_arm1[arm] = entry

    adj_ps = holm(raw_ps) if raw_ps else []
    for arm, p_adj in zip(active, adj_ps, strict=True):
        vs_arm1[arm]["primary"]["p_holm"] = float(p_adj)
        ok, reasons = check_eligibility(per_arm["arm1"], per_arm[arm], vs_arm1[arm])
        vs_arm1[arm]["eligible"] = ok
        vs_arm1[arm]["eligibility_reasons"] = reasons

    for arm in CANDIDATE_ARMS:
        meta = arms_meta.get(arm)
        if meta and meta.get("status") == "skipped":
            reason = meta.get("skipped_reason") or "skipped"
            vs_arm1[arm] = {
                "eligible": False,
                "eligibility_reasons": [f"skipped: {reason}"],
            }

    post_hoc: dict[str, dict] = {}
    for arm in POSTHOC_ARMS:
        if arms_meta.get(arm, {}).get("status") != "completed":
            continue
        prim = _diff_block(
            other_vec("arm1"),
            other_vec(arm),
            per_arm["arm1"]["gold_in_sources"]["other_paper_rate"],
            per_arm[arm]["gold_in_sources"]["other_paper_rate"],
        )
        entry = {
            "primary": prim,
            "citation_recall_222": _diff_block(
                recall_vec(gold_in, "arm1"),
                recall_vec(gold_in, arm),
                per_arm["arm1"]["answerable"]["gold_cited_given_hit"],
                per_arm[arm]["answerable"]["gold_cited_given_hit"],
            ),
            "citation_recall_240": _diff_block(
                recall_vec(answerable, "arm1"),
                recall_vec(answerable, arm),
                per_arm["arm1"]["answerable"]["citation_recall"],
                per_arm[arm]["answerable"]["citation_recall"],
            ),
        }
        if unindexed:
            entry["unindexed_refused"] = _diff_block(
                abs_vec(unindexed, "arm1"),
                abs_vec(unindexed, arm),
                per_arm["arm1"]["unindexed"]["abstention_rate"],
                per_arm[arm]["unindexed"]["abstention_rate"],
            )
        if gold_missing:
            entry["gold_missing_refused"] = _diff_block(
                abs_vec(gold_missing, "arm1"),
                abs_vec(gold_missing, arm),
                per_arm["arm1"]["gold_missing"]["abstention_rate"],
                per_arm[arm]["gold_missing"]["abstention_rate"],
            )
        if traps:
            entry["trap_exact_refused"] = _diff_block(
                abs_vec(traps, "arm1"),
                abs_vec(traps, arm),
                per_arm["arm1"]["trap"]["exact_refusal_rate"],
                per_arm[arm]["trap"]["exact_refusal_rate"],
            )
        ok, reasons = check_posthoc_guardrails(per_arm["arm1"], per_arm[arm], entry)
        entry["passes_guardrails"] = ok
        entry["guardrail_reasons"] = reasons
        post_hoc[arm] = entry

    return {
        "active_candidates": active,
        "holm_family_size": len(active),
        "per_arm": per_arm,
        "vs_arm1": vs_arm1,
        "post_hoc": post_hoc,
    }


def _arm_record_from_answer(ans, gold: str | None, gold_in_sources: bool) -> dict:
    return {
        "text": ans.text,
        "cited": ans.cited_doc_ids,
        "invalid_citations": ans.invalid_citations,
        "abstained": ans.abstained,
        "uncited": ans.uncited,
        "seconds": ans.seconds,
        "cached": ans.cached,
        "truncated": ans.truncated,
        "bucket": classify_citation(
            gold, gold_in_sources, ans.cited_doc_ids, ans.abstained, ans.uncited
        ),
    }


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
    """Run one arm sequentially (workers=1) over the frozen 318 rows."""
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
        rec = _arm_record_from_answer(ans, r["gold"], r["gold_in_sources"])
        rec["input_tokens"] = tap.in_tok
        rec["output_tokens"] = tap.out_tok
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
        "skipped_reason": None,
    }

    def _merge(latest: dict) -> None:
        if latest["arms"].get(arm, {}).get("status") == "completed":
            raise SystemExit(f"{arm} is already completed in {out_path}")
        for row in latest["rows"]:
            row[arm] = arm_results[row["qid"]]
        latest["arms"][arm] = meta

    return _update_json_locked(out_path, _merge)


def cmd_init(args: argparse.Namespace) -> None:
    out_path = args.results_dir / "arxiv" / "model_comparison.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; refusing to overwrite")
    src_path = args.results_dir / "arxiv" / "prompt_final.json"
    pf = load_json(src_path)
    cfg = load_llm_config(args.arm1_config)

    rows: list[dict] = []
    hits = 0
    mismatches = 0
    for r in pf["rows"]:
        srcs = r["sources"]
        src_ids = {s["doc_id"] for s in srcs}
        gold = r["gold"]
        gold_in = bool(gold and gold in src_ids)
        arm1_pf = r["cite-check"]
        text = arm1_pf["text"] or ""
        cited = list(arm1_pf["cited"])
        abstained = bool(arm1_pf["abstained"])
        uncited = (not abstained) and (not cited)
        _, invalid = parse_citations(text, len(srcs))

        entry = recover_cached_entry(args.cache_dir, cfg, r["question"], srcs, "cite-check")
        if entry is not None:
            hits += 1
            if entry.get("text", "") != text:
                mismatches += 1

        rows.append(
            {
                "qid": r["qid"],
                "type": r["type"],
                "gold": gold,
                "flagged": bool(r.get("flagged", False)),
                "gold_in_sources": gold_in,
                "question": r["question"],
                "sources": srcs,
                "arm1": {
                    "text": text,
                    "cited": cited,
                    "invalid_citations": invalid,
                    "abstained": abstained,
                    "uncited": uncited,
                    "seconds": entry.get("seconds") if entry else None,
                    "input_tokens": entry.get("input_tokens") if entry else None,
                    "output_tokens": entry.get("output_tokens") if entry else None,
                    "cached": entry is not None,
                    "truncated": (
                        int(entry.get("output_tokens") or 0) >= cfg.max_tokens if entry else False
                    ),
                    "bucket": classify_citation(gold, gold_in, cited, abstained, uncited),
                },
            }
        )

    if hits != len(rows) or mismatches != 0:
        raise SystemExit(
            f"Arm 1 cache verification failed: {hits}/{len(rows)} hits, {mismatches} mismatches"
        )

    data = {
        "source_file": "results/arxiv/prompt_final.json",
        "seed": SEED,
        "n_resamples": N_RESAMPLES,
        "arms": {
            "arm1": {
                "label": DEFAULT_ARM1_LABEL,
                "backend": cfg.backend,
                "model": cfg.model,
                "prompt_version": "cite-check",
                "server_label": DEFAULT_ARM1_SERVER,
                "status": "completed",
                "skipped_reason": None,
            }
        },
        "rows": rows,
        "broad": [],
        "summary": None,
    }
    save_json(out_path, data)
    s1 = summarize_arm(rows, "arm1", server_label=DEFAULT_ARM1_SERVER)
    print(
        f"init OK: {len(rows)} rows, {hits}/{len(rows)} cache hits, 0 mismatches, "
        f"arm1 p50={s1['latency_ms']['p50']:.1f} ms, "
        f"other_paper={s1['gold_in_sources']['other_paper_count']}/{s1['gold_in_sources']['n']} "
        f"({s1['gold_in_sources']['other_paper_rate']:.4f})"
    )


def cmd_broad_sources(args: argparse.Namespace) -> None:
    from ragscope.data.arxiv import load_arxiv
    from ragscope.pipeline import Pipeline

    out_path = args.results_dir / "arxiv" / "model_comparison.json"
    data = load_json(out_path)
    pipe_cfg = load_config(args.pipeline_config)
    # Keep existing BM25 cache untouched while using current plain-1 BM25 logic.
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
    broad: list[dict] = []
    for q in BROAD_QUESTIONS:
        res = pipeline.run(q["question"], pipe_cfg.retrieval, pipe_cfg.rerank, pipe_cfg.k)
        top5 = list(res.ranking.items())[:5]
        broad.append(
            {
                **q,
                "sources": [
                    {
                        "doc_id": doc_id,
                        "score": float(score),
                        "title": corpus.docs[doc_id].title,
                        "text": corpus.docs[doc_id].text,
                    }
                    for doc_id, score in top5
                ],
                "answers": {},
            }
        )
        print(f"[broad-sources] {q['qid']}: {[d for d, _ in top5]}", flush=True)
    data["broad"] = broad
    save_json(out_path, data)
    print(f"broad-sources OK: {len(broad)} questions saved")


def cmd_arm(args: argparse.Namespace) -> None:
    out_path = args.results_dir / "arxiv" / "model_comparison.json"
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
    s = summarize_arm(data["rows"], args.arm, server_label=args.server_label)
    print(
        f"{args.arm} DONE: other_paper="
        f"{s['gold_in_sources']['other_paper_count']}/{s['gold_in_sources']['n']} "
        f"only_gold={s['gold_in_sources']['only_gold']} "
        f"max_in={s['tokens']['max_input_tokens']} "
        f"truncated={s['tokens']['n_truncated']} "
        f"p50={s['latency_ms']['p50']:.1f} ms"
    )


def cmd_skip(args: argparse.Namespace) -> None:
    out_path = args.results_dir / "arxiv" / "model_comparison.json"

    def _mark(latest: dict) -> None:
        latest["arms"][args.arm] = {
            "label": args.label,
            "status": "skipped",
            "skipped_reason": args.reason,
        }

    _update_json_locked(out_path, _mark)
    print(f"{args.arm} marked skipped: {args.reason}")


def cmd_broad_answers(args: argparse.Namespace) -> None:
    out_path = args.results_dir / "arxiv" / "model_comparison.json"
    data = load_json(out_path)
    if len(data.get("broad", [])) != len(BROAD_QUESTIONS):
        raise SystemExit("Run broad-sources first")
    cfg = load_llm_config(args.llm_config)
    llm = make_client(cfg, args.cache_dir)
    for item in data["broad"]:
        ans = answer_question(llm, item["question"], item["sources"], version=args.prompt)
        item.setdefault("answers", {})[args.arm] = {
            "text": ans.text,
            "cited": ans.cited_doc_ids,
            "invalid_citations": ans.invalid_citations,
            "abstained": ans.abstained,
            "seconds": ans.seconds,
            "cached": ans.cached,
            "truncated": ans.truncated,
        }
        print(f"[broad-{args.arm}] {item['qid']}: cited={ans.cited_doc_ids}", flush=True)
    save_json(out_path, data)
    print(f"broad-answers {args.arm} OK")


def cmd_summarize(args: argparse.Namespace) -> None:
    out_path = args.results_dir / "arxiv" / "model_comparison.json"

    def _write_summary(latest: dict) -> None:
        latest["summary"] = compare_arms(latest["rows"], latest["arms"])

    data = _update_json_locked(out_path, _write_summary)
    summary = data["summary"]
    print(f"Holm family size: {summary['holm_family_size']} ({summary['active_candidates']})")
    for arm, m in summary["per_arm"].items():
        gi = m["gold_in_sources"]
        ans = m["answerable"]
        us = m["uncited_sentences"]
        lat = m["latency_ms"]
        print(
            f"  {arm} ({lat['server_label']}): other={gi['other_paper_count']}/{gi['n']} "
            f"({gi['other_paper_rate']:.3f}, g+o={gi['gold_plus_other']}, "
            f"only_w={gi['only_wrong']}), "
            f"only_gold={gi['only_gold']}, rec222={ans['gold_cited_given_hit']:.3f}, "
            f"rec240={ans['citation_recall']:.3f}, unc_macro={us['macro']:.3f}, "
            f"unidx={m['unindexed']['abstained']}/{m['unindexed']['n']}, "
            f"trap_abs={m['trap']['abstained']}/{m['trap']['n']}, p50={lat['p50']:.0f}ms"
        )
    for arm, vs in summary["vs_arm1"].items():
        if "primary" in vs:
            d = vs["primary"]["difference"]
            print(
                f"  vs arm1 {arm}: diff={d['mean']:+.3f} "
                f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}], "
                f"p={vs['primary']['p']:.4f}, p_holm={vs['primary']['p_holm']:.4f}, "
                f"eligible={vs['eligible']} reasons={vs['eligibility_reasons']}"
            )
        else:
            print(f"  vs arm1 {arm}: eligible={vs['eligible']} reasons={vs['eligibility_reasons']}")
    post_hoc = summary.get("post_hoc") or {}
    if post_hoc:
        print("Post-hoc (outside Round 1 Holm):")
        for arm, ph in post_hoc.items():
            d = ph["primary"]["difference"]
            print(
                f"  vs arm1 {arm}: diff={d['mean']:+.3f} "
                f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}], "
                f"p={ph['primary']['p']:.4f}, "
                f"passes_guardrails={ph['passes_guardrails']} "
                f"reasons={ph['guardrail_reasons']}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="M6 round 1 model and prompt comparison.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--results-dir", type=Path, default=Path("results"))
    p_init.add_argument("--cache-dir", type=Path, default=Path("cache"))
    p_init.add_argument(
        "--arm1-config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "llm" / "vllm.yaml",
    )

    p_bs = sub.add_parser("broad-sources")
    p_bs.add_argument("--results-dir", type=Path, default=Path("results"))
    p_bs.add_argument("--data-dir", type=Path, default=Path("data/processed/arxiv"))
    p_bs.add_argument(
        "--pipeline-config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "arxiv" / "final_frozen.yaml",
    )

    p_arm = sub.add_parser("arm")
    p_arm.add_argument("--arm", choices=CANDIDATE_ARMS + POSTHOC_ARMS, required=True)
    p_arm.add_argument("--llm-config", type=Path, required=True)
    p_arm.add_argument("--prompt", required=True)
    p_arm.add_argument("--server-label", required=True)
    p_arm.add_argument("--results-dir", type=Path, default=Path("results"))
    p_arm.add_argument("--cache-dir", type=Path, default=Path("cache"))

    p_skip = sub.add_parser("skip")
    p_skip.add_argument("--arm", choices=CANDIDATE_ARMS, required=True)
    p_skip.add_argument("--label", default="qwen3.5:9b (cite-check)")
    p_skip.add_argument("--reason", required=True)
    p_skip.add_argument("--results-dir", type=Path, default=Path("results"))

    p_ba = sub.add_parser("broad-answers")
    p_ba.add_argument("--arm", choices=("arm1", "arm2"), required=True)
    p_ba.add_argument("--llm-config", type=Path, required=True)
    p_ba.add_argument("--prompt", required=True)
    p_ba.add_argument("--results-dir", type=Path, default=Path("results"))
    p_ba.add_argument("--cache-dir", type=Path, default=Path("cache"))

    p_sum = sub.add_parser("summarize")
    p_sum.add_argument("--results-dir", type=Path, default=Path("results"))
    p_sum.add_argument("--cache-dir", type=Path, default=Path("cache"))

    args = parser.parse_args()
    {
        "init": cmd_init,
        "broad-sources": cmd_broad_sources,
        "arm": cmd_arm,
        "skip": cmd_skip,
        "broad-answers": cmd_broad_answers,
        "summarize": cmd_summarize,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
