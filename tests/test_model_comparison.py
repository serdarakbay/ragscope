"""Unit tests for M6 round 1 model and prompt comparison (pure, no GPU/Qdrant/API)."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from ragscope.config import LLMConfig
from ragscope.generate.answer import ABSTAIN_PHRASE, LOCAL_VERSION, PROMPT_VERSION, SYSTEMS
from ragscope.llm import FakeLLM

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
EXPECTED_SCOPE = (
    " If the question is about a specific paper, method, or study, answer using only the "
    "matching source; ignore the other sources and do not summarize them or say what they omit. "
    "Never combine facts from different sources as if they belonged to the same paper or method, "
    "even if two papers share a similar name. Only cite multiple sources when the question asks "
    "broadly across papers, and keep each paper's claims clearly separate."
)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def comp(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return _load("compare_models")


def _sources(ids=("a", "b", "c", "d", "e")) -> list[dict]:
    return [{"doc_id": d, "title": f"Title {d}", "text": f"Abstract of {d}."} for d in ids]


def _make_row(
    qid: str,
    kind: str,
    gold: str | None,
    *,
    flagged: bool = False,
    sources: list[dict] | None = None,
) -> dict:
    srcs = sources if sources is not None else _sources()
    src_ids = {s["doc_id"] for s in srcs}
    return {
        "qid": qid,
        "type": kind,
        "gold": gold,
        "flagged": flagged,
        "gold_in_sources": bool(gold and gold in src_ids),
        "question": f"Question {qid}?",
        "sources": srcs,
    }


def _arm_entry(
    text: str,
    cited: list[str],
    *,
    abstained: bool = False,
    uncited: bool = False,
    invalid_citations: list[int] | None = None,
    seconds: float | None = 1.0,
    input_tokens: int | None = 100,
    output_tokens: int | None = 20,
    n_sources: int = 5,
    gold: str | None = None,
    gold_in_sources: bool = False,
    comp=None,
) -> dict:
    return {
        "text": text,
        "cited": cited,
        "invalid_citations": invalid_citations or [],
        "abstained": abstained,
        "uncited": uncited,
        "seconds": seconds,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "bucket": comp.classify_citation(gold, gold_in_sources, cited, abstained, uncited),
    }


def test_frozen_prompt_and_defaults():
    assert PROMPT_VERSION == "m3-v1"
    assert LOCAL_VERSION == "cite-check"
    assert "cite-check-scope" in SYSTEMS
    assert SYSTEMS["cite-check-scope"] == SYSTEMS["cite-check"] + EXPECTED_SCOPE


def test_tune_prompt_versions_pinned(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    tp = _load("tune_prompt")
    assert tp.VERSIONS == ("m3-v1", "cite-rule", "cite-example", "cite-check")
    assert "cite-check-scope" not in tp.VERSIONS


def test_classify_citation_buckets(comp):
    assert comp.classify_citation("a", True, ["a"], False, False) == "only_gold"
    assert comp.classify_citation("a", True, ["a", "b"], False, False) == "gold_plus_other"
    assert comp.classify_citation("a", True, ["b"], False, False) == "only_wrong"
    assert comp.classify_citation("a", True, [], True, False) == "abstained"
    assert comp.classify_citation("a", True, ["a", "b"], True, False) == "abstained"
    assert comp.classify_citation("a", True, [], False, True) == "uncited"
    assert comp.classify_citation("a", False, [], True, False) == "abstained"
    assert comp.classify_citation("a", False, ["b"], False, False) == "only_wrong"
    assert comp.classify_citation("a", False, [], False, True) == "uncited"


def test_summarize_arm_slices_and_uncited_sentence_rate(comp):
    rows = [
        _make_row("q1", "answerable", "a"),
        _make_row("q2", "answerable", "a"),
        _make_row("q3", "answerable", "a"),
        _make_row("q4", "answerable", "a"),
        _make_row("q5", "answerable", "z"),  # gold missing
        _make_row("q6", "answerable", "z"),  # gold missing
        _make_row("u1", "unindexed", None, flagged=False),
        _make_row("u2", "unindexed", None, flagged=True),
        _make_row("t1", "trap", None),
    ]
    answers = {
        "q1": _arm_entry(
            "Fact one [1]. Fact two [1].", ["a"], gold="a", gold_in_sources=True, comp=comp
        ),
        "q2": _arm_entry(
            "Fact one [1]. Extra [2].", ["a", "b"], gold="a", gold_in_sources=True, comp=comp
        ),
        "q3": _arm_entry("Wrong only [2].", ["b"], gold="a", gold_in_sources=True, comp=comp),
        "q4": _arm_entry(
            ABSTAIN_PHRASE, [], abstained=True, gold="a", gold_in_sources=True, comp=comp
        ),
        "q5": _arm_entry(
            ABSTAIN_PHRASE, [], abstained=True, gold="z", gold_in_sources=False, comp=comp
        ),
        "q6": _arm_entry(
            "Claim one [1]. Claim two.", ["a"], gold="z", gold_in_sources=False, comp=comp
        ),
        "u1": _arm_entry(ABSTAIN_PHRASE, [], abstained=True, comp=comp),
        "u2": _arm_entry("Answered flagged [1].", ["a"], comp=comp),
        "t1": _arm_entry(ABSTAIN_PHRASE, [], abstained=True, comp=comp),
    }
    for r in rows:
        r["arm1"] = answers[r["qid"]]

    s = comp.summarize_arm(rows, "arm1", server_label="test-srv")
    g = s["gold_in_sources"]
    assert (g["n"], g["only_gold"], g["gold_plus_other"], g["only_wrong"], g["abstained"]) == (
        4,
        1,
        1,
        1,
        1,
    )
    assert g["other_paper_rate"] == pytest.approx(0.5)
    assert g["gold_plus_other_rate"] == pytest.approx(0.25)
    assert g["only_wrong_rate"] == pytest.approx(0.25)
    assert g["only_gold_rate"] == pytest.approx(0.25)
    assert g["unnecessary_abstention_rate"] == pytest.approx(0.25)

    assert s["answerable"]["n"] == 6
    assert s["answerable"]["citation_recall"] == pytest.approx(2 / 6)
    assert s["answerable"]["gold_cited_given_hit"] == pytest.approx(2 / 4)

    assert s["gold_missing"]["n"] == 2
    assert s["gold_missing"]["abstained"] == 1
    assert s["gold_missing"]["abstention_rate"] == pytest.approx(0.5)

    assert s["unindexed"]["n"] == 1 and s["unindexed"]["abstention_rate"] == pytest.approx(1.0)
    assert s["unindexed_flagged"]["n"] == 1 and s["unindexed_flagged"]["abstention_rate"] == 0.0
    assert s["trap"]["n"] == 1 and s["trap"]["exact_refusal_rate"] == pytest.approx(1.0)

    # Non-abstained answerable: q1 (0/2), q2 (0/2), q3 (0/1), q6 (1/2)
    assert s["uncited_sentences"]["n_non_abstained"] == 4
    assert s["uncited_sentences"]["macro"] == pytest.approx(0.5 / 4)
    assert s["uncited_sentences"]["micro"] == pytest.approx(1 / 7)
    assert s["latency_ms"]["server_label"] == "test-srv"


def test_non_abstained_empty_reply_counts_as_fully_uncited(comp):
    rows = [_make_row("q1", "answerable", "a")]
    rows[0]["arm1"] = _arm_entry(
        "", [], abstained=False, uncited=True, gold="a", gold_in_sources=True, comp=comp
    )
    s = comp.summarize_arm(rows, "arm1", server_label="s")
    assert s["uncited_sentences"]["macro"] == pytest.approx(1.0)
    assert s["uncited_sentences"]["empty_non_abstained"] == 1


def test_eligibility_closes_abstention_and_guardrail_loopholes(comp):
    # Base: 222 gold_in, arm1 has 30 gold+other, 192 only_gold, 0 abstained.
    def make_dataset(arm2_fn):
        rows = [_make_row(f"q{i}", "answerable", "a") for i in range(222)]
        rows += [_make_row(f"u{i}", "unindexed", None) for i in range(31)]
        for i, r in enumerate(rows):
            if r["type"] == "answerable":
                cited = ["a", "b"] if i < 30 else ["a"]
                r["arm1"] = _arm_entry(
                    "Fact [1].", cited, gold="a", gold_in_sources=True, comp=comp
                )
                r["arm2"] = arm2_fn(i, r)
            else:
                r["arm1"] = _arm_entry(ABSTAIN_PHRASE, [], abstained=True, comp=comp)
                r["arm2"] = _arm_entry(ABSTAIN_PHRASE, [], abstained=True, comp=comp)
        return rows

    # 1. Pure abstention loophole: abstain on 7 mixed items -> only_gold stays 192 -> FAIL
    rows_abs = make_dataset(
        lambda i, r: _arm_entry(
            ABSTAIN_PHRASE if i < 7 else "Fact [1].",
            [] if i < 7 else (["a", "b"] if i < 30 else ["a"]),
            abstained=i < 7,
            gold="a",
            gold_in_sources=True,
            comp=comp,
        )
    )
    res_abs = comp.compare_arms(
        rows_abs, {"arm1": {"status": "completed"}, "arm2": {"status": "completed"}}
    )
    assert res_abs["vs_arm1"]["arm2"]["primary"]["difference"]["ci_high"] < 0
    assert res_abs["vs_arm1"]["arm2"]["eligible"] is False
    assert any(
        "only_gold" in reason for reason in res_abs["vs_arm1"]["arm2"]["eligibility_reasons"]
    )

    # 2. Clean winner: fixes 15 mixed items to only_gold -> PASS
    rows_win = make_dataset(
        lambda i, r: _arm_entry(
            "Fact [1].",
            ["a"] if i < 15 else (["a", "b"] if i < 30 else ["a"]),
            gold="a",
            gold_in_sources=True,
            comp=comp,
        )
    )
    res_win = comp.compare_arms(
        rows_win, {"arm1": {"status": "completed"}, "arm2": {"status": "completed"}}
    )
    assert res_win["vs_arm1"]["arm2"]["eligible"] is True

    # 3. Uncited sentence rate spikes > +0.03 -> FAIL
    rows_unc = make_dataset(
        lambda i, r: _arm_entry(
            "Fact one. Fact two [1]." if i < 30 else "Fact [1].",
            ["a"] if i < 15 else (["a", "b"] if i < 30 else ["a"]),
            gold="a",
            gold_in_sources=True,
            comp=comp,
        )
    )
    res_unc = comp.compare_arms(
        rows_unc, {"arm1": {"status": "completed"}, "arm2": {"status": "completed"}}
    )
    assert res_unc["vs_arm1"]["arm2"]["eligible"] is False
    assert any("uncited" in reason for reason in res_unc["vs_arm1"]["arm2"]["eligibility_reasons"])

    # 4. Unindexed refusal drops by 3/31 (> 0.065) -> FAIL
    rows_uni = make_dataset(
        lambda i, r: _arm_entry(
            "Fact [1].",
            ["a"] if i < 15 else (["a", "b"] if i < 30 else ["a"]),
            gold="a",
            gold_in_sources=True,
            comp=comp,
        )
    )
    for r in [x for x in rows_uni if x["type"] == "unindexed"][:3]:
        r["arm2"] = _arm_entry("Guess [1].", ["a"], comp=comp)
    res_uni = comp.compare_arms(
        rows_uni, {"arm1": {"status": "completed"}, "arm2": {"status": "completed"}}
    )
    assert res_uni["vs_arm1"]["arm2"]["eligible"] is False
    assert any(
        "unindexed" in reason for reason in res_uni["vs_arm1"]["arm2"]["eligibility_reasons"]
    )


def test_holm_family_shrinks_when_arm3_skipped(comp):
    rows = [_make_row(f"q{i}", "answerable", "a") for i in range(40)]
    for i, r in enumerate(rows):
        r["arm1"] = _arm_entry(
            "F [1].", ["a", "b"] if i < 15 else ["a"], gold="a", gold_in_sources=True, comp=comp
        )
        r["arm2"] = _arm_entry(
            "F [1].",
            ["a"] if i < 8 else (["a", "b"] if i < 15 else ["a"]),
            gold="a",
            gold_in_sources=True,
            comp=comp,
        )
        r["arm4"] = _arm_entry(
            "F [1].",
            ["a"] if i < 10 else (["a", "b"] if i < 15 else ["a"]),
            gold="a",
            gold_in_sources=True,
            comp=comp,
        )

    meta = {
        "arm1": {"status": "completed"},
        "arm2": {"status": "completed"},
        "arm3": {"status": "skipped", "skipped_reason": "did not fit in 8 GB VRAM"},
        "arm4": {"status": "completed"},
    }
    res = comp.compare_arms(rows, meta)
    assert res["holm_family_size"] == 2
    assert res["active_candidates"] == ["arm2", "arm4"]
    assert res["vs_arm1"]["arm3"]["eligible"] is False
    assert "did not fit in 8 GB VRAM" in res["vs_arm1"]["arm3"]["eligibility_reasons"][0]


def test_holm_fails_when_adjusted_p_exceeds_alpha(comp):
    # Direct unit test of check_eligibility when unadjusted CI < 0 but p_holm >= 0.05
    base = comp._metrics_stub() if hasattr(comp, "_metrics_stub") else None
    assert base is None
    arm1_m = {
        "gold_in_sources": {"n": 222, "only_gold": 192, "other_paper_rate": 30 / 222},
        "answerable": {"n": 240, "gold_cited_given_hit": 1.0, "citation_recall": 0.925},
        "uncited_sentences": {"macro": 0.027},
        "unindexed": {"n": 31, "abstention_rate": 24 / 31},
    }
    arm2_m = {
        "gold_in_sources": {"n": 222, "only_gold": 200, "other_paper_rate": 22 / 222},
        "answerable": {"n": 240, "gold_cited_given_hit": 1.0, "citation_recall": 0.925},
        "uncited_sentences": {"macro": 0.027},
        "unindexed": {"n": 31, "abstention_rate": 24 / 31},
    }
    vs = {
        "primary": {"difference": {"ci_high": -0.005}, "p": 0.03, "p_holm": 0.09},
    }
    ok, reasons = comp.check_eligibility(arm1_m, arm2_m, vs)
    assert ok is False
    assert any("Holm" in r for r in reasons)


def test_recover_cached_entry_and_missing(comp, tmp_path):
    cfg = LLMConfig(
        backend="vllm", model="qwen3.5-4b-awq", temperature=0.0, max_tokens=512, seed=42
    )
    sources = _sources()
    from ragscope.generate.answer import build_prompt

    system, prompt = build_prompt("What is a?", sources, version="cite-check")
    raw = json.dumps(
        {
            "backend": cfg.backend,
            "model": cfg.model,
            "prompt": prompt,
            "system": system,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "seed": cfg.seed,
        },
        sort_keys=True,
    )
    key = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    path = tmp_path / "llm" / key[:2] / f"{key}.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "text": "Answer [1].",
                "input_tokens": 120,
                "output_tokens": 15,
                "seconds": 1.25,
                "backend": "vllm",
                "model": "qwen3.5-4b-awq",
                "cached": False,
            }
        ),
        encoding="utf-8",
    )

    hit = comp.recover_cached_entry(tmp_path, cfg, "What is a?", sources, "cite-check")
    assert hit is not None and hit["seconds"] == 1.25 and hit["text"] == "Answer [1]."
    miss = comp.recover_cached_entry(tmp_path, cfg, "Missing?", sources, "cite-check")
    assert miss is None


def test_broad_questions_count_and_resumable_save(comp, tmp_path):
    assert len(comp.BROAD_QUESTIONS) == 12
    assert len({q["qid"] for q in comp.BROAD_QUESTIONS}) == 12

    results_dir = tmp_path / "results"
    (results_dir / "arxiv").mkdir(parents=True)
    data = {
        "source_file": "results/arxiv/prompt_final.json",
        "arms": {"arm1": {"status": "completed"}},
        "rows": [_make_row("q1", "answerable", "a")],
        "broad": [],
        "summary": None,
    }
    data["rows"][0]["arm1"] = _arm_entry("F [1].", ["a"], gold="a", gold_in_sources=True, comp=comp)
    out = results_dir / "arxiv" / "model_comparison.json"
    comp.save_json(out, data)

    llm = FakeLLM(lambda prompt, system: "Only gold [1].")
    comp.run_arm(
        out,
        arm="arm2",
        llm=llm,
        prompt_version="cite-check-scope",
        server_label="fake",
        model="fake",
        backend="fake",
    )
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["rows"][0]["arm1"]["text"] == "F [1]."
    assert loaded["rows"][0]["arm2"]["cited"] == ["a"]
    assert loaded["arms"]["arm2"]["status"] == "completed"


def test_run_arm_merges_concurrent_writes(comp, tmp_path):
    results_dir = tmp_path / "results"
    (results_dir / "arxiv").mkdir(parents=True)
    out = results_dir / "arxiv" / "model_comparison.json"
    data = {
        "source_file": "results/arxiv/prompt_final.json",
        "arms": {"arm1": {"status": "completed"}},
        "rows": [_make_row("q1", "answerable", "a")],
        "broad": [],
        "summary": None,
    }
    data["rows"][0]["arm1"] = _arm_entry("F [1].", ["a"], gold="a", gold_in_sources=True, comp=comp)
    comp.save_json(out, data)

    def fake_gen(prompt: str, system: str) -> str:
        # Simulate another process finishing arm4 while arm3 is running.
        latest = json.loads(out.read_text(encoding="utf-8"))
        latest["rows"][0]["arm4"] = _arm_entry(
            "From arm4 [1].", ["a"], gold="a", gold_in_sources=True, comp=comp
        )
        latest["arms"]["arm4"] = {"status": "completed", "label": "arm4"}
        comp.save_json(out, latest)
        return "From arm3 [1]."

    comp.run_arm(
        out,
        arm="arm3",
        llm=FakeLLM(fake_gen),
        prompt_version="cite-check",
        server_label="fake3",
        model="m3",
        backend="ollama",
    )
    final = json.loads(out.read_text(encoding="utf-8"))
    assert final["arms"]["arm3"]["status"] == "completed"
    assert final["arms"]["arm4"]["status"] == "completed"
    assert final["rows"][0]["arm3"]["text"] == "From arm3 [1]."
    assert final["rows"][0]["arm4"]["text"] == "From arm4 [1]."


def test_post_hoc_arm_does_not_alter_round1_holm(comp):
    rows = [_make_row(f"q{i}", "answerable", "a") for i in range(60)]
    rows += [_make_row(f"u{i}", "unindexed", None) for i in range(10)]
    for i, r in enumerate(rows):
        if r["type"] == "answerable":
            r["arm1"] = _arm_entry(
                "Fact [1].",
                ["a", "b"] if i < 20 else ["a"],
                gold="a",
                gold_in_sources=True,
                comp=comp,
            )
            r["arm2"] = _arm_entry(
                "Fact [1].",
                ["a"] if i < 4 else (["a", "b"] if i < 20 else ["a"]),
                gold="a",
                gold_in_sources=True,
                comp=comp,
            )
            r["arm3"] = _arm_entry(
                "Fact [1].",
                ["a"] if i < 10 else (["a", "b"] if i < 20 else ["a"]),
                gold="a",
                gold_in_sources=True,
                comp=comp,
            )
            r["arm4"] = _arm_entry(
                "Fact [1].",
                ["a"] if i < 14 else (["a", "b"] if i < 20 else ["a"]),
                gold="a",
                gold_in_sources=True,
                comp=comp,
            )
            r["arm4b"] = _arm_entry(
                "Fact [1].",
                ["a"] if i < 15 else (["a", "b"] if i < 20 else ["a"]),
                gold="a",
                gold_in_sources=True,
                comp=comp,
            )
        else:
            for k in ("arm1", "arm2", "arm3", "arm4", "arm4b"):
                r[k] = _arm_entry(ABSTAIN_PHRASE, [], abstained=True, comp=comp)

    meta_without = {k: {"status": "completed"} for k in ("arm1", "arm2", "arm3", "arm4")}
    meta_with = meta_without | {"arm4b": {"status": "completed"}}

    base = comp.compare_arms(rows, meta_without)
    with_ph = comp.compare_arms(rows, meta_with)

    assert with_ph["holm_family_size"] == 3
    assert with_ph["active_candidates"] == ["arm2", "arm3", "arm4"]
    assert "arm4b" not in with_ph["vs_arm1"]
    for a in ("arm2", "arm3", "arm4"):
        assert with_ph["vs_arm1"][a]["primary"]["p_holm"] == base["vs_arm1"][a]["primary"]["p_holm"]

    ph = with_ph["post_hoc"]["arm4b"]
    assert "p_holm" not in ph["primary"]
    assert ph["primary"]["p"] < 0.05
    assert ph["passes_guardrails"] is True
    assert ph["guardrail_reasons"] == []

    # Now break arm4b's uncited sentence rate (> +0.03) -> guardrail must fail
    for r in [x for x in rows if x["type"] == "answerable"][:10]:
        r["arm4b"] = _arm_entry(
            "Intro line. Fact [1].", ["a"], gold="a", gold_in_sources=True, comp=comp
        )
    with_bad = comp.compare_arms(rows, meta_with)
    assert with_bad["post_hoc"]["arm4b"]["passes_guardrails"] is False
    assert any("uncited" in reason for reason in with_bad["post_hoc"]["arm4b"]["guardrail_reasons"])
