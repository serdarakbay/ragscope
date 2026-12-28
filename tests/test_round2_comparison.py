"""Pure unit tests for M6 round 2 confirmatory comparison (no GPU/Qdrant/API)."""

import importlib.util
import json
from pathlib import Path

import pytest

from ragscope.generate.answer import ABSTAIN_PHRASE
from ragscope.llm import FakeLLM

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def r2(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return _load("compare_models_round2")


def _sources(ids=("a", "b", "c", "d", "e")) -> list[dict]:
    return [
        {
            "doc_id": d,
            "title": f"Title {d}",
            "text": (
                f"We study method {d} on standard benchmarks with strong empirical gains. "
                f"Our approach achieves {10 + i}.5% improvement over prior baselines on evaluation."
            ),
        }
        for i, d in enumerate(ids)
    ]


def test_select_unseen_240(r2):
    items = [
        {"qid": f"answerable-{i}", "type": "answerable", "gold": f"g{i}", "question": f"Q{i}?"}
        for i in range(500)
    ]
    used = {f"answerable-{i}" for i in range(240)}
    chosen = r2.select_round2_items(items, used_qids=used)
    assert len(chosen) == 240
    assert chosen[0]["qid"] == "answerable-240"
    assert chosen[-1]["qid"] == "answerable-479"
    assert used.isdisjoint({c["qid"] for c in chosen})


def test_alter_preserving_citations(r2):
    text = "The model achieves 92.5% accuracy on the benchmark [1]."
    altered = r2.alter_preserving_citations(text)
    assert altered is not None
    assert "[1]" in altered
    assert "92.5" not in altered or altered != text


def test_format_judge_prompt_cited_only(r2):
    srcs = _sources()
    # Gold at index 0 ([1]); answer cites [1] and [3] -> include [1] and [3] ONLY.
    prompt = r2.format_judge_prompt(
        question="What does method a achieve?",
        gold="a",
        gold_abstract=srcs[0]["text"],
        sources=srcs,
        answer_text="Method a improves results [1]. Separately, method c reports gains [3].",
    )
    assert "Target abstract [1]:" in prompt
    assert "Other cited abstract [3]:" in prompt
    assert "Other cited abstract [2]:" not in prompt
    assert "Other cited abstract [4]:" not in prompt
    assert "[1]" in prompt and "[3]" in prompt

    # Gold missing from sources -> labeled not in retrieved sources + cited [2] only.
    prompt_miss = r2.format_judge_prompt(
        question="What does method z achieve?",
        gold="z",
        gold_abstract="Abstract of z.",
        sources=srcs,
        answer_text="Paper b reports 11.5% improvement [2].",
    )
    assert "Target abstract (not in retrieved sources):" in prompt_miss
    assert "Other cited abstract [2]:" in prompt_miss
    assert "Other cited abstract [1]:" not in prompt_miss


def test_build_exam_strata_and_pass_gate(r2):
    only_gold = [
        {
            "qid": f"c-{i}",
            "gold": f"g{i}",
            "question": f"What does paper {i} show?",
            "source_text": f"Paper {i} shows {20 + i}% accuracy improvement over the baseline.",
            "sources": [
                {
                    "doc_id": f"g{i}",
                    "title": f"G{i}",
                    "text": f"Paper {i} shows {20 + i}% accuracy improvement over the baseline.",
                },
                {
                    "doc_id": f"o{i}",
                    "title": f"O{i}",
                    "text": (
                        f"Alternative study {i} reduces inference latency by 45% on "
                        f"three multi-domain reasoning benchmarks compared to prior baselines."
                    ),
                },
            ],
            "text": f"Paper {i} achieves {20 + i}% accuracy improvement [1].",
        }
        for i in range(130)
    ]
    right_answers = [
        {
            "qid": f"r-{i}",
            "gold": f"rg{i}",
            "question": f"What does right paper {i} show?",
            "source_text": f"Right paper {i} achieves 80% recall on test tasks.",
            "sources": [
                {
                    "doc_id": f"rg{i}",
                    "title": f"RG{i}",
                    "text": f"Right paper {i} achieves 80% recall on test tasks.",
                },
                {
                    "doc_id": f"ro{i}",
                    "title": f"RO{i}",
                    "text": (
                        f"A separate study {i} reports 37.2% lower memory consumption across "
                        f"large evaluation suites compared with standard dense models."
                    ),
                },
            ],
            "text": f"Right paper {i} achieves 80% recall [1].",
        }
        for i in range(50)
    ]
    exam = r2.build_exam(only_gold, right_answers)
    by_stratum = {}
    for item in exam:
        by_stratum.setdefault(item["stratum"], []).append(item)

    assert {k: len(v) for k, v in by_stratum.items()} == {
        "altered": 50,
        "other_question": 50,
        "cross_paper_splice": 40,
        "right_single": 50,
        "right_attributed_contrast": 30,
    }
    assert all(
        "Furthermore, it reports that" in it["text"] and it["text"].endswith("[1].")
        for it in by_stratum["cross_paper_splice"]
    )
    assert all(
        "Separately, [2] reports that" in it["text"] and it["text"].endswith("[2].")
        for it in by_stratum["right_attributed_contrast"]
    )

    # All passing
    good = ["wrong"] * 140 + ["correct"] * 80
    assert r2.exam_passes(exam, good)["passes"] is True

    # Fail cross_paper_splice (< 32/40 = 80%) even if overall planted >= 126/140 (90%)!
    bad_splice = list(good)
    splice_idx = [i for i, it in enumerate(exam) if it["stratum"] == "cross_paper_splice"]
    for idx in splice_idx[:9]:
        bad_splice[idx] = "correct"
    res_bad_splice = r2.exam_passes(exam, bad_splice)
    assert res_bad_splice["planted_rejected"] == 131
    assert res_bad_splice["passes"] is False

    # Fail right_attributed_contrast (< 24/30 = 80%) even if overall right >= 72/80 (90%)!
    bad_contrast = list(good)
    contrast_idx = [i for i, it in enumerate(exam) if it["stratum"] == "right_attributed_contrast"]
    for idx in contrast_idx[:7]:
        bad_contrast[idx] = "wrong"
    res_bad_contrast = r2.exam_passes(exam, bad_contrast)
    assert res_bad_contrast["right_accepted"] == 73
    assert res_bad_contrast["passes"] is False


def test_judge_refuses_if_exam_failed(r2, tmp_path):
    res_dir = tmp_path / "results"
    arxiv = res_dir / "arxiv"
    arxiv.mkdir(parents=True)
    out = arxiv / "model_comparison_round2.json"
    out.write_text(
        json.dumps({"rows": [], "arms": {}, "check": {"passes": False}}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        r2.run_judge(out, FakeLLM(lambda p, s: "CORRECT"), workers=1)


def test_summarize_round2_and_promotion_rule(r2):
    rows = []
    for i in range(40):
        srcs = _sources()
        rows.append(
            {
                "qid": f"q{i}",
                "type": "answerable",
                "gold": "a",
                "gold_in_sources": True,
                "question": f"Q{i}?",
                "source_text": srcs[0]["text"],
                "sources": srcs,
                "arm1": {
                    "text": "Wrong [1] [2]." if i < 12 else "Right [1].",
                    "cited": ["a", "b"] if i < 12 else ["a"],
                    "abstained": False,
                    "uncited": False,
                    "seconds": 1.8,
                    "bucket": "gold_plus_other" if i < 12 else "only_gold",
                },
                "arm4b": {
                    "text": "Right [1].",
                    "cited": ["a"],
                    "abstained": False,
                    "uncited": False,
                    "seconds": 0.8,
                    "bucket": "only_gold",
                },
                "verdicts": {
                    "arm1": "wrong" if i < 12 else "correct",
                    "arm4b": "correct",
                },
            }
        )
    s = r2.summarize_round2(
        rows,
        {
            "arm1": {"server_label": "vLLM WSL2"},
            "arm4b": {"server_label": "Gemini paid API"},
        },
    )
    assert s["primary"]["old"] == pytest.approx(28 / 40)
    assert s["primary"]["new"] == pytest.approx(1.0)
    assert s["primary"]["paired_counts"] == {
        "both_correct": 28,
        "arm4b_only": 12,
        "arm1_only": 0,
        "both_not_correct": 0,
    }
    assert s["per_arm"]["arm1"]["gold_plus_other"] == 12
    assert s["per_arm"]["arm1"]["only_wrong"] == 0
    assert s["per_arm"]["arm4b"]["gold_plus_other"] == 0
    assert s["per_arm"]["arm4b"]["only_wrong"] == 0
    assert s["primary"]["difference"]["ci_low"] > 0
    assert s["primary"]["p"] < 0.05
    assert s["guardrails"]["citation_recall_222_ok"] is True
    assert s["guardrails"]["gold_cited_given_hit_ok"] is True
    assert s["guardrails"]["gold_cited_given_hit_diff"] == pytest.approx(0.0)
    assert s["guardrails"]["uncited_macro_ok"] is True
    assert s["confirmed_high_quality_option"] is True


def test_stratified_crosscheck_selection(r2):
    rows = []
    for i in range(40):
        rows.append(
            {
                "qid": f"q{i}",
                "arm1": {"cited": ["a", "b"] if i in (2, 3) else ["a"], "abstained": False},
                "arm4b": {"cited": ["a", "b"] if i == 4 else ["a"], "abstained": False},
                "verdicts": {
                    "arm1": "wrong" if i in (0, 1) else "correct",
                    "arm4b": "correct",
                },
            }
        )
    chosen = r2.select_crosscheck_items(rows, n_per_arm=5)
    assert len(chosen) == 10
    chosen_arm1 = {q for q, a in chosen if a == "arm1"}
    chosen_arm4b = {q for q, a in chosen if a == "arm4b"}
    assert {"q0", "q1", "q2", "q3"}.issubset(chosen_arm1)
    assert {"q0", "q1", "q4"}.issubset(chosen_arm4b)


def test_locked_merge_concurrent_arm_and_check(r2, tmp_path):
    out = tmp_path / "model_comparison_round2.json"
    srcs = _sources()
    out.write_text(
        json.dumps(
            {
                "arms": {},
                "rows": [
                    {
                        "qid": "q1",
                        "type": "answerable",
                        "gold": "a",
                        "gold_in_sources": True,
                        "question": "Q1?",
                        "source_text": srcs[0]["text"],
                        "sources": srcs,
                    }
                ],
                "check": None,
            }
        ),
        encoding="utf-8",
    )

    def gen_with_race(prompt: str, system: str) -> str:
        latest = json.loads(out.read_text(encoding="utf-8"))
        latest["check"] = {"passes": True}
        out.write_text(json.dumps(latest), encoding="utf-8")
        return f"Answer [1]. {ABSTAIN_PHRASE}" if False else "Answer [1]."

    r2.run_arm(
        out,
        arm="arm4b",
        llm=FakeLLM(gen_with_race),
        prompt_version="cite-rule",
        server_label="fake",
        model="gemini-3.5-flash-lite",
        backend="gemini",
    )
    final = json.loads(out.read_text(encoding="utf-8"))
    assert final["arms"]["arm4b"]["status"] == "completed"
    assert final["check"] == {"passes": True}
    assert final["rows"][0]["arm4b"]["cited"] == ["a"]
