"""scripts/confirm_prompt.py with fake models: selection, judging and the decision rule."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from ragscope.config import load_config
from ragscope.generate.answer import ABSTAIN_PHRASE, SYSTEMS
from ragscope.llm import FakeLLM, LLMBadResponse

SCRIPTS = Path(__file__).parents[1] / "scripts"


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("confirm_prompt", SCRIPTS / "confirm_prompt.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def question(n: int, kind: str) -> dict:
    return {
        "qid": f"{kind}-{n}",
        "type": kind,
        "gold": "a" if kind == "answerable" else None,
        "flagged": False,
        "question": f"{kind} question {n}?",
        "source_text": "The abstract.",
        "sources": [{"doc_id": d, "title": d, "text": f"text of {d}"} for d in "abcde"],
    }


def generator(prompt: str, system: str) -> str:
    """The new prompt cites every sentence, the old one leaves the second without a source."""
    if "unindexed" in prompt:
        return ABSTAIN_PHRASE
    if system == SYSTEMS["cite-check"]:
        return "First fact [1]. Second fact [1]."
    return "First fact [1]. Second fact."


def judge(prompt: str, system: str) -> str:
    if prompt.startswith("Split"):
        second = "[1]" if "Second fact [1]" in prompt else "[]"
        return f'[{{"claim": "First", "citations": [1]}}, {{"claim": "Second", "citations": {second}}}]'  # noqa: E501
    return "NOTICED" if prompt.startswith("Abstract") else "yes"


def test_selection_keeps_the_drawn_order(script):
    items = [question(n, "answerable") for n in range(300)] + [question(0, "trap")]
    chosen = script.select(items)
    assert [i["qid"] for i in chosen[:2]] == ["answerable-0", "answerable-1"]
    assert len(chosen) == 241 and chosen[-1]["type"] == "trap"


def test_more_citations_raise_faithfulness_and_keep_the_prompt(script):
    rows = [question(n, k) for k in ("answerable", "unindexed", "trap") for n in range(4)]
    script.answers(rows, FakeLLM(generator))
    script.judge(rows, FakeLLM(judge), workers=2)
    s = script.summarize(rows)
    assert (s["faithfulness"]["old"], s["faithfulness"]["new"]) == (0.5, 1.0)
    assert (s["coverage"]["old"], s["coverage"]["new"]) == (0.5, 1.0)
    assert s["cited_support"]["difference"]["mean"] == 0
    assert s["citation_recall"]["new"] == s["unindexed_refused"]["new"] == 1.0
    assert s["traps"]["cite-check"]["noticed"] == 4 and s["keep_new_prompt_before_holm"] is True


def test_prompt_goes_when_it_stops_refusing(script):
    rows = [question(n, k) for k in ("answerable", "unindexed", "trap") for n in range(4)]
    script.answers(rows, FakeLLM(generator))
    for r in rows:
        if r["type"] == "unindexed":
            r["cite-check"]["abstained"] = False
    script.judge(rows, FakeLLM(judge), workers=2)
    assert script.summarize(rows)["keep_new_prompt_before_holm"] is False


def judged(script, rows: list[dict]) -> list[dict]:
    script.answers(rows, FakeLLM(generator))
    script.judge(rows, FakeLLM(judge), workers=2)
    return rows


def test_a_blocked_trap_verdict_is_unclear(script):
    def blocked(prompt: str, system: str) -> str:
        if prompt.startswith("Abstract"):
            raise LLMBadResponse("no text")
        return judge(prompt, system)

    rows = [question(n, "trap") for n in range(2)]
    script.answers(rows, FakeLLM(generator))
    script.judge(rows, FakeLLM(blocked), workers=2)
    assert {r[p]["trap"] for r in rows for p in ("m3-v1", "cite-check")} == {"unclear"}


def test_an_empty_trap_answer_is_unclear_without_a_call(script):
    rows = [question(0, "trap")]
    script.answers(rows, FakeLLM(generator))
    for p in ("m3-v1", "cite-check"):
        rows[0][p]["text"] = ""
    llm = FakeLLM(judge)
    script.judge(rows, llm, workers=1)
    assert rows[0]["cite-check"]["trap"] == "unclear" and not llm.calls


def test_a_missing_measure_does_not_keep_the_prompt(script):
    s = script.summarize(judged(script, [question(n, "answerable") for n in range(4)]))
    assert s["faithfulness"]["difference"]["ci_low"] > 0
    assert s["unindexed_refused"] is None and s["keep_new_prompt_before_holm"] is False


def test_nothing_judged_gives_no_faithfulness(script):
    rows = judged(script, [question(n, "answerable") for n in range(2)])
    for r in rows:
        r["m3-v1"]["supported"] = [None]
    s = script.summarize(rows)
    assert s["faithfulness"] is None and s["keep_new_prompt_before_holm"] is False


def test_flagged_unindexed_questions_are_reported_apart(script):
    rows = [question(n, k) for k in ("answerable", "unindexed") for n in range(3)]
    rows[-1]["flagged"] = True
    s = script.summarize(judged(script, rows))
    assert (s["unindexed_refused"]["n"], s["unindexed_flagged_refused"]["n"]) == (2, 1)


@pytest.mark.parametrize("change", [{"dense_weight": 0.7}, {"fusion": "rrf"}])
def test_sources_need_the_retrieval_of_the_rule(script, change):
    cfg = load_config(SCRIPTS.parent / "configs" / "arxiv" / "final_frozen.yaml")
    script.check_retrieval(cfg)
    other = cfg.model_copy(update={"retrieval": cfg.retrieval.model_copy(update=change)})
    with pytest.raises(SystemExit, match="0.5"):
        script.check_retrieval(other)


@pytest.fixture
def run(script, monkeypatch, tmp_path):
    """Run one step of the script on `prompt_final.json` with a fake LLM."""
    out = tmp_path / "arxiv" / "prompt_final.json"
    out.parent.mkdir()
    config = SCRIPTS.parent / "configs" / "arxiv" / "final_set.yaml"
    monkeypatch.chdir(SCRIPTS.parent)

    def step(name: str, llm: FakeLLM) -> dict:
        monkeypatch.setattr(script, "make_client", lambda *_: llm)
        args = ["x", name, "--config", str(config), "--results-dir", str(tmp_path)]
        monkeypatch.setattr(sys, "argv", args)
        script.main()
        return json.loads(out.read_text(encoding="utf-8"))

    step.out = out
    return step


def test_a_finished_test_is_not_run_again(run):
    rows = [question(n, k) for k in ("answerable", "unindexed", "trap") for n in range(2)]
    run.out.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    run("answers", FakeLLM(generator))
    with pytest.raises(SystemExit, match="answers for these sources"):
        run("sources", FakeLLM(generator))
    done = run("judge", FakeLLM(judge))
    assert done["summary"]["faithfulness"]["new"] == 1.0
    for step in ("sources", "answers", "judge"):
        with pytest.raises(SystemExit, match="finished"):
            run(step, FakeLLM(judge))
    assert json.loads(run.out.read_text(encoding="utf-8")) == done


def test_claim_lists_and_labels_that_cannot_be_read_are_counted(script):
    def broken(prompt: str, system: str) -> str:
        return "no list" if prompt.startswith("Split") else "perhaps"

    rows = [question(n, "answerable") for n in range(2)]
    script.answers(rows, FakeLLM(generator))
    script.judge(rows, FakeLLM(broken), workers=2)
    counts = script.summarize(rows)["unreadable"]
    assert counts["cite-check"]["claim_lists"] == 2 and counts["cite-check"]["labels"] > 0
    assert script.summarize(judged(script, rows))["unreadable"]["cite-check"]["claim_lists"] == 0


def test_judged_rows_are_saved_before_the_summary(run, script, monkeypatch):
    run.out.write_text(json.dumps({"rows": [question(0, "answerable")]}), encoding="utf-8")
    run("answers", FakeLLM(generator))

    def broken(rows):
        raise RuntimeError("summary")

    monkeypatch.setattr(script, "summarize", broken)
    with pytest.raises(RuntimeError, match="summary"):
        run("judge", FakeLLM(judge))
    saved = json.loads(run.out.read_text(encoding="utf-8"))["rows"][0]
    assert saved["cite-check"]["supported"] == [True, True]


def test_the_judged_claims_are_kept_for_the_second_checkers(script):
    import second_checker as second

    rows = judged(script, [question(n, "answerable") for n in range(3)])
    claims = second.final_claims(rows)
    for r in rows:
        for p in second.PROMPTS:
            mine = [c for c in claims[p] if c["qid"] == r["qid"]]
            assert [c["supported"] for c in mine] == r[p]["supported"]
            assert sum(bool(c["cited_doc_ids"]) for c in mine) == len(r[p]["cited_supported"])


def test_the_paid_sample_is_the_same_every_time(script):
    import second_checker as second

    claims = [{"qid": str(n), "cited_doc_ids": ["a"] if n % 3 else []} for n in range(300)]
    drawn = second.sample(claims)
    assert drawn == second.sample(claims) and len(drawn) == 75
    assert all(c["cited_doc_ids"] for c in drawn)
