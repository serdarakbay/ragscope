"""Faithfulness judge: claim splitting with fallback, blind shuffled judging, NLI, result file."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ragscope.cli import app
from ragscope.config import load_answer_eval_config
from ragscope.eval import faithfulness
from ragscope.eval.faithfulness import Claim, judge_claims, split_claims
from ragscope.llm import FakeLLM, LLMBadResponse

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "tiny"
cli = CliRunner()


def _row(qid, answer, context=("d01", "d02"), type_="answerable", abstained=False):
    return {
        "qid": qid,
        "type": type_,
        "gold": context[0] if type_ == "answerable" else None,
        "question": f"question {qid}",
        "context": list(context),
        "answer": answer,
        "cited_doc_ids": [],
        "invalid_citations": [],
        "abstained": abstained,
        "uncited": False,
    }


def _env(tmp_path, monkeypatch, rows_by_generator, judge, extra_cfg=""):
    """Write configs and one answers file per generator; every LLM client becomes `judge`."""
    llm_yaml = tmp_path / "llm.yaml"
    llm_yaml.write_text("backend: ollama\nmodel: judge-model\n", encoding="utf-8")
    pipe = tmp_path / "pipe.yaml"
    pipe.write_text(
        f"base: {(ROOT / 'configs' / 'fixture.yaml').as_posix()}\n"
        f"dataset: {FIXTURE.as_posix()}\n"
        f"results_dir: {(tmp_path / 'results').as_posix()}\n"
        f"cache_dir: {(tmp_path / 'cache').as_posix()}\n",
        encoding="utf-8",
    )
    generators = ", ".join(f"{name}: {llm_yaml.as_posix()}" for name in rows_by_generator)
    cfg_path = tmp_path / "answer_eval.yaml"
    cfg_path.write_text(
        f"pipeline_config: {pipe.as_posix()}\n"
        f"question_llm: {llm_yaml.as_posix()}\njudge_llm: {llm_yaml.as_posix()}\n"
        f"generators: {{{generators}}}\n"
        f"cross_check_llm: {llm_yaml.as_posix()}\n" + extra_cfg,
        encoding="utf-8",
    )
    out_dir = tmp_path / "results" / "tiny" / "answers"
    out_dir.mkdir(parents=True)
    for name, rows in rows_by_generator.items():
        record = {
            "generator": {"name": name, "backend": "ollama", "model": f"{name}-model"},
            "per_question": rows,
        }
        (out_dir / f"{name}__test.json").write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(faithfulness, "make_client", lambda cfg, cache_dir=None: judge)
    return cfg_path, out_dir


def _judge_reply(claims_by_answer: dict[str, list], verdicts: dict[str, str]):
    """Reply function: claim JSON for a splitting prompt, a verdict for a judging prompt."""

    def reply(prompt, system):
        if "Reply with yes or no" in prompt:
            claim = prompt.split("Claim: ")[1].split("\n")[0]
            return verdicts[claim]
        answer = prompt.split("Answer:\n")[1]
        return json.dumps(
            [{"claim": c, "citations": cites} for c, cites in claims_by_answer[answer]]
        )

    return reply


def test_split_claims_json_and_fallback():
    good = FakeLLM(
        lambda p, s: (
            '```json\n[{"claim": "BM25 uses term frequency.", "citations": [1]},\n'
            ' {"claim": "Dense retrieval uses vectors.", "citations": [1, 2]}]\n```'
        )
    )
    claims, fallback = split_claims(good, "any answer")
    assert claims == [
        Claim("BM25 uses term frequency.", [1]),
        Claim("Dense retrieval uses vectors.", [1, 2]),
    ]
    assert fallback is False

    answer = "BM25 uses term frequency [1]. Dense retrieval uses vectors [2][3]! No citation here."
    expected = [
        Claim("BM25 uses term frequency [1].", [1]),
        Claim("Dense retrieval uses vectors [2][3]!", [2, 3]),
        Claim("No citation here.", []),
    ]
    broken = [
        "Sure, here are the claims:",
        '[{"claim": "x", "citations": [1]}',  # truncated JSON
        '{"claim": "x", "citations": [1]}',  # an object, not a list
        "[]",  # no claims at all
        '[{"claim": "x", "citations": ["one"]}]',  # citations not numbers
        '[{"text": "x", "citations": [1]}]',  # wrong key
    ]
    for reply in broken:
        claims, fallback = split_claims(FakeLLM(lambda p, s, r=reply: r), answer)
        assert fallback is True, reply
        assert claims == expected, reply

    def blocked(prompt, system):
        raise LLMBadResponse("safety block")

    assert split_claims(FakeLLM(blocked), answer) == (expected, True)


def test_uncited_claim_unsupported_without_call(tmp_path, monkeypatch):
    llm = FakeLLM(lambda p, s: "yes")
    assert judge_claims(llm, [{"claim": "x", "source_text": None}], seed=42) == [False]
    assert llm.calls == 0

    # End to end: [7] is out of range for two sources, the other claim cites nothing.
    answer = "Something [7]. Something else."
    reply = _judge_reply({answer: [("Something.", [7]), ("Something else.", [])]}, {})
    judge = FakeLLM(reply)
    cfg_path, _ = _env(tmp_path, monkeypatch, {"local": [_row("a1", answer)]}, judge)
    path = faithfulness.judge_answers(load_answer_eval_config(cfg_path), "local")
    saved = json.loads(path.read_text(encoding="utf-8"))

    assert judge.calls == 1  # the claim split only; no judge call
    assert [c["judge"] for c in saved["claims"]] == [False, False]
    assert saved["claims"][0]["invalid_citations"] == [7]
    assert saved["claims"][0]["cited_doc_ids"] == []
    assert saved["per_answer"][0]["faithfulness"] == 0.0


def test_judge_order_is_shuffled_and_blind(tmp_path, monkeypatch):
    seen: list[str] = []

    def reply(prompt, system):
        claim = prompt.split("Claim: ")[1].split("\n")[0]
        seen.append(claim)
        return "yes" if int(claim.split()[-1]) % 2 == 0 else "no"

    items = [{"claim": f"claim {i}", "source_text": "a source"} for i in range(10)]
    labels = judge_claims(FakeLLM(reply), items, seed=42)
    assert labels == [i % 2 == 0 for i in range(10)]  # returned in input order
    first = list(seen)
    assert first != [it["claim"] for it in items]
    assert sorted(first) == sorted(it["claim"] for it in items)
    seen.clear()
    judge_claims(FakeLLM(reply), items, seed=42)
    assert seen == first  # seeded
    seen.clear()
    judge_claims(FakeLLM(reply), items, seed=7)
    assert seen != first

    # Blind: no generator name or generator model in any prompt or system text the judge sees.
    prompts: list[str] = []
    answer = "BM25 uses term frequency [1]."
    inner = _judge_reply(
        {answer: [("BM25 uses term frequency.", [1])]}, {"BM25 uses term frequency.": "yes"}
    )

    def recording(prompt, system):
        prompts.append(f"{system}\n{prompt}")
        return inner(prompt, system)

    rows = {"sysalpha": [_row("a1", answer)]}
    cfg_path, _ = _env(tmp_path, monkeypatch, rows, FakeLLM(recording))
    faithfulness.judge_answers(load_answer_eval_config(cfg_path), "sysalpha")
    assert len(prompts) == 2
    assert not any("sysalpha" in p for p in prompts)


def test_unparseable_verdict_counted(tmp_path, monkeypatch):
    def reply(prompt, system):
        claim = prompt.split("Claim: ")[1].split("\n")[0]
        if claim == "d":
            raise LLMBadResponse("empty candidate")
        return {"a": "Yes.", "b": "No", "c": "maybe"}[claim]

    items = [{"claim": c, "source_text": "s"} for c in "abcd"]
    assert judge_claims(FakeLLM(reply), items, seed=42) == [True, False, None, None]

    answer = "Three claims [1][2]."
    claims = [("A holds.", [1]), ("B holds.", [2]), ("C holds.", [1, 2])]
    verdicts = {"A holds.": "yes", "B holds.": "no", "C holds.": "perhaps"}
    rows = {
        "local": [
            _row("a1", answer),
            _row("a2", "Not enough evidence in the corpus.", abstained=True),
            _row("a3", ""),  # blocked generation: nothing to judge
        ]
    }
    cfg_path, _ = _env(
        tmp_path,
        monkeypatch,
        rows,
        FakeLLM(_judge_reply({answer: claims}, verdicts)),
        extra_cfg="nli_model: stub-nli\n",
    )
    # NLI says A entailed, B entailed, C not: agrees with the judge on A only (C has no verdict).
    nli_calls = []

    def fake_nli(model_name, pairs):
        nli_calls.append((model_name, pairs))
        return [0.9, 0.8, 0.1]

    monkeypatch.setattr(faithfulness, "nli_entailment", fake_nli)
    path = faithfulness.judge_answers(load_answer_eval_config(cfg_path), "local")
    saved = json.loads(path.read_text(encoding="utf-8"))

    assert saved["n_unparseable"] == 1
    assert [a["qid"] for a in saved["per_answer"]] == ["a1"]  # abstained and empty excluded
    assert saved["per_answer"][0]["faithfulness"] == 0.5  # yes, no; the unparseable one dropped
    assert saved["per_answer"][0]["n_unparseable"] == 1
    assert saved["faithfulness"]["all"]["mean"] == 0.5
    assert saved["claims"][2]["judge"] is None
    assert [c["nli"] for c in saved["claims"]] == [0.9, 0.8, 0.1]
    # Source text = title + abstract of each cited doc (d01, d02 for claim C).
    assert nli_calls[0][0] == "stub-nli"
    premise, hypothesis = nli_calls[0][1][2]
    assert hypothesis == "C holds."
    assert premise.startswith("BM25 ranking function\n") and "Okapi BM25 parameters\n" in premise
    # Judge vs NLI on A (yes/yes) and B (no/yes): po = 1/2, pe = 1/2 * 1 + 1/2 * 0 = 1/2, kappa 0.
    assert saved["judge_nli_agreement"]["n"] == 2
    assert saved["judge_nli_agreement"]["kappa"] == pytest.approx(0.0)


def test_nli_entailment_uses_entailment_column(monkeypatch):
    import numpy as np
    import sentence_transformers

    class FakeCrossEncoder:
        def __init__(self, model_name, **kwargs):
            self.model_name = model_name
            self.config = type(
                "Cfg", (), {"id2label": {0: "CONTRADICTION", 1: "ENTAILMENT", 2: "NEUTRAL"}}
            )()

        def predict(self, pairs, apply_softmax=False, **kwargs):
            assert apply_softmax is True
            return np.array([[0.1, 0.7, 0.2], [0.6, 0.3, 0.1]])[: len(pairs)]

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", FakeCrossEncoder)
    scores = faithfulness.nli_entailment("stub-nli", [("premise 1", "h1"), ("premise 2", "h2")])
    assert scores == pytest.approx([0.7, 0.3])
    assert faithfulness.nli_entailment("stub-nli", []) == []


def test_cli_judge_answers_writes_file_without_nli(tmp_path, monkeypatch):
    answer = "BM25 uses term frequency [1]."
    judge = FakeLLM(
        _judge_reply(
            {answer: [("BM25 uses term frequency.", [1])]}, {"BM25 uses term frequency.": "yes"}
        )
    )
    cfg_path, out_dir = _env(tmp_path, monkeypatch, {"local": [_row("a1", answer)]}, judge)

    def no_nli(model_name, pairs):
        raise AssertionError("NLI must not run without nli_model")

    monkeypatch.setattr(faithfulness, "nli_entailment", no_nli)
    result = cli.invoke(app, ["judge-answers", "-c", str(cfg_path), "--generator", "local"])
    assert result.exit_code == 0, result.output
    saved = json.loads((out_dir / "local__test__faithfulness.json").read_text(encoding="utf-8"))
    assert saved["nli_model"] is None
    assert saved["judge_nli_agreement"] is None
    assert saved["claims"][0]["nli"] is None
    assert saved["claims"][0]["judge"] is True

    missing = cli.invoke(app, ["judge-answers", "-c", str(cfg_path), "--generator", "other"])
    assert missing.exit_code == 1
    assert "Traceback" not in missing.output
