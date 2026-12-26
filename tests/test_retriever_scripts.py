"""The pure parts of scripts/train_retriever.py and scripts/compare_retrievers.py."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from ragscope.data.dataset import Dataset, Doc, Query
from ragscope.retrieve.bm25 import BM25Retriever

SCRIPTS = Path(__file__).parents[1] / "scripts"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_negatives_skip_banned_papers_and_repeats():
    pick = load("train_retriever").pick_negatives
    assert pick([["gold", "a", "b", "c"], ["a", "x", "c", "d"]], {"gold", "x"}, 2) == [
        "a",
        "b",
        "c",
        "d",
    ]


def test_rank_and_scores():
    compare = load("compare_retrievers")
    ranking = {f"d{n}": 1.0 / n for n in range(1, 20)}
    assert compare.rank_of("d6", ranking) == 6 and compare.rank_of("d11", ranking) is None
    assert compare.scores([1, 6, None, 2]) == {"hit@5": 0.5, "mrr@10": (1 + 1 / 6 + 0.5) / 4}


def test_weight_ties_go_to_mrr_then_to_the_nearest_to_half():
    choose = load("compare_retrievers").choose_weight
    row = {"hit@5": 0.9, "mrr@10": 0.8}
    assert choose({0.1: row, 0.4: row, 0.9: row}) == 0.4
    assert choose({0.1: row | {"mrr@10": 0.81}, 0.5: row}) == 0.1
    assert choose({0.1: row | {"hit@5": 0.91, "mrr@10": 0.1}, 0.5: row}) == 0.1


def test_strength_moves_weights_between_the_two_models(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(SCRIPTS))
    between = load("scale_adapter").between
    base = {"w": torch.tensor([0.0, 2.0]), "ids": torch.tensor([1, 2])}
    tuned = {"w": torch.tensor([1.0, 4.0]), "ids": torch.tensor([1, 2])}
    assert between(base, tuned, 0.5)["w"].tolist() == [0.5, 3.0]
    assert between(base, tuned, 0.0)["w"].tolist() == [0.0, 2.0]
    assert between(base, tuned, 0.5)["ids"].tolist() == [1, 2]


def test_new_default_needs_a_clear_gain_and_no_large_beir_loss(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    verdict = load("confirm_retriever").verdict

    def beir(loss):
        flat = {"difference": {"mean": 0.0}}
        return {"a": {"dense": flat, "hybrid": {"difference": {"mean": loss}}}}

    assert verdict({"difference": {"ci_low": 0.001}}, beir(-0.02))
    assert not verdict({"difference": {"ci_low": 0.0}}, beir(0.0))
    assert not verdict({"difference": {"ci_low": 0.01}}, beir(-0.021))


def test_primary_result_is_on_disk_before_the_beir_part(monkeypatch, tmp_path):
    class FakeModel:
        def __init__(self, source, **_):
            pass

        def half(self):
            return self

        def encode(self, texts, **_):
            return np.eye(4, dtype=np.float32)[[len(t) % 4 for t in texts]]

    fake = types.SimpleNamespace(SentenceTransformer=FakeModel)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.chdir(SCRIPTS.parent)
    script = load("confirm_retriever")
    docs = {f"d{n}": Doc(f"d{n}", f"title{n}", f"word{n}") for n in range(8)}
    data = Dataset("x", docs, {"q": Query("q", "word1")}, {"q": {"d1": 1}})
    items = [{"qid": f"a{n}", "type": "answerable", "question": f"word{n}", "gold": f"d{n}"}
             for n in range(8)]  # fmt: skip
    vectors = np.eye(4, dtype=np.float32)[[n % 4 for n in range(8)]]
    monkeypatch.setattr(script, "load_items", lambda *_: ([], items))
    monkeypatch.setattr(script, "load_or_build_bm25", lambda d, _: (BM25Retriever(d), None))
    monkeypatch.setattr(script.np, "load", lambda *_, **__: vectors)
    out = tmp_path / "arxiv" / "retriever_final.json"
    out.parent.mkdir()
    argv = ["x", "--model", str(tmp_path), "--results-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)

    def no_beir(name, split):
        if name == "arxiv":
            return data
        raise OSError("no BEIR")

    monkeypatch.setattr(script, "load_dataset", no_beir)
    with pytest.raises(OSError, match="no BEIR"):
        script.main()
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert len(saved["ranks"]) == 8 and "p" in saved["hybrid_hit@5"]
    assert "new_default_before_holm" not in saved
    with pytest.raises(OSError, match="no BEIR"):  # half a result may be run again
        script.main()
    out.write_text(json.dumps(saved | {"new_default_before_holm": False}))
    with pytest.raises(SystemExit, match="finished"):
        script.main()
    out.unlink()

    monkeypatch.setattr(script, "load_dataset", lambda *_: data)
    script.main()
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["new_default_before_holm"] is False and len(saved["beir_test_ndcg@10"]) == 3


def test_final_decisions_need_the_ci_rule_and_an_adjusted_p():
    decide = load("final_decisions").decide
    assert decide({"retriever": (True, 0.03), "prompt": (True, 0.001)}) == {
        "retriever": {"p_raw": 0.03, "p_holm": 0.03, "before_holm": True, "decision": True},
        "prompt": {"p_raw": 0.001, "p_holm": 0.002, "before_holm": True, "decision": True},
    }
    both = decide({"retriever": (True, 0.03), "prompt": (True, 0.04)})
    assert [r["p_holm"] for r in both.values()] == [0.06, 0.06]
    assert not any(r["decision"] for r in both.values())
    assert decide({"prompt": (True, 0.04)})["prompt"]["decision"] is True
    assert decide({"prompt": (False, 0.001)})["prompt"]["decision"] is False


def test_final_decisions_wait_for_both_results(tmp_path):
    read = load("final_decisions").read
    (tmp_path / "prompt_final.json").write_text(
        json.dumps({"summary": {"faithfulness": {"p": 0.01}, "keep_new_prompt_before_holm": True}})
    )
    with pytest.raises(SystemExit, match="retriever"):
        read(tmp_path, only=None)
    assert read(tmp_path, only="prompt") == {"prompt": (True, 0.01)}
    (tmp_path / "retriever_final.json").write_text(json.dumps({"hybrid_hit@5": {"p": 0.02}}))
    with pytest.raises(SystemExit, match="not finished"):
        read(tmp_path, only=None)
    with pytest.raises(SystemExit, match="exists"):
        read(tmp_path, only="prompt")


def test_a_blocked_trap_verdict_is_unclear(monkeypatch, tmp_path):
    from ragscope.llm import FakeLLM, LLMBadResponse

    def blocked(prompt, system):
        raise LLMBadResponse("no text")

    script = load("judge_traps")
    trap = {"qid": "t", "type": "trap", "abstained": False, "text": "An answer."}
    item = {"qid": "t", "source_text": "Abstract.", "question": "Q?"}
    (tmp_path / "arxiv").mkdir()
    tuning = json.dumps({"answers": {"m3-v1": [trap]}})
    (tmp_path / "arxiv" / "prompt_tuning.json").write_text(tuning)
    for name in ("answer", "calib"):
        (tmp_path / f"{name}_set.jsonl").write_text(json.dumps(item))
    monkeypatch.setattr(script, "make_client", lambda *_: FakeLLM(blocked))
    monkeypatch.chdir(SCRIPTS.parent)
    argv = ["x", "--results-dir", str(tmp_path), "--sets-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()
    result = json.loads((tmp_path / "arxiv" / "prompt_traps.json").read_text())
    assert result["prompts"]["m3-v1"]["unclear"] == 1


def test_litsearch_groups_and_recall(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    lit = load("check_litsearch")
    assert lit.group({"query_set": "manual_acl", "specificity": 1}) == "author_specific"
    assert lit.group({"query_set": "inline_nonacl", "specificity": 0}) == "llm_broad"
    ranking = {"a": 3.0, "b": 2.0, "c": 1.0}
    assert lit.recall(["b", "z"], ranking, 2) == 0.5 and lit.recall(["c"], ranking, 2) == 0.0
    assert lit.normal("BERT: Pre-training, v2") == lit.normal("Bert  pre training v2")


def test_a_loss_on_litsearch_stops_the_tuned_model(tmp_path):
    read = load("final_decisions").read
    done = {"hybrid_hit@5": {"p": 0.02}, "new_default_before_holm": True}
    (tmp_path / "retriever_final.json").write_text(json.dumps(done))
    with pytest.raises(SystemExit, match="LitSearch"):
        read(tmp_path, only="retriever")
    # Questions by other writers: no loss is not enough for a new default, it takes a gain.
    for passes, low, ok in ((True, 0.01, True), (True, -0.05, False), (False, 0.01, False)):
        hybrid = {"hybrid": {"difference": {"ci_low": low}}}
        other = {"passes": passes, "primary": "author", "groups": {"author": hybrid}}
        (tmp_path / "retriever_litsearch.json").write_text(json.dumps(other))
        assert read(tmp_path, only="retriever") == {"retriever": (ok, 0.02)}


def test_reranked_papers_come_first_and_a_system_must_gain(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    models = load("try_models")
    order = models.reorder({"a": 3.0, "b": 2.0, "c": 1.0}, {"a": -5.0, "b": 4.0})
    assert list(order) == ["b", "a", "c"]

    def groups(specific, broad):
        return {
            "llm_specific": {"tuned": 0.5 + specific, "difference": {"mean": specific}},
            "llm_broad": {"difference": {"mean": broad}},
        }

    few = {"specter3": groups(0.02, 0.1), "today+rerank": groups(0.09, -0.03)}
    assert models.choose(few) is None
    assert models.choose(few | {"specter3+rerank": groups(0.03, -0.02)}) == "specter3+rerank"


def test_confirmation_needs_a_passed_guard_and_runs_once(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    models = load("try_models")

    def result(mean):
        return {"n": 5, "difference": {"mean": mean}}

    sets = {
        s: {"n": 5, "dense": result(-0.5), "hybrid": result(0.0)}
        for s in ("scifact", "nfcorpus", "fiqa")
    }
    beir = tmp_path / "beir.json"
    beir.write_text(json.dumps({"sets": sets}))
    groups = models.beir_from(beir, "specter3")  # the hybrid counts, not dense search
    assert models.passes(groups | {"arxiv": result(-0.02)})
    assert not models.passes(groups | {"arxiv": result(-0.03)})
    with pytest.raises(SystemExit, match="arxiv"):
        models.passes(groups)
    with pytest.raises(SystemExit, match="about specter3"):
        models.beir_from(beir, "today+rerank")

    with pytest.raises(SystemExit, match="guard first"):
        models.check_guard(tmp_path, "specter3")
    guard = tmp_path / "models_guard.json"
    guard.write_text(json.dumps({"system": "specter3", "passes": False}))
    with pytest.raises(SystemExit, match="did not pass"):
        models.check_guard(tmp_path, "specter3")
    guard.write_text(json.dumps({"system": "specter3", "passes": True}))
    models.check_guard(tmp_path, "specter3")
    with pytest.raises(SystemExit, match="did not pass"):
        models.check_guard(tmp_path, "today+rerank")
    (tmp_path / "models_confirm.json").write_text("{}")
    with pytest.raises(SystemExit, match="already run"):
        models.check_guard(tmp_path, "specter3")
