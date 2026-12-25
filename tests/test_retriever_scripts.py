"""The pure parts of scripts/train_retriever.py and scripts/compare_retrievers.py."""

import importlib.util
from pathlib import Path

import pytest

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
