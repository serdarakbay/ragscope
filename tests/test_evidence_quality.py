"""scripts/evidence_quality.py: one set of labels scores every way of choosing."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "evidence_quality.py"
spec = importlib.util.spec_from_file_location("evidence_quality", SCRIPT)
quality = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality)


def item(labels, dense, shared, title=False) -> dict:
    return {"labels": labels, "dense": dense, "shared": shared, "title": title}


ITEMS = [
    item([True, False], [0.9, 0.5], [0.1, 0.2]),
    item([False, False], [0.4, 0.3], [0.2, 0.1]),
    item([True, True], [0.8, 0.7], [0.1, 0.2], title=True),
]


def test_ways_of_choosing_share_the_labels():
    s = quality.summarize(ITEMS)
    assert (s["claims"], s["title_is_enough"], s["needs_more_than_one"]) == (3, 1, 1)
    assert s["right_sentence"] == {"dense model": 0.5, "shared words": 0.0, "random": 0.25}
    assert s["right_sentence_if_there_is_one"] == {"dense model": 1.0, "shared words": 0.0}


def test_minimum_score():
    assert quality.minimum(ITEMS[:2]) == 0.9
    assert quality.minimum(ITEMS[1:2]) is None
    assert quality.at_cut(ITEMS[:2], 0.9) == {"shown": 1, "of": 2, "right": 1.0}


def test_shared_words():
    assert quality.shared("graph neural networks", "Neural networks on graphs") == pytest.approx(
        2 / 3
    )
