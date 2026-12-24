"""Planted errors for the claim judge (scripts/judge_probe.py)."""

import random
import runpy
from pathlib import Path

import pytest

probe = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "judge_probe.py"))


@pytest.mark.parametrize(
    ("claim", "altered"),
    [
        ("It reaches 91.3% accuracy.", "It reaches 273.9% accuracy."),
        ("It uses 4 layers and 8 heads.", "It uses 12 layers and 8 heads."),
        ("The method improves recall.", "The method worsens recall."),
        ("GPT-4 and BM25 are compared.", None),  # digits inside names are not numbers
        ("The authors propose a new loss.", None),
    ],
)
def test_alter(claim, altered):
    assert probe["alter"](claim) == altered


def test_plant_makes_both_kinds_and_never_keeps_the_right_source():
    claims = [
        {"qid": f"q{i}", "text": f"It has {i + 100} parts.", "cited_doc_ids": [f"d{i}"]}
        for i in range(10)
    ]
    probes = probe["plant"](claims, 4, random.Random(0))
    kinds = [p["kind"] for p in probes]
    assert kinds.count("altered_claim") == 4 and kinds.count("wrong_source") == 4
    own = {c["text"]: c["cited_doc_ids"] for c in claims}
    for p in probes:
        if p["kind"] == "wrong_source":
            assert p["doc_ids"] != own[p["text"]]
        else:
            assert p["text"] not in own
