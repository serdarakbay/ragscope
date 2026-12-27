"""Citation coverage of an answer."""

import json
from pathlib import Path

import pytest

from ragscope.eval.coverage import citation_coverage, sentences

STORED = Path(__file__).parents[1] / "results/arxiv/prompt_tuning.json"


@pytest.mark.parametrize(
    ("text", "parts"),
    [
        ("One thing [1]. Another thing [2].", ["One thing [1].", "Another thing [2]."]),
        ("One thing. [1] Another thing.", ["One thing. [1]", "Another thing."]),
        ("One thing. [1][2]", ["One thing. [1] [2]"]),
        ("Two gains:\n\n1.  **Speed:** it is faster [1].\n2.  It is small.",
         ["Two gains:", "**Speed:** it is faster [1].", "It is small."]),
        ("As in Lee et al. 2020, e.g. BM25, it works [3].",
         ["As in Lee et al. 2020, e.g. BM25, it works [3]."]),
        ("It reaches 91.3% here [1].", ["It reaches 91.3% here [1]."]),
        # Citations in front of their sentences, on one line or on their own lines.
        ("[1] It is fast. However, it is big. [2] It is small.",
         ["[1] It is fast.", "However, it is big.", "[2] It is small."]),
        ("One thing.\n[1] It is fast.\n1. [2] It is small.",
         ["One thing.", "[1] It is fast.", "[2] It is small."]),
        # On both sides: the ones at the end of a sentence count, as without the first.
        ("One thing.\n[1] It is fast. [1] [2] It is small. [2]",
         ["One thing.", "[1] It is fast. [1] [2]", "It is small. [2]"]),
        # Alone on the next line, or before a full stop: still the sentence before.
        ("Two gains:\n\n*   It is fast.\n\n[1]", ["Two gains:", "*   It is fast. [1]"]),
        ("One thing.\n[1]. Another thing.", ["One thing. [1]", "Another thing."]),
        ("", []),
    ],
)  # fmt: skip
def test_sentences(text, parts):
    assert sentences(text) == parts


def test_coverage_counts_only_valid_citations():
    assert citation_coverage("One thing [1]. Another thing.", 5) == 0.5
    assert citation_coverage("One thing [9]. Another thing [2].", 5) == 0.5
    assert citation_coverage("One thing. [1] Another thing [2].", 5) == 1.0
    assert citation_coverage("  ", 5) is None


def test_stored_answers_with_citations_at_the_start_of_a_line():
    prompts = json.loads(STORED.read_text(encoding="utf-8"))["answers"]
    texts = {r["qid"]: r["text"] for r in prompts["cite-check"]}
    in_front = sentences(texts["unindexed-1907.03651"])  # "[1] A. [2] B. ... Not enough evidence"
    assert [s[:3] for s in in_front if s.startswith("[")] == ["[1]", "[2]", "[3]", "[4]", "[5]"]
    assert not any(s.endswith("]") for s in in_front)
    both_sides = sentences(texts["trap-2505.13947"])  # "[1] A. [1] B. [1] [2] C. [2]"
    assert len(both_sides) == 5 and all(s.endswith("]") for s in both_sides)
    alone = [
        parts
        for r in prompts["m3-v1"]
        if r["text"].rsplit("\n", 1)[-1].strip() in ("[1]", "[5]")
        and (parts := sentences(r["text"]))
    ]
    assert len(alone) == 10 and all(p[-1].endswith(("[1]", "[5]")) for p in alone)
