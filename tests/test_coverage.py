"""Citation coverage of an answer."""

import pytest

from ragscope.eval.coverage import citation_coverage, sentences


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
