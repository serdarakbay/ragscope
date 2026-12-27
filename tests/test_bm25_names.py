"""Names in LaTeX and accented words are found the way a reader types them."""

import pytest

from ragscope.data.dataset import Doc
from ragscope.retrieve.bm25 import BM25Retriever, load_or_build_bm25, plain

TEXTS = {
    "latex": r"C$^3$LLM: a judge",
    "accent": r"R\'enyi privacy",
    "unicode": "Schrödinger bridges",
    "snake": "the field max_tokens is set",
    "other": "nothing of the kind",
}
DOCS = {k: Doc(k, t, "some text") for k, t in TEXTS.items()}


@pytest.mark.parametrize(
    ("query", "doc"),
    [
        ("C3LLM", "latex"),
        ("C$^3$LLM", "latex"),
        ("Rényi", "accent"),
        ("renyi", "accent"),
        (r"Schr\"odinger", "unicode"),
        ("schrodinger", "unicode"),
        ("max_tokens", "snake"),
    ],
)
def test_a_name_is_found_as_it_is_typed(query, doc):
    assert next(iter(BM25Retriever(DOCS).search(query, 3))) == doc


def test_plain_text_is_left_alone():
    text = "GPT-4 costs $5 and uses snake_case, 95% of R^2"
    assert plain(text) == text
    assert (
        plain(r"$\alpha$-divergence \emph{fast} $\mathrm{GF}(2)$") == "alpha-divergence fast GF(2)"
    )


def test_an_index_of_the_old_tokeniser_is_built_again(tmp_path):
    load_or_build_bm25(DOCS, tmp_path, "corpus")
    assert load_or_build_bm25(DOCS, tmp_path, "corpus")[1] is None
    (tmp_path / "fingerprint").write_text("corpus", encoding="utf-8")  # as before this change
    assert load_or_build_bm25(DOCS, tmp_path, "corpus")[1] is not None
