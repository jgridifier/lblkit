"""TF-IDF over stemmed words and bigrams: lblkit's default text similarity."""

from __future__ import annotations

import numpy as np

from lblkit.methods import Method


def tfidf_word(a: list[str], b: list[str]) -> np.ndarray:
    from lblkit.gaps.text import Vectorizer, _kernel_cosine

    vec = Vectorizer().fit(a + b)
    return _kernel_cosine(vec.transform(a), vec.transform(b))


METHOD = Method(
    name="tfidf_word",
    kind="similarity",
    fn=tfidf_word,
    summary="Cosine similarity of TF-IDF vectors over stemmed words and word bigrams.",
    reference="Salton & Buckley 1988, Term-weighting approaches in automatic text retrieval",
    status="default",
    intuition=(
        "Each clause becomes a bag of its words, with rare words counting more than common ones. "
        "Two clauses are alike when they lean on the same rare words. Fast and explainable, "
        "but blind to synonyms: 'collateral' and 'margin' are different words to it."
    ),
    tags=("lexical", "no-training"),
)
