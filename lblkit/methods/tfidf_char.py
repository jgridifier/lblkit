"""TF-IDF over hashed character 4-grams."""

from __future__ import annotations

import re
import zlib

import numpy as np

from lblkit.methods import Method


def _char_grams(t: str, n: int = 4) -> list[str]:
    t = re.sub(r"\s+", " ", t.lower())
    return [t[i: i + n] for i in range(max(0, len(t) - n + 1))]


def _hash_matrix(texts: list[str], dims: int, feats) -> np.ndarray:
    X = np.zeros((len(texts), dims), dtype=np.float32)
    for i, t in enumerate(texts):
        for g in feats(t):
            X[i, zlib.crc32(g.encode()) % dims] += 1.0
    return X


def tfidf_char(a: list[str], b: list[str], dims: int = 1 << 14) -> np.ndarray:
    X = _hash_matrix(a + b, dims, _char_grams)
    df = (X > 0).sum(0)
    idf = np.log((1 + X.shape[0]) / (1 + df)) + 1.0
    X = np.log1p(X) * idf
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return (X[: len(a)] @ X[len(a):].T).astype(np.float64)


METHOD = Method(
    name="tfidf_char",
    kind="similarity",
    fn=tfidf_char,
    summary="Cosine similarity of TF-IDF vectors over hashed character 4-grams.",
    reference="Cavnar & Trenkle 1994, N-gram-based text categorization",
    status="baseline",
    intuition=(
        "Slide a four-letter window along the text and count what it sees. "
        "Word endings, OCR slips and hyphenation barely move the counts, so it survives messy PDFs "
        "better than whole words do."
    ),
    tags=("lexical", "no-training", "noise-robust"),
)
