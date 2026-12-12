"""Okapi BM25 over lblkit's word terms, symmetrised."""

from __future__ import annotations

import numpy as np

from lblkit.methods import Method


def bm25(a: list[str], b: list[str], k1: float = 1.2, bb: float = 0.75) -> np.ndarray:
    from lblkit.gaps.text import terms

    ta = [terms(t) for t in a]
    tb = [terms(t) for t in b]
    vocab = {w: i for i, w in enumerate(sorted({w for ts in ta + tb for w in ts}))}

    def tf(docs):
        X = np.zeros((len(docs), len(vocab)), dtype=np.float32)
        for i, ts in enumerate(docs):
            for w in ts:
                X[i, vocab[w]] += 1
        return X

    A, B = tf(ta), tf(tb)

    def score(Q, D):
        n = D.shape[0]
        df = (D > 0).sum(0)
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        dl = D.sum(1, keepdims=True)
        W = D * (k1 + 1) / (D + k1 * (1 - bb + bb * dl / max(dl.mean(), 1e-9)))
        return ((Q > 0).astype(np.float32) * idf) @ W.T

    S = score(A, B) + score(B, A).T
    S = S / (S.max(axis=1, keepdims=True) + 1e-9)
    return S.astype(np.float64)


METHOD = Method(
    name="bm25",
    kind="similarity",
    fn=bm25,
    summary="Okapi BM25 relevance in both directions, summed and scaled to the best match per row.",
    reference="Robertson & Zaragoza 2009, The probabilistic relevance framework: BM25 and beyond",
    status="baseline",
    intuition=(
        "Like TF-IDF, but a word's tenth repeat adds much less than its first, and long clauses "
        "do not win just by being long. The workhorse of search engines before embeddings."
    ),
    tags=("lexical", "no-training"),
)
