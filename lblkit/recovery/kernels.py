"""Numeric hot loops for lblkit.recovery.

Every function here is a small pure function over NumPy arrays or plain lists, named
`_kernel_*`, so it can move to Rust (PyO3) without touching the callers.
"""

from __future__ import annotations

import math
import re

import numpy as np

# --------------------------------------------------------------------------- vectors


def _kernel_tfidf(docs: list[list[str]], sublinear: bool = True) -> tuple[np.ndarray, dict[str, int]]:
    """Row-normalised TF-IDF matrix (n_docs x n_terms) and the vocabulary."""
    vocab: dict[str, int] = {}
    for d in docs:
        for t in d:
            if t not in vocab:
                vocab[t] = len(vocab)
    n, m = len(docs), max(1, len(vocab))
    tf = np.zeros((n, m), dtype=np.float64)
    for i, d in enumerate(docs):
        for t in d:
            tf[i, vocab[t]] += 1.0
    if sublinear:
        tf = np.where(tf > 0, 1.0 + np.log(np.maximum(tf, 1e-12)), 0.0)
    df = (tf > 0).sum(axis=0)
    idf = np.log((1.0 + n) / (1.0 + df)) + 1.0
    x = tf * idf
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms, vocab


def _kernel_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine matrix for row-normalised inputs."""
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]))
    return np.clip(a @ b.T, 0.0, 1.0)


def _kernel_jaccard(a: list[set[str]], b: list[set[str]]) -> np.ndarray:
    out = np.zeros((len(a), len(b)))
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if x or y:
                out[i, j] = len(x & y) / len(x | y)
    return out


def _kernel_char_ngrams(text: str, n: int = 3) -> set[str]:
    t = " " + re.sub(r"\s+", " ", text.lower()).strip() + " "
    return {t[i : i + n] for i in range(max(0, len(t) - n + 1))}


# --------------------------------------------------------------------------- assignment


def _kernel_assign(score: np.ndarray) -> list[tuple[int, int]]:
    """Maximum-weight assignment (Hungarian / Kuhn-Munkres, O(n^3)).

    Returns (row, col) pairs for a rectangular score matrix; every row or every column is
    used once. Callers drop pairs under their own threshold.
    """
    n_r, n_c = score.shape
    if n_r == 0 or n_c == 0:
        return []
    n = max(n_r, n_c)
    cost = np.zeros((n, n))
    cost[:n_r, :n_c] = score.max() - score
    if n_r != n_c:
        cost[n_r:, :] = score.max()
        cost[:, n_c:] = score.max()
    # classic potentials implementation (1-indexed helper arrays)
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    p = np.zeros(n + 1, dtype=np.int64)
    way = np.zeros(n + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs = []
    for j in range(1, n + 1):
        i = p[j]
        if 1 <= i <= n_r and 1 <= j <= n_c:
            pairs.append((int(i - 1), int(j - 1)))
    return sorted(pairs)


def _kernel_order_bonus(n_a: int, n_b: int) -> np.ndarray:
    """Position prior: 1 on the diagonal of relative position, falling to 0 at distance 0.5."""
    if n_a == 0 or n_b == 0:
        return np.zeros((n_a, n_b))
    ra = (np.arange(n_a) + 0.5) / n_a
    rb = (np.arange(n_b) + 0.5) / n_b
    d = np.abs(ra[:, None] - rb[None, :])
    return np.clip(1.0 - 2.0 * d, 0.0, 1.0)


# --------------------------------------------------------------------------- scores


def _kernel_logistic(x: float, mid: float, scale: float) -> float:
    return 1.0 / (1.0 + math.exp(-(x - mid) / max(scale, 1e-9)))


def _kernel_lcs_ratio(a: list[str], b: list[str]) -> float:
    """Token LCS length / max length (order-aware similarity for near-identical sentences)."""
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1] / max(len(a), len(b))
