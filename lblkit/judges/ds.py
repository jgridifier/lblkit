"""Dawid-Skene (1979) for two classes: right link (1) or wrong link (0).

Each judge column c has its own confusion table theta[c][k, v] = P(vote v | truth k). A column
may be one judge (v in {0, 1}) or a merged group of judges whose joint vote pattern is one
category (see fuse.py), which is how dependence between judges is modelled without new maths.

Items whose truth is known (planted decoys, checked links) are clamped: their posterior is the
truth, so they pin down each judge's error rates instead of being estimated. This is the
"anchor" in semi-supervised Dawid-Skene; with no known items it is the original EM.

`weights` multiplies each column's log-likelihood (1 = full vote). A weight of 1/size for every
member of a group is the "down-weight" fix: the group counts as one judge.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MISSING = -1


@dataclass
class DSFit:
    post: np.ndarray            # (n_items,) P(truth = 1 | votes)
    prior: float                # P(truth = 1) among items not known
    theta: list                 # per column: (2, n_cat) array, rows = truth 0 / 1
    loglik: float
    iters: int

    def predict(self) -> np.ndarray:
        return (self.post >= 0.5).astype(np.int8)


def _cat_counts(X: np.ndarray) -> list[int]:
    return [int(max(1, X[:, c].max() + 1)) for c in range(X.shape[1])]


def majority(X: np.ndarray) -> np.ndarray:
    """Share of approvals among the votes cast (binary columns only); 0.5 when nobody voted."""
    m = X != MISSING
    s = np.where(m, X, 0).sum(1)
    n = m.sum(1)
    return np.where(n > 0, s / np.maximum(n, 1), 0.5)


def fit(X: np.ndarray, known=None, *, init=None, weights=None, smooth: float = 1.0, iters: int = 200,
        tol: float = 1e-6, n_cat=None) -> DSFit:
    """EM for Dawid-Skene.

    X        (n_items, n_columns) int, categories 0..m-1, -1 missing
    known    (n_items,) -1 unknown, 0/1 known truth (clamped)
    init     starting P(truth = 1) per item; default majority vote of binary columns, else 0.5
    weights  per-column log-likelihood weight (default 1)
    smooth   Dirichlet pseudo-count per confusion row, spread over its categories (keeps rare
             joint patterns finite without swamping them)
    """
    X = np.asarray(X)
    n, C = X.shape
    known = np.full(n, MISSING) if known is None else np.asarray(known)
    w = np.ones(C) if weights is None else np.asarray(weights, float)
    cats = list(n_cat) if n_cat is not None else _cat_counts(X)
    kn = known != MISSING
    if init is None:
        binary = [c for c in range(C) if cats[c] <= 2]
        init = majority(X[:, binary]) if binary else np.full(n, 0.5)
    q = np.clip(np.asarray(init, float), 1e-3, 1 - 1e-3)
    q[kn] = known[kn]
    # one-hot index per column, built once
    onehots = []
    for c in range(C):
        m = X[:, c] != MISSING
        onehots.append((m, X[m, c].astype(int)))
    prev = -np.inf
    ll = -np.inf
    it = 0
    for it in range(1, iters + 1):
        # M step
        unk = ~kn
        prior = (q[unk].sum() + smooth) / (unk.sum() + 2 * smooth) if unk.any() else 0.5
        theta = []
        for c in range(C):
            m, v = onehots[c]
            t = np.full((2, cats[c]), smooth * 2 / cats[c])
            np.add.at(t[1], v, q[m])
            np.add.at(t[0], v, 1 - q[m])
            theta.append(t / t.sum(1, keepdims=True))
        # E step
        l1 = np.full(n, np.log(prior))
        l0 = np.full(n, np.log(1 - prior))
        for c in range(C):
            m, v = onehots[c]
            lt = np.log(theta[c])
            l1[m] += w[c] * lt[1, v]
            l0[m] += w[c] * lt[0, v]
        mx = np.maximum(l0, l1)
        lse = mx + np.log(np.exp(l0 - mx) + np.exp(l1 - mx))
        q = np.exp(l1 - lse)
        q[kn] = known[kn]
        ll = float(lse[~kn].sum() + np.where(known[kn] == 1, l1[kn], l0[kn]).sum())
        if abs(ll - prev) < tol * max(1.0, abs(ll)):
            break
        prev = ll
    return DSFit(post=q, prior=float(prior), theta=theta, loglik=ll, iters=it)


def mstep(X: np.ndarray, post, known=None, *, smooth: float = 1.0) -> DSFit:
    """Per-judge confusion tables given a truth posterior from elsewhere (e.g. a fused model).
    Lets the tests re-ask "is this pair still too agreeable?" once echoes are merged."""
    X = np.asarray(X)
    known = np.full(len(X), MISSING) if known is None else np.asarray(known)
    q = np.asarray(post, float).copy()
    kn = known != MISSING
    q[kn] = known[kn]
    unk = ~kn
    prior = (q[unk].sum() + smooth) / (unk.sum() + 2 * smooth) if unk.any() else 0.5
    theta = []
    for c, m in enumerate(_cat_counts(X)):
        msk = X[:, c] != MISSING
        v = X[msk, c].astype(int)
        t = np.full((2, m), smooth * 2 / m)
        np.add.at(t[1], v, q[msk])
        np.add.at(t[0], v, 1 - q[msk])
        theta.append(t / t.sum(1, keepdims=True))
    return DSFit(post=q, prior=float(prior), theta=theta, loglik=float("nan"), iters=0)


def class_weights(f: DSFit, known) -> np.ndarray:
    """(n_items, 2) model-implied P(truth = k) before seeing the votes: the prior for unknown
    items, the truth for known ones (what BVR expectations and simulations draw from)."""
    known = np.asarray(known)
    w = np.tile([1 - f.prior, f.prior], (len(known), 1))
    w[known == 0] = (1, 0)
    w[known == 1] = (0, 1)
    return w


def sample(f: DSFit, mask: np.ndarray, known, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw (truth, votes) from a fitted binary-column model with the same missing pattern and
    the same known items (parametric bootstrap)."""
    known = np.asarray(known)
    n, C = mask.shape
    y = (rng.random(n) < f.prior).astype(np.int8)
    y[known != MISSING] = known[known != MISSING]
    X = np.full((n, C), MISSING, np.int8)
    for c in range(C):
        p1 = f.theta[c][y, 1]
        v = (rng.random(n) < p1).astype(np.int8)
        X[mask[:, c], c] = v[mask[:, c]]
    return y, X
