"""Calibration and multiple-testing helpers.

- Venn-Abers (inductive, IVAP; Vovk & Petej 2014): turns any raw score into a calibrated
  probability with a [p0, p1] interval, given a labelled calibration set.
- Conformal p-values (split conformal) and Benjamini-Hochberg: turn "how unusual is this
  clause compared with clauses we know are fine" into a list with a false discovery rate.
- Logistic fit (IRLS) to combine several raw signals into one score when labels exist.
"""

from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------------------- isotonic / Venn-Abers


def _kernel_pav(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Pool-adjacent-violators for a non-decreasing fit of y (already sorted by x)."""
    n = len(y)
    vals = np.empty(n)
    wts = np.empty(n)
    cnt = np.empty(n, dtype=np.int64)
    k = 0
    for i in range(n):
        vals[k], wts[k], cnt[k] = y[i], w[i], 1
        while k > 0 and vals[k - 1] > vals[k]:
            tot = wts[k - 1] + wts[k]
            vals[k - 1] = (vals[k - 1] * wts[k - 1] + vals[k] * wts[k]) / tot
            wts[k - 1] = tot
            cnt[k - 1] += cnt[k]
            k -= 1
        k += 1
    return np.repeat(vals[:k], cnt[:k])


def _isotonic_at(x_cal: np.ndarray, y_cal: np.ndarray, x_new: float, y_new: float) -> float:
    x = np.append(x_cal, x_new)
    y = np.append(y_cal, y_new).astype(np.float64)
    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], y[order]
    # tie handling: average y within equal x (merge ties into one weighted point)
    ux, inv, counts = np.unique(xs, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ys)
    fit = _kernel_pav(sums / counts, counts.astype(np.float64))
    return float(fit[np.searchsorted(ux, x_new)])


class VennAbers:
    """Inductive Venn-Abers predictor. fit(scores, labels) then predict(scores).

    predict returns (p, p0, p1): p is the merged probability p1 / (1 - p0 + p1), and
    [p0, p1] is the Venn-Abers interval. Wide intervals mean too few calibration labels
    near that score.
    """

    def fit(self, scores, labels) -> "VennAbers":
        self.x = np.asarray(scores, dtype=np.float64)
        self.y = np.asarray(labels, dtype=np.float64)
        if len(self.x) < 2 or len(np.unique(self.y)) < 2:
            raise ValueError("Venn-Abers needs at least one positive and one negative label")
        return self

    def predict(self, scores):
        s = np.asarray(scores, dtype=np.float64)
        p0 = np.array([_isotonic_at(self.x, self.y, v, 0.0) for v in s])
        p1 = np.array([_isotonic_at(self.x, self.y, v, 1.0) for v in s])
        p = p1 / (1.0 - p0 + p1)
        return p, p0, p1


# ----------------------------------------------------------------------------- conformal + BH


def conformal_pvalues(test_scores, cal_scores, higher_is_stranger: bool = True) -> np.ndarray:
    """Split-conformal p-values. Small p = test item is stranger than the calibration items.

    p = (1 + #{cal at least as strange}) / (n_cal + 1), so p >= 1 / (n_cal + 1).
    """
    t = np.asarray(test_scores, dtype=np.float64)
    c = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n = len(c)
    if n == 0:
        return np.ones_like(t)
    if higher_is_stranger:
        ge = n - np.searchsorted(c, t, side="left")
    else:
        ge = np.searchsorted(c, t, side="right")
    return (1.0 + ge) / (n + 1.0)


def benjamini_hochberg(p) -> np.ndarray:
    """BH-adjusted q-values (monotone)."""
    p = np.asarray(p, dtype=np.float64)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def storey_pi0(p, n_cal: int, lam: float = 0.5) -> tuple[float, float]:
    """Storey's estimate of the share of true nulls among the tested p-values, for conformal
    p-values from `n_cal` calibration scores: (1 + #{p > lam}) / (m (1 - lam)), capped at 1, with
    lam moved to the nearest K / (n_cal + 1). With that lam, BH at alpha / pi0 on marginal
    conformal p-values keeps the FDR at alpha (Bates, Candes, Lei, Romano and Sesia, "Testing
    for outliers with conformal p-values", Ann. Statist. 2023, Theorem 3). Returns (pi0, lam)."""
    p = np.asarray(p, dtype=np.float64)
    m = len(p)
    if m == 0 or n_cal < 1:
        return 1.0, lam
    k = int(min(n_cal, max(1, round(lam * (n_cal + 1)))))
    lam = k / (n_cal + 1.0)
    return float(min(1.0, (1.0 + (p > lam).sum()) / (m * (1.0 - lam)))), lam


def adaptive_bh(p, n_cal: int, lam: float = 0.5) -> tuple[np.ndarray, float]:
    """Storey-adjusted BH q-values (BH q-values times pi0, capped at 1) and pi0. A clause is
    called at level alpha when its q <= alpha, the same as BH at alpha / pi0."""
    pi0, _ = storey_pi0(p, n_cal, lam)
    return np.minimum(1.0, benjamini_hochberg(p) * pi0), pi0


# ----------------------------------------------------------------------------- logistic (IRLS)


def fit_logistic(X, y, l2: float = 1.0, iters: int = 50) -> np.ndarray:
    """Ridge logistic regression by IRLS. Returns weights with intercept first."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    Xb = np.hstack([np.ones((len(X), 1)), X])
    w = np.zeros(Xb.shape[1])
    R = l2 * np.eye(Xb.shape[1])
    R[0, 0] = 0.0
    for _ in range(iters):
        z = np.clip(Xb @ w, -30, 30)
        p = 1 / (1 + np.exp(-z))
        W = p * (1 - p) + 1e-9
        H = Xb.T @ (Xb * W[:, None]) + R
        g = Xb.T @ (p - y) + R @ w
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def predict_logistic(w, X) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    z = np.clip(w[0] + X @ w[1:], -30, 30)
    return 1 / (1 + np.exp(-z))


# ----------------------------------------------------------------------------- metrics


def auc(scores, labels) -> float:
    """ROC AUC by the rank (Mann-Whitney) formula; ties count half."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    # average ranks for ties: rank of a value = mean of the positions it occupies once sorted
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    upper = np.cumsum(cnt)
    ranks = (upper - (cnt - 1) / 2.0)[inv]
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def expected_calibration_error(prob, labels, bins: int = 10) -> float:
    p = np.asarray(prob, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    err = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            err += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(err)
