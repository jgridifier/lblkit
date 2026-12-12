"""Entropic optimal transport kernels: balanced, unbalanced (KL-relaxed) and partial (mass budget).

This file is the NumPy reference. The Rust extension (``lblkit_ot_rs``, built from ``rust/``)
implements the same kernels with the same arguments and the same stopping rule, and the
parity tests hold the two to the same answer. ``lblkit.ot.backend`` picks one.

Notation (n source clauses, m target clauses):

    C      (n, m) cost, finite, or +inf for a forbidden pair
    a, b   (n,), (m,) positive masses
    eps    entropic regularisation (same units as C)
    tau_a  KL relaxation of the source marginal (np.inf = hard constraint)
    tau_b  KL relaxation of the target marginal

Unbalanced problem (Chizat, Peyre, Schmitzer, Vialard 2018, Math. Comp. 87):

    min_T  <C, T> - eps H(T) + tau_a KL(T 1 | a) + tau_b KL(T^T 1 | b),   H(T) = -sum T (log T - 1)

solved in the log domain with potentials f = eps log u, g = eps log v:

    f_i <- lam_a * eps * (log a_i - LSE_j((g_j - C_ij) / eps)),     lam_a = tau_a / (tau_a + eps)
    g_j <- lam_b * eps * (log b_j - LSE_i((f_i - C_ij) / eps))
    T_ij = exp((f_i + g_j - C_ij) / eps)

tau = inf gives lam = 1 and the balanced Sinkhorn iteration.

Partial problem (Benamou, Carlier, Cuturi, Nenna, Peyre 2015, SIAM J. Sci. Comput. 37; the
entropic partial transport of Chapel, Alaya, Gasso 2020 uses the same projections):

    min_T  <C, T> - eps H(T)   s.t.  T 1 <= a,  T^T 1 <= b,  1^T T 1 = mass

solved by Dykstra's iterated KL projections. Each projection is a diagonal scaling, so the
Dykstra correction terms are vectors (rows), vectors (columns) and a scalar, and the plan is
T = c * diag(u) K diag(v) with K = exp(-C / eps). We keep log u, log v, log c.

Sparse variants take the cost only on a set of kept pairs (CSR: indptr, indices, cost); every
other pair is forbidden (cost +inf). That is the top-k sparsification: keep each source's k
cheapest targets (plus each target's k cheapest sources), solve on nnz pairs instead of n*m.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NEG = -np.inf


@dataclass
class Potentials:
    """Solver output. ``f``, ``g`` are eps*log-scalings; ``log_c`` is 0 except for partial OT."""

    f: np.ndarray
    g: np.ndarray
    eps: float
    log_c: float = 0.0
    iters: int = 0
    converged: bool = False
    backend: str = "numpy"

    def plan(self, C: np.ndarray) -> np.ndarray:
        """Dense plan T (n, m)."""
        with np.errstate(over="ignore", invalid="ignore"):
            T = np.exp((self.f[:, None] + self.g[None, :] - C) / self.eps + self.log_c)
        return np.nan_to_num(T, nan=0.0, posinf=0.0)

    def plan_sparse(self, indptr, indices, cost) -> np.ndarray:
        """Plan values on the kept pairs, aligned with ``cost``."""
        rows = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
        with np.errstate(over="ignore", invalid="ignore"):
            v = np.exp((self.f[rows] + self.g[indices] - cost) / self.eps + self.log_c)
        return np.nan_to_num(v, nan=0.0, posinf=0.0)


def _lam(tau: float, eps: float) -> float:
    return 1.0 if not np.isfinite(tau) else tau / (tau + eps)


# ----------------------------------------------------------------------------- dense helpers


def _lse_rows(X: np.ndarray) -> np.ndarray:
    """log-sum-exp over axis 1; -inf for an all -inf row."""
    mx = X.max(axis=1)
    safe = np.where(np.isfinite(mx), mx, 0.0)
    with np.errstate(divide="ignore"):
        out = safe + np.log(np.exp(X - safe[:, None]).sum(axis=1))
    return np.where(np.isfinite(mx), out, NEG)


def _scaling(lam: float, eps: float, log_m: np.ndarray, lse: np.ndarray) -> np.ndarray:
    """f = lam * eps * (log m - lse); a row with no allowed pair keeps f = 0 (it moves nothing)."""
    return np.where(np.isfinite(lse), lam * eps * (log_m - lse), 0.0)


def _kernel_sinkhorn_log(C, a, b, eps, tau_a=np.inf, tau_b=np.inf, max_iter=2000, tol=1e-6,
                         f0=None, g0=None) -> Potentials:
    """Log-domain (un)balanced Sinkhorn on a dense cost. Stops when the largest change of a
    potential, in units of eps, is below ``tol``."""
    C = np.asarray(C, dtype=float)
    la, lb = np.log(a), np.log(b)
    lam_a, lam_b = _lam(tau_a, eps), _lam(tau_b, eps)
    f = np.zeros(C.shape[0]) if f0 is None else np.asarray(f0, float).copy()
    g = np.zeros(C.shape[1]) if g0 is None else np.asarray(g0, float).copy()
    conv, it = False, 0
    for it in range(1, max_iter + 1):
        f_new = _scaling(lam_a, eps, la, _lse_rows((g[None, :] - C) / eps))
        g_new = _scaling(lam_b, eps, lb, _lse_rows(((f_new[:, None] - C) / eps).T))
        err = max(np.max(np.abs(f_new - f), initial=0.0), np.max(np.abs(g_new - g), initial=0.0)) / eps
        f, g = f_new, g_new
        if err < tol:
            conv = True
            break
    return Potentials(f, g, eps, 0.0, it, conv)


def _kernel_partial_log(C, a, b, mass, eps, max_iter=2000, tol=1e-6) -> Potentials:
    """Entropic partial OT by Dykstra's KL projections, in the log domain.

    Plan T = exp(log_c + (f_i + g_j - C_ij) / eps). Constraints: row sums <= a, column sums <= b,
    total = mass (0 < mass <= min(sum a, sum b)). Stops on the change of (f, g, log_c)/eps."""
    C = np.asarray(C, dtype=float)
    n, m = C.shape
    if not 0 < mass <= min(a.sum(), b.sum()) + 1e-12:
        raise ValueError("mass must be in (0, min(sum a, sum b)]")
    la, lb = np.log(a), np.log(b)
    lu, lv = np.zeros(n), np.zeros(m)  # log u, log v  (T = c diag(u) K diag(v))
    lK_lse = _lse_rows(-C / eps)
    # start: K scaled to total mass
    lc = np.log(mass) - _lse_rows((lK_lse + lu)[None, :])[0] if np.isfinite(lK_lse).any() else 0.0
    q1, q2, q3 = np.zeros(n), np.zeros(m), 0.0  # Dykstra corrections, in logs
    conv, it = False, 0
    for it in range(1, max_iter + 1):
        lu0, lv0, lc0 = lu.copy(), lv.copy(), lc
        # rows: T 1 <= a
        lu = lu + q1
        r = lc + lu + _lse_rows(lv[None, :] - C / eps)
        s = np.where(np.isfinite(r), np.minimum(la - r, 0.0), 0.0)
        lu, q1 = lu + s, -s
        # columns: T^T 1 <= b
        lv = lv + q2
        cs = lc + lv + _lse_rows((lu[:, None] - C / eps).T)
        t = np.where(np.isfinite(cs), np.minimum(lb - cs, 0.0), 0.0)
        lv, q2 = lv + t, -t
        # total mass = mass
        lc = lc + q3
        tot = lc + _lse_rows((lu + _lse_rows(lv[None, :] - C / eps))[None, :])[0]
        sc = np.log(mass) - tot
        lc, q3 = lc + sc, -sc
        err = max(np.max(np.abs(lu - lu0), initial=0.0), np.max(np.abs(lv - lv0), initial=0.0), abs(lc - lc0))
        if err < tol:
            conv = True
            break
    return Potentials(eps * lu, eps * lv, eps, float(lc), it, conv)


# ----------------------------------------------------------------------------- sparse (top-k) helpers


def _seg_lse(vals: np.ndarray, indptr: np.ndarray) -> np.ndarray:
    """log-sum-exp of each CSR segment; -inf for an empty segment or one of only -inf."""
    nseg = len(indptr) - 1
    out = np.full(nseg, NEG)
    lens = np.diff(indptr)
    nz = lens > 0
    if not nz.any() or len(vals) == 0:
        return out
    starts = indptr[:-1][nz]
    mx = np.full(nseg, NEG)
    mx[nz] = np.maximum.reduceat(vals, starts)
    safe = np.where(np.isfinite(mx), mx, 0.0)
    rows = np.repeat(np.arange(nseg), lens)
    with np.errstate(divide="ignore"):
        s = np.zeros(nseg)
        s[nz] = np.add.reduceat(np.exp(vals - safe[rows]), starts)
        res = safe + np.log(s)
    return np.where(np.isfinite(mx), res, NEG)


def csc_order(indptr, indices, m):
    """Permutation of CSR entries into column order, and the column pointer."""
    order = np.argsort(indices, kind="stable")
    colptr = np.zeros(m + 1, dtype=np.int64)
    np.add.at(colptr, indices + 1, 1)
    return order, np.cumsum(colptr)


def _kernel_sinkhorn_log_sparse(indptr, indices, cost, a, b, eps, tau_a=np.inf, tau_b=np.inf,
                                max_iter=2000, tol=1e-6) -> Potentials:
    indptr = np.asarray(indptr, np.int64)
    indices = np.asarray(indices, np.int64)
    cost = np.asarray(cost, float)
    n, m = len(a), len(b)
    rows = np.repeat(np.arange(n), np.diff(indptr))
    order, colptr = csc_order(indptr, indices, m)
    la, lb = np.log(a), np.log(b)
    lam_a, lam_b = _lam(tau_a, eps), _lam(tau_b, eps)
    f, g = np.zeros(n), np.zeros(m)
    conv, it = False, 0
    for it in range(1, max_iter + 1):
        f_new = _scaling(lam_a, eps, la, _seg_lse((g[indices] - cost) / eps, indptr))
        g_new = _scaling(lam_b, eps, lb, _seg_lse(((f_new[rows] - cost) / eps)[order], colptr))
        err = max(np.max(np.abs(f_new - f), initial=0.0), np.max(np.abs(g_new - g), initial=0.0)) / eps
        f, g = f_new, g_new
        if err < tol:
            conv = True
            break
    return Potentials(f, g, eps, 0.0, it, conv)


def _kernel_partial_log_sparse(indptr, indices, cost, a, b, mass, eps, max_iter=2000, tol=1e-6) -> Potentials:
    indptr = np.asarray(indptr, np.int64)
    indices = np.asarray(indices, np.int64)
    cost = np.asarray(cost, float)
    n, m = len(a), len(b)
    rows = np.repeat(np.arange(n), np.diff(indptr))
    order, colptr = csc_order(indptr, indices, m)
    la, lb = np.log(a), np.log(b)
    lu, lv = np.zeros(n), np.zeros(m)

    def row_lse():
        return _seg_lse(lv[indices] - cost / eps, indptr)

    rl = row_lse()
    lc = np.log(mass) - _lse_rows((lu + rl)[None, :])[0]
    q1, q2, q3 = np.zeros(n), np.zeros(m), 0.0
    conv, it = False, 0
    for it in range(1, max_iter + 1):
        lu0, lv0, lc0 = lu.copy(), lv.copy(), lc
        lu = lu + q1
        r = lc + lu + row_lse()
        s = np.where(np.isfinite(r), np.minimum(la - r, 0.0), 0.0)
        lu, q1 = lu + s, -s
        lv = lv + q2
        cs = lc + lv + _seg_lse((lu[rows] - cost / eps)[order], colptr)
        t = np.where(np.isfinite(cs), np.minimum(lb - cs, 0.0), 0.0)
        lv, q2 = lv + t, -t
        lc = lc + q3
        tot = lc + _lse_rows((lu + row_lse())[None, :])[0]
        sc = np.log(mass) - tot
        lc, q3 = lc + sc, -sc
        err = max(np.max(np.abs(lu - lu0), initial=0.0), np.max(np.abs(lv - lv0), initial=0.0), abs(lc - lc0))
        if err < tol:
            conv = True
            break
    return Potentials(eps * lu, eps * lv, eps, float(lc), it, conv)


def topk_csr(C: np.ndarray, k: int, symmetric: bool = True):
    """Keep each row's k cheapest entries (and, if symmetric, each column's k cheapest).
    Returns (indptr, indices, cost) in CSR with sorted column indices."""
    n, m = C.shape
    k1 = min(k, m)
    keep = np.zeros((n, m), dtype=bool)
    idx = np.argpartition(C, k1 - 1, axis=1)[:, :k1]
    keep[np.arange(n)[:, None], idx] = True
    if symmetric:
        k2 = min(k, n)
        jdx = np.argpartition(C, k2 - 1, axis=0)[:k2, :]
        keep[jdx, np.arange(m)[None, :]] = True
    keep &= np.isfinite(C)
    indptr = np.concatenate([[0], np.cumsum(keep.sum(1))]).astype(np.int64)
    r, c = np.nonzero(keep)
    return indptr, c.astype(np.int64), C[r, c]


def topk_cosine(X: np.ndarray, Y: np.ndarray, k: int, block: int = 2048):
    """Top-k cosine neighbours of each row of X among the rows of Y, without the dense matrix.
    X, Y must be L2-normalised. Returns CSR (indptr, indices, sim)."""
    n = X.shape[0]
    k = min(k, Y.shape[0])
    ind = np.empty((n, k), np.int64)
    val = np.empty((n, k))
    for s in range(0, n, block):
        S = X[s:s + block] @ Y.T
        j = np.argpartition(-S, k - 1, axis=1)[:, :k]
        v = np.take_along_axis(S, j, 1)
        o = np.argsort(j, axis=1)
        ind[s:s + block] = np.take_along_axis(j, o, 1)
        val[s:s + block] = np.take_along_axis(v, o, 1)
    return np.arange(0, n * k + 1, k, dtype=np.int64), ind.ravel(), val.ravel()
