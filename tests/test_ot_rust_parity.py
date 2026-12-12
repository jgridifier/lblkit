"""Parity: the Rust kernels (lblkit_ot_rs) against the NumPy reference in lblkit.ot.core.

Same math, same update order, same stopping rule, so potentials and plans should agree to
rounding (we hold them to 1e-9), the converged flag should match and iteration counts should
match or differ by one (a stopping test that lands within rounding of tol)."""

from __future__ import annotations

import numpy as np
import pytest

rs = pytest.importorskip("lblkit_ot_rs")

from lblkit.ot import core  # noqa: E402

ATOL = 1e-9
SHAPES = [(30, 50), (80, 40)]
SEEDS = [0, 1, 2]


def close(x, y, atol=ATOL):
    """Absolute tolerance for O(1) values, relative for large ones."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    assert x.shape == y.shape
    scale = np.maximum(1.0, np.maximum(np.abs(x), np.abs(y)))
    diff = np.abs(x - y) / scale
    assert np.all(np.isfinite(diff) | (x == y)), "non-finite mismatch"
    return float(np.nanmax(diff, initial=0.0)) <= atol


def problem(n, m, seed, inf_frac=0.05, empty=True):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    Y = rng.normal(size=(m, 8)) + 0.3
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Y /= np.linalg.norm(Y, axis=1, keepdims=True)
    C = 1.0 - X @ Y.T
    C[rng.random((n, m)) < inf_frac] = np.inf
    if empty:
        C[0, :] = np.inf  # a source with no allowed pair
        C[:, 1] = np.inf  # a target with no allowed pair
    a = rng.uniform(0.5, 1.5, n)
    b = rng.uniform(0.5, 1.5, m)
    return C, a / a.sum(), b / b.sum() * 1.2


def sparse_problem(n, m, seed, k=6, empty=True):
    C, a, b = problem(n, m, seed, inf_frac=0.0, empty=False)
    indptr, indices, cost = core.topk_csr(C, k, symmetric=not empty)
    if not empty:
        return indptr, indices, cost, a, b / b.sum()
    # drop row 2 and every pair in column 3 so the CSR has an empty row and an empty column
    keep = np.ones(len(indices), bool)
    rows = np.repeat(np.arange(n), np.diff(indptr))
    keep &= rows != 2
    keep &= indices != 3
    counts = np.bincount(rows[keep], minlength=n)
    indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return indptr, indices[keep].astype(np.int64), cost[keep], a, b


def check_iters(it_rs, it_np):
    assert abs(int(it_rs) - int(it_np)) <= 1, (it_rs, it_np)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("tau", [np.inf, 0.05, 1.0])
def test_sinkhorn_dense(shape, seed, tau):
    balanced = not np.isfinite(tau)
    C, a, b = problem(*shape, seed, empty=not balanced)
    if balanced:
        b = b / b.sum()  # balanced needs equal totals and every row/column reachable
    eps = 0.05
    ref = core._kernel_sinkhorn_log(C, a, b, eps, tau, tau, max_iter=3000, tol=1e-9)
    for mode in ("transpose", "blocked"):
        f, g, it, conv = rs.sinkhorn_log_dense(C, a, b, eps, tau, tau, 3000, 1e-9, col_mode=mode)
        assert conv == ref.converged
        check_iters(it, ref.iters)
        assert close(f, ref.f) and close(g, ref.g)
        T = core.Potentials(f, g, eps).plan(C)
        assert np.max(np.abs(T - ref.plan(C))) <= ATOL
    if balanced:
        assert conv
    else:
        assert f[0] == 0.0 and g[1] == 0.0  # no allowed pair -> potential 0


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("frac", [0.3, 0.8])
def test_partial_dense(shape, seed, frac):
    C, a, b = problem(*shape, seed)
    mass = frac * min(a.sum(), b.sum())
    eps = 0.05
    ref = core._kernel_partial_log(C, a, b, mass, eps, max_iter=3000, tol=1e-9)
    f, g, lc, it, conv = rs.partial_log_dense(C, a, b, mass, eps, 3000, 1e-9)
    assert conv == ref.converged
    check_iters(it, ref.iters)
    assert close(f, ref.f) and close(g, ref.g) and close(lc, ref.log_c)
    T = core.Potentials(f, g, eps, lc).plan(C)
    assert np.max(np.abs(T - ref.plan(C))) <= ATOL
    assert abs(T.sum() - mass) < 1e-6


def test_partial_dense_rejects_bad_mass():
    C, a, b = problem(10, 12, 0)
    with pytest.raises(ValueError):
        rs.partial_log_dense(C, a, b, 2.0 * a.sum(), 0.05)


def test_max_iter_not_converged():
    C, a, b = problem(30, 50, 0)
    ref = core._kernel_sinkhorn_log(C, a, b, 0.01, 0.5, 0.5, max_iter=5, tol=1e-12)
    f, g, it, conv = rs.sinkhorn_log_dense(C, a, b, 0.01, 0.5, 0.5, 5, 1e-12)
    assert (it, conv) == (ref.iters, ref.converged) == (5, False)
    assert close(f, ref.f) and close(g, ref.g)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("tau", [np.inf, 0.05, 1.0])
def test_sinkhorn_sparse(shape, seed, tau):
    balanced = not np.isfinite(tau)
    indptr, indices, cost, a, b = sparse_problem(*shape, seed, empty=not balanced)
    eps = 0.05
    ref = core._kernel_sinkhorn_log_sparse(indptr, indices, cost, a, b, eps, tau, tau, max_iter=3000, tol=1e-9)
    f, g, it, conv = rs.sinkhorn_log_sparse(indptr, indices, cost, a, b, eps, tau, tau, 3000, 1e-9)
    assert conv == ref.converged
    check_iters(it, ref.iters)
    assert close(f, ref.f) and close(g, ref.g)
    if not balanced:
        assert f[2] == 0.0 and g[3] == 0.0
    vals, rm, cm = rs.plan_sparse(indptr, indices, cost, f, g, eps, 0.0)
    v_ref = ref.plan_sparse(indptr, indices, cost)
    assert np.max(np.abs(vals - v_ref)) <= ATOL
    rows = np.repeat(np.arange(len(a)), np.diff(indptr))
    assert np.allclose(rm, np.bincount(rows, vals, minlength=len(a)), atol=1e-14)
    assert np.allclose(cm, np.bincount(indices, vals, minlength=len(b)), atol=1e-14)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("frac", [0.3, 0.8])
def test_partial_sparse(shape, seed, frac):
    indptr, indices, cost, a, b = sparse_problem(*shape, seed)
    mass = frac * min(a.sum(), b.sum())
    eps = 0.05
    ref = core._kernel_partial_log_sparse(indptr, indices, cost, a, b, mass, eps, max_iter=3000, tol=1e-9)
    f, g, lc, it, conv = rs.partial_log_sparse(indptr, indices, cost, a, b, mass, eps, 3000, 1e-9)
    assert conv == ref.converged
    check_iters(it, ref.iters)
    assert close(f, ref.f) and close(g, ref.g) and close(lc, ref.log_c)
    vals, _, _ = rs.plan_sparse(indptr, indices, cost, f, g, eps, lc)
    assert np.max(np.abs(vals - ref.plan_sparse(indptr, indices, cost))) <= ATOL


def test_sparse_rejects_bad_csr():
    indptr, indices, cost, a, b = sparse_problem(20, 30, 0)
    bad = indices.copy()
    bad[0] = len(b)
    with pytest.raises(ValueError):
        rs.sinkhorn_log_sparse(indptr, bad, cost, a, b, 0.05)
    with pytest.raises(ValueError):
        rs.sinkhorn_log_sparse(indptr[:-1], indices, cost, a, b, 0.05)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("nm", [(300, 500), (1000, 2600)])
def test_topk_cosine(seed, nm):
    n, m = nm
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(20, 64))
    X = (centers[rng.integers(0, 20, n)] + 0.5 * rng.normal(size=(n, 64))).astype(np.float32)
    Y = (centers[rng.integers(0, 20, m)] + 0.5 * rng.normal(size=(m, 64))).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Y /= np.linalg.norm(Y, axis=1, keepdims=True)
    k = 16
    ip_r, ind_r, sim_r = rs.topk_cosine(X, Y, k)
    ip_n, ind_n, sim_n = core.topk_cosine(X, Y, k, block=256)
    assert np.array_equal(ip_r, ip_n)
    ind_r, ind_n = ind_r.reshape(n, k), ind_n.reshape(n, k)
    assert np.all(np.diff(ind_r, axis=1) > 0)  # sorted ascending within a row
    # same neighbour sets, except where the k-th and (k+1)-th similarities tie to float32 rounding
    S = X.astype(np.float64) @ Y.T.astype(np.float64)
    kth = np.sort(S, axis=1)[:, -k]
    for i in range(n):
        if set(ind_r[i]) != set(ind_n[i]):
            sym = set(ind_r[i]) ^ set(ind_n[i])
            assert np.all(np.abs(S[i, list(sym)] - kth[i]) < 1e-5)
    # similarities match the true dot products
    assert np.max(np.abs(sim_r.reshape(n, k) - np.take_along_axis(S, ind_r, 1))) < 1e-5
    same = np.all(ind_r == ind_n, axis=1)
    assert np.max(np.abs(sim_r.reshape(n, k)[same] - sim_n.reshape(n, k)[same])) < 1e-5


def test_topk_cosine_k_larger_than_m():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5, 4)).astype(np.float32)
    Y = rng.normal(size=(3, 4)).astype(np.float32)
    ip, ind, sim = rs.topk_cosine(X, Y, 10)
    assert list(ip) == [0, 3, 6, 9, 12, 15]
    assert np.array_equal(ind.reshape(5, 3), np.tile(np.arange(3), (5, 1)))
