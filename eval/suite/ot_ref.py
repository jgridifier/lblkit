"""Stand-in OT solvers for the OT eval harness, used only until lblkit.ot is on this branch.

eval/suite/ot.py calls the solvers through `api()`: it uses lblkit.ot when that imports and
these small NumPy versions otherwise, so the harness and the docs charts can be built and
tested before the real method lands. Nothing here is part of the package.

Conventions (the same as lblkit.ot's method layer): cost C (n x m), source weights a (n),
target weights b (m), entropic regularisation eps against the reference a x b, so the plan is
T_ij = a_i b_j exp((f_i + g_j - C_ij) / eps).
"""

from __future__ import annotations

import numpy as np


def _lse(x: np.ndarray, axis: int) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def unbalanced(C: np.ndarray, a: np.ndarray, b: np.ndarray, eps: float = 0.05, rho: float = 0.5,
               rho_b: float | None = None, iters: int = 2000, tol: float = 1e-9) -> np.ndarray:
    """Entropic unbalanced OT with KL marginal penalties (Chizat et al. 2018), log domain.

    rho is the source-side penalty (small rho: sources may leave mass behind cheaply), rho_b the
    target side (None: same as rho; np.inf: targets must be used exactly)."""
    rho_b = rho if rho_b is None else rho_b
    la, lb = np.log(a), np.log(b)
    f = np.zeros(len(a))
    g = np.zeros(len(b))
    ka = rho / (rho + eps)
    kb = 1.0 if np.isinf(rho_b) else rho_b / (rho_b + eps)
    for _ in range(iters):
        f_old = f
        f = -ka * eps * _lse((g[None, :] - C) / eps + lb[None, :], axis=1)
        g = -kb * eps * _lse((f[:, None] - C) / eps + la[:, None], axis=0)
        if np.max(np.abs(f - f_old)) < tol:
            break
    return np.exp((f[:, None] + g[None, :] - C) / eps + la[:, None] + lb[None, :])


def partial(C: np.ndarray, a: np.ndarray, b: np.ndarray, mass: float, eps: float = 0.05,
            iters: int = 2000, tol: float = 1e-10) -> np.ndarray:
    """Entropic partial OT (Benamou et al. 2015 Bregman projections; Chapel et al. 2020):
    move exactly `mass` with row sums <= a and column sums <= b."""
    K = np.exp(-(C - C.min()) / eps) * a[:, None] * b[None, :]
    K *= mass / K.sum()
    q1 = np.ones_like(K)
    q2 = np.ones_like(K)
    q3 = np.ones_like(K)
    for _ in range(iters):
        K_old = K
        # Dykstra: inequality sets are not affine, so plain alternating projections would stop
        # at a feasible plan that is not the KL projection; the q terms correct for that
        Kp = K
        K = K * q1
        K1 = K * np.minimum(a / np.maximum(K.sum(1), 1e-300), 1.0)[:, None]
        q1 = q1 * Kp / np.maximum(K1, 1e-300)
        Kp = K1
        K1 = K1 * q2
        K2 = K1 * np.minimum(b / np.maximum(K1.sum(0), 1e-300), 1.0)[None, :]
        q2 = q2 * Kp / np.maximum(K2, 1e-300)
        Kp = K2
        K2 = K2 * q3
        K = K2 * (mass / K2.sum())
        q3 = q3 * Kp / np.maximum(K, 1e-300)
        if np.max(np.abs(K - K_old)) < tol:
            break
    return K


def balanced(C: np.ndarray, a: np.ndarray, b: np.ndarray, eps: float = 0.05, iters: int = 2000,
             tol: float = 1e-10) -> np.ndarray:
    """Entropic balanced OT (Sinkhorn, log domain): every row and column used exactly."""
    la, lb = np.log(a), np.log(b)
    f = np.zeros(len(a))
    g = np.zeros(len(b))
    for _ in range(iters):
        f_old = f
        f = -eps * _lse((g[None, :] - C) / eps + lb[None, :], axis=1)
        g = -eps * _lse((f[:, None] - C) / eps + la[:, None], axis=0)
        if np.max(np.abs(f - f_old)) < tol:
            break
    return np.exp((f[:, None] + g[None, :] - C) / eps + la[:, None] + lb[None, :])
