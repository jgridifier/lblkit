"""Plain plan solvers on a cost matrix: the low-level API that the eval harness uses.

Each takes a cost C (n x m), source weights a (n) and target weights b (m), and returns the dense
plan with entropy measured against a x b:

    T_ij = a_i b_j exp((f_i + g_j - C_ij) / eps)

They dispatch to the Rust core when it is installed (lblkit.ot.backend) and to NumPy otherwise.
For the clause-level workflow (costs from text, marginals from a mapping, gap findings) use
lblkit.ot.align / lblkit.ot.transport.
"""

from __future__ import annotations

import numpy as np

from . import backend as B


def _shift(C, a, b, eps):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return np.asarray(C, float) - eps * (np.log(a)[:, None] + np.log(b)[None, :]), a, b


def balanced(C, a, b, eps: float = 0.05, max_iter: int = 3000, tol: float = 1e-9, backend: str = "auto"):
    """Entropic balanced OT: every row and column used exactly (needs sum a == sum b)."""
    Cs, a, b = _shift(C, a, b, eps)
    return B.sinkhorn(Cs, a, b, eps, np.inf, np.inf, max_iter, tol, backend).plan(Cs)


def unbalanced(C, a, b, eps: float = 0.05, rho: float = 0.5, rho_b: float | None = None,
               max_iter: int = 3000, tol: float = 1e-9, backend: str = "auto"):
    """Entropic unbalanced OT with KL marginal penalties (Chizat et al. 2018).

    rho is the source-side penalty (small: sources may leave mass behind cheaply); rho_b the
    target side (None: same as rho; np.inf: targets must be used exactly)."""
    rho_b = rho if rho_b is None else rho_b
    Cs, a, b = _shift(C, a, b, eps)
    return B.sinkhorn(Cs, a, b, eps, rho, rho_b, max_iter, tol, backend).plan(Cs)


def partial(C, a, b, mass: float, eps: float = 0.05, max_iter: int = 3000, tol: float = 1e-9,
            backend: str = "auto"):
    """Entropic partial OT: move exactly `mass` with row sums <= a and column sums <= b."""
    Cs, a, b = _shift(C, a, b, eps)
    return B.partial(Cs, a, b, mass, eps, max_iter, tol, backend).plan(Cs)
