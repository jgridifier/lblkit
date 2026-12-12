"""Pick the Rust kernels (``lblkit_ot_rs``) when installed, else the NumPy reference.

Set ``LBLKIT_OT_BACKEND=numpy`` (or ``rust``) to force one. Both return ``core.Potentials``.
"""

from __future__ import annotations

import os

import numpy as np

from .._optional import MissingExtra
from . import core

try:  # optional compiled extension, built from rust/lblkit-ot-rs
    import lblkit_ot_rs as _rs
except Exception:  # pragma: no cover - depends on the environment
    _rs = None


def available() -> bool:
    return _rs is not None


def name(backend: str = "auto") -> str:
    want = (os.environ.get("LBLKIT_OT_BACKEND") or backend or "auto").lower()
    if want == "rust" and _rs is None:
        raise MissingExtra("LBLKIT_OT_BACKEND=rust but lblkit_ot_rs is not installed: pip install 'lblkit[rust]' (or pip install ./rust/lblkit-ot-rs from a clone)")
    if want == "numpy":
        return "numpy"
    return "rust" if _rs is not None else "numpy"


def _arr(x):
    return np.ascontiguousarray(x, dtype=np.float64)


def sinkhorn(C, a, b, eps, tau_a=np.inf, tau_b=np.inf, max_iter=2000, tol=1e-6, backend="auto") -> core.Potentials:
    if name(backend) == "rust":
        f, g, it, conv = _rs.sinkhorn_log_dense(_arr(C), _arr(a), _arr(b), float(eps), float(tau_a), float(tau_b),
                                               int(max_iter), float(tol))
        return core.Potentials(np.asarray(f), np.asarray(g), eps, 0.0, int(it), bool(conv), "rust")
    return core._kernel_sinkhorn_log(C, a, b, eps, tau_a, tau_b, max_iter, tol)


def partial(C, a, b, mass, eps, max_iter=2000, tol=1e-6, backend="auto") -> core.Potentials:
    if name(backend) == "rust":
        f, g, lc, it, conv = _rs.partial_log_dense(_arr(C), _arr(a), _arr(b), float(mass), float(eps),
                                                  int(max_iter), float(tol))
        return core.Potentials(np.asarray(f), np.asarray(g), eps, float(lc), int(it), bool(conv), "rust")
    return core._kernel_partial_log(C, a, b, mass, eps, max_iter, tol)


def sinkhorn_sparse(indptr, indices, cost, a, b, eps, tau_a=np.inf, tau_b=np.inf, max_iter=2000, tol=1e-6,
                    backend="auto") -> core.Potentials:
    if name(backend) == "rust":
        f, g, it, conv = _rs.sinkhorn_log_sparse(np.ascontiguousarray(indptr, np.int64),
                                                np.ascontiguousarray(indices, np.int64), _arr(cost), _arr(a), _arr(b),
                                                float(eps), float(tau_a), float(tau_b), int(max_iter), float(tol))
        return core.Potentials(np.asarray(f), np.asarray(g), eps, 0.0, int(it), bool(conv), "rust")
    return core._kernel_sinkhorn_log_sparse(indptr, indices, cost, a, b, eps, tau_a, tau_b, max_iter, tol)


def partial_sparse(indptr, indices, cost, a, b, mass, eps, max_iter=2000, tol=1e-6, backend="auto") -> core.Potentials:
    if name(backend) == "rust":
        f, g, lc, it, conv = _rs.partial_log_sparse(np.ascontiguousarray(indptr, np.int64),
                                                   np.ascontiguousarray(indices, np.int64), _arr(cost), _arr(a),
                                                   _arr(b), float(mass), float(eps), int(max_iter), float(tol))
        return core.Potentials(np.asarray(f), np.asarray(g), eps, float(lc), int(it), bool(conv), "rust")
    return core._kernel_partial_log_sparse(indptr, indices, cost, a, b, mass, eps, max_iter, tol)


def topk_cosine(X, Y, k, backend="auto"):
    if name(backend) == "rust":
        ip, ix, v = _rs.topk_cosine(np.ascontiguousarray(X, np.float32), np.ascontiguousarray(Y, np.float32), int(k))
        return np.asarray(ip), np.asarray(ix), np.asarray(v)
    return core.topk_cosine(np.asarray(X, float), np.asarray(Y, float), k)
