# lblkit-ot-rs

Rust kernels for `lblkit.ot`: log-domain entropic optimal transport (balanced, unbalanced and
partial; dense and sparse) and blockwise top-k cosine candidate generation. A Python extension
module (`lblkit_ot_rs`) built with PyO3 + maturin, parallel with rayon.

It implements the same math, the same update order and the same stopping rule as the NumPy
reference in `lblkit/ot/core.py`; `tests/test_ot_rust_parity.py` holds the two to 1e-9 (in
practice they agree to ~1e-15 with identical iteration counts). **lblkit does not require it**:
without the extension, `lblkit.ot` runs the NumPy reference.

## Install

From the lblkit checkout (needs a Rust toolchain, https://rustup.rs):

```bash
pip install ./rust/lblkit-ot-rs              # builds a release wheel and installs it
# or, for development inside a virtualenv:
cd rust/lblkit-ot-rs && maturin develop --release
# or build a wheel and install it anywhere:
cd rust/lblkit-ot-rs && maturin build --release && pip install target/wheels/lblkit_ot_rs-*.whl
```

The wheel is abi3 (one build for CPython >= 3.10). Hot loops are compiled for several x86-64
levels (SSE2 / AVX2+FMA / AVX-512) and picked at run time, so the wheel is portable.
Thread count: rayon's default (all logical cores); set `RAYON_NUM_THREADS` to change it.

## Functions

All take NumPy arrays (converted to float64 / int64 / float32 as needed), release the GIL while
computing, and return NumPy arrays. `tau = inf` means a hard marginal (balanced).

| function | returns |
|---|---|
| `sinkhorn_log_dense(C, a, b, eps, tau_a=inf, tau_b=inf, max_iter=2000, tol=1e-6, f0=None, g0=None, col_mode="auto")` | `(f, g, iters, converged)` |
| `partial_log_dense(C, a, b, mass, eps, max_iter=2000, tol=1e-6, col_mode="auto")` | `(f, g, log_c, iters, converged)` |
| `sinkhorn_log_sparse(indptr, indices, cost, a, b, eps, tau_a=inf, tau_b=inf, max_iter=2000, tol=1e-6, f0=None, g0=None)` | `(f, g, iters, converged)` |
| `partial_log_sparse(indptr, indices, cost, a, b, mass, eps, max_iter=2000, tol=1e-6)` | `(f, g, log_c, iters, converged)` |
| `plan_sparse(indptr, indices, cost, f, g, eps, log_c=0.0)` | `(values, row_mass, col_mass)` |
| `topk_cosine(X, Y, k)` | `(indptr, indices, sim)` |
| `num_threads()` | rayon pool size |

* Plan: `T_ij = exp(log_c + (f_i + g_j - C_ij) / eps)`; `f = eps log u`, `g = eps log v`.
* Dense cost may contain `+inf` (forbidden pair). Sparse problems are CSR (`indptr`, `indices`,
  `cost`) over the kept pairs; every other pair is forbidden. A row or column with no allowed
  pair keeps potential 0, as in the reference.
* Sinkhorn stops when `max(|f - f_prev|, |g - g_prev|) / eps < tol`; partial stops when
  `max(|log u - prev|, |log v - prev|, |log c - prev|) < tol`.
* `topk_cosine`: rows of `X`, `Y` L2-normalised (float32); for each row of `X`, the `k` rows of
  `Y` with the largest dot product, indices ascending within a row, similarities as float64.
  Blockwise (256 x 1024 tiles, single-precision GEMM) and parallel over rows: memory is O((n + m) d
  + n k), never the n x m matrix.
* `col_mode` (dense only): `"transpose"` keeps a transposed copy of `C` so the column sweep is
  contiguous (2x memory, faster for large matrices); `"blocked"` sweeps column blocks of the
  original (no copy); `"auto"` uses blocked below 1M entries and transpose above.

## Implementation notes

* Log-sum-exp is max-shifted (two passes over each row/column: max, then sum of exp).
  `exp` is a branch-free polynomial (degree-13 Taylor after the usual ln 2 range reduction; max
  relative error 2.2e-16 against libm over [-745, 709]) so the inner loops vectorise.
* Sparse column sweeps use a CSC copy of the pairs built once per solve (counting sort, rows
  ascending within a column, matching the reference's stable argsort).
* Partial OT: the row LSE computed for the total-mass step is exactly the one the next
  iteration's row step needs, so it is reused (two LSE sweeps per iteration instead of the
  reference's three; same values).
