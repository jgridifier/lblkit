# OT speed benchmark: NumPy reference vs Rust (`lblkit_ot_rs`) vs POT

Wall time and peak memory of the entropic OT kernels in `lblkit/ot/core.py` (NumPy reference),
the Rust extension in `rust/lblkit-ot-rs`, and POT 0.9.7. Outputs: `results.json` (everything,
including the machine description and the POT calibration), `results.csv` (one row per run),
`chart.html` (Altair, log-log time and memory per benchmark).

## Rerun

```bash
pip install ./rust/lblkit-ot-rs            # the Rust extension (see its README)
python benchmarks/ot_speed/run.py          # full run, ~35 min on 4 cores, needs ~6 GB free RAM
python benchmarks/ot_speed/run.py --quick  # small sizes only (~2 min)
python benchmarks/ot_speed/run.py --only dense_sinkhorn,dense_partial,dense_eps   # rerun some, merge
python benchmarks/ot_speed/run.py --tables-only   # rewrite results.csv / chart.html from results.json
```

Every measurement runs in its own subprocess. Time is the median of 3 runs when one run takes
under 10 s, else a single run; thread pools are warmed up first. Memory is the child's
`ru_maxrss`: `peak_rss_mb`, `over_import_mb` (minus a child that only imports numpy, POT, lblkit
and the extension: 122 MB) and `over_data_mb` (minus a child that also builds the inputs, i.e. the
solver's own working memory). Runs projected (from the previous size) to exceed a time budget are
skipped and say so in `status`.

Machine: Intel Xeon @ 2.30 GHz (Sapphire Rapids class, AVX-512), 4 vCPUs, 15 GB RAM, Linux VM.
Rust uses rayon's default pool (4 threads); NumPy uses scipy-openblas 0.3.34 with 4 threads (BLAS
calls only; NumPy's elementwise ops are single-threaded). Python 3.13, NumPy 2.5.

## Problems

* Costs: `C = 1 - cos(x_i, y_j)` for clustered unit vectors in R^64 (50 clusters for dense, 200
  for sparse), uniform masses `a = b = 1/n`.
* Unbalanced Sinkhorn: eps = 0.05, tau_a = tau_b = 0.5, tol = 1e-6 (max potential change in units
  of eps), max_iter = 2000. Partial: mass = 0.5 (half of each side), eps = 0.05, tol = 1e-6.
* Sparse pipeline: float32 embeddings, k = 32 nearest targets per source by cosine (top-k),
  then the same unbalanced Sinkhorn on those pairs only.

**Accuracy is held equal, not assumed.** POT's stopping rules measure different quantities from
ours, so for each POT method we calibrated `stopThr` at n = 1000 to the largest value whose plan is
at least as close (L1) to a high-precision solution (our solver at tol = 1e-12) as our tol = 1e-6
plan is: POT stabilized `stopThr = 1e-6`, POT scaling `1e-7`, POT partial log `1e-6`, POT
partial scaling `1e-8`. Each run then reports `plan_l1_vs_exact` (L1 distance of its plan to the
high-precision plan; total mass is about 1) and `plan_maxabs_vs_ours` (max abs difference to our
tol = 1e-6 plan). NumPy and Rust agree to ~1e-15 on potentials and take the same number of
iterations at every size.

## Headline numbers

### Dense unbalanced Sinkhorn (log domain)

| n = m | Rust | NumPy ref. (x Rust) | POT stabilized (x Rust) | POT scaling (x Rust) | iterations Rust / POT stab. / POT scaling | peak RSS MB: Rust / NumPy / POT stab. / POT scaling |
|---|---|---|---|---|---|---|
| 250 | 0.011 s | 0.042 s (3.8x) | 0.005 s (0.44x) | 0.004 s (0.40x) | 71 / ~71 / ~781 | 125 / 126 / 128 / 128 |
| 500 | 0.054 s | 0.40 s (7.4x) | 0.027 s (0.49x) | 0.013 s (0.23x) | 73 / ~71 / ~801 | 127 / 133 / 141 / 139 |
| 1000 | 0.089 s | 1.07 s (12x) | 0.069 s (0.77x) | 0.052 s (0.58x) | 74 / ~81 / ~821 | 143 / 157 / 187 / 180 |
| 2000 | 0.23 s | 6.4 s (27x) | 0.24 s (1.04x) | 0.13 s (0.54x) | 74 / ~81 / ~811 | 188 / 249 / 371 / 340 |
| 4000 | 1.01 s | 26.9 s (27x) | 1.20 s (1.19x) | 0.87 s (0.86x) | 74 / ~71 / ~751 | 373 / 616 / 1105 / 983 |
| 8000 | 4.5 s | 106 s (24x) | 5.1 s (1.13x) | 3.4 s (0.77x) | 75 / ~61 / ~711 | 1110 / 2086 / 4039 / 3551 |

"x Rust" > 1 means slower than Rust. Working memory above the inputs at n = 8000 (C itself is
488 MB): Rust +485 MB (a transposed copy of C), NumPy +1.46 GB, POT stabilized +3.4 GB, POT scaling
+2.9 GB. Plan L1 distance to the exact solution at n = 8000: Rust 4.9e-7, POT scaling 8.7e-7,
POT stabilized 7.1e-6 (looser than ours at that size with the stopThr calibrated at n = 1000).

**Read this honestly:** Rust is 12-27x faster than the NumPy log-domain reference it reproduces,
but at eps = 0.05 POT is as fast or faster. POT's `sinkhorn_stabilized` and `sinkhorn` work in the
scaling domain (u, v, K = exp(-C/eps)): each iteration is two or three BLAS matrix-vector
products, no exponentials. Our log-domain kernels evaluate n*m exponentials per half-iteration.
The log domain buys robustness, not speed, at moderate eps; see the next table.

### Dense unbalanced Sinkhorn vs eps (n = m = 1000, max_iter = 10 000)

| eps | Rust: s (iterations) | NumPy ref. s | POT stabilized: s, plan L1 to exact | POT scaling: s, plan L1 to exact | Rust plan L1 to exact |
|---|---|---|---|---|---|
| 0.05 | 0.063 (74) | 0.86 | 0.041, 7.7e-8 | 0.033, 5.3e-8 | 2.9e-7 |
| 0.02 | 0.16 (175) | 2.5 | 0.11, 9.5e-8 | 0.063, 1.7e-8 | 1.5e-7 |
| 0.01 | 0.33 (350) | 5.2 | 0.048, **0.23** | 0.13, 1.8e-8 | 1.3e-7 |
| 0.005 | 0.62 (698) | 9.0 | 67, **0.73** (warns: did not converge) | 0.23, 2.0e-8 | 1.3e-7 |
| 0.002 | 1.6 (1742) | 24 | 1.2, **0.86** | 0.52, 2.1e-8 | 1.3e-7 |

POT's stabilized solver returns a wrong plan for eps <= 0.01 on this problem (at 0.01 and 0.002
without a warning; at 0.002 its plan carries 2e-6 of the true 0.86 mass). POT's plain scaling
solver stays correct here because costs are bounded (C/eps <= 790, so the kernel underflows only
for far pairs) and remains the fastest; it needs ~10x more iterations than ours at every eps
because its stopping test is on a different quantity. The Rust solver gives the same answer as the
NumPy reference at every eps.

### Dense partial OT (mass 0.5)

| n = m | Rust | NumPy ref. (x Rust) | POT `sinkhorn_log` (x Rust) | POT `sinkhorn` (x Rust) | iterations | peak RSS MB: Rust / NumPy / POT log / POT scaling |
|---|---|---|---|---|---|---|
| 250 | 2.9 ms | 15 ms (5.1x) | 112 ms (39x) | 25 ms (9x) | 18 | 125 / 127 / 133 / 132 |
| 500 | 12 ms | 80 ms (6.7x) | 251 ms (21x) | 80 ms (7x) | 13 | 127 / 133 / 158 / 152 |
| 1000 | 17 ms | 260 ms (15x) | 1.56 s (93x) | 1.00 s (59x) | 15 | 143 / 157 / 256 / 230 |
| 2000 | 41 ms | 967 ms (24x) | 5.7 s (139x) | 2.3 s (55x) | 10 | 188 / 248 / 649 / 530 |

POT's partial solvers keep full n x m Dykstra correction matrices (and its `sinkhorn` variant
multiplies by `diag(.)` as a dense n x n matrix, O(n^3) per iteration); ours keeps vector
corrections. POT's `sinkhorn_log` is log-domain; its `sinkhorn` is not.

### Sparse top-k pipeline (k = 32, d = 64)

| n = m | kept pairs | top-k: Rust | top-k: NumPy (x Rust) | solve: Rust | solve: NumPy ref. (x Rust) | iterations | peak RSS MB, top-k: Rust / NumPy | peak RSS MB, solve: Rust / NumPy | dense f64 C would need |
|---|---|---|---|---|---|---|---|---|---|
| 10 000 | 0.32 M | 0.058 s | 0.62 s (11x) | 0.085 s | 0.99 s (12x) | 76 | 144 / 611 | 134 / 146 | 0.75 GB |
| 50 000 | 1.6 M | 1.0 s | 14.5 s (14x) | 0.30 s | 5.7 s (19x) | 75 | 204 / 2518 | 178 / 238 | 19 GB |
| 100 000 | 3.2 M | 4.1 s | 61 s (15x) | 0.68 s | 13.4 s (20x) | 76 | 279 / 4912 | 232 / 351 | 75 GB |
| 200 000 | 6.4 M | 16.5 s | skipped (projected 244 s) | 2.2 s | 31.7 s (15x) | 76 | 329 / - | 341 / 540 | 298 GB |
| 500 000 | 16 M | 87 s | skipped | 5.6 s | 82 s (15x) | 76 | 629 / - | 669 / 1158 | 1.9 TB |
| 1 000 000 | 32 M | 5.3 s* | skipped | 13.4 s | 154 s (11x) | 76 | 1651* / - | 1199 / 2193 | 7.5 TB |

\* At 1M x 1M the exact global top-k is ~1.3e14 flops; projected from 500k it would take ~350 s
with the Rust kernel, over our 3-minute limit, so it was not run. The 1M solve uses candidates from
the exact top-k **within each point's own cluster** (cluster labels are known for this synthetic
data; 200 calls of the Rust top-k), which has the same shape (32 pairs per row) but is not the
global top-k. The NumPy top-k at 50k-100k peaks at 2.5-4.9 GB because each 2048-row block
materialises a 2048 x m similarity matrix plus an argpartition index matrix; the Rust kernel
works in 256 x 1024 tiles. Rust top-k returns the same neighbour set as NumPy on 100% (10k),
99.996% (50k) and 99.998% (100k) of rows; the two use different float32 GEMMs, so near-ties at
the k-th neighbour can resolve differently (the parity test checks this on small problems).

## Caveats

* One machine, a 4-vCPU VM; run-to-run noise is visible (the n = 1000, eps = 0.05 Rust Sinkhorn
  took 0.089 s in the main table and 0.063 s in the eps sweep). Small sizes (< 1 ms per
  iteration) are dominated by thread-pool and Python-call overhead.
* Synthetic clustered data only. Iteration counts depend on eps, tau and the data, and all
  methods here converge in tens to hundreds of iterations.
* POT's stopping rules differ from ours (they test the change of u or of the plan every 10th
  iteration); we calibrated stopThr once at n = 1000 for equal-or-better accuracy and report each
  run's actual distance to the exact plan rather than assuming it. POT iteration counts are
  inferred from its error log (+-10).
* POT "stabilized" and "scaling" are scaling-domain algorithms (matrix-vector products, no exp per
  iteration); comparing their speed to log-domain kernels compares different algorithms. Neither
  POT dense Sinkhorn variant is slower than the Rust one at eps = 0.05; the Rust advantage over POT
  here is in partial OT, memory, robustness at small eps, and the sparse path (we did not benchmark
  POT on the sparse path).
* The Rust dense solver keeps a transposed copy of C (2x input memory) above 1M entries because
  it measured ~30% faster per iteration at n = 4000; `col_mode="blocked"` avoids the copy.
* NumPy's elementwise exp is single-threaded; the NumPy reference is a reference, not a tuned
  NumPy implementation.
