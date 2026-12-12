#!/usr/bin/env python3
"""Speed and memory benchmark for lblkit.ot: NumPy reference vs Rust (lblkit_ot_rs) vs POT.

Every measurement runs in a fresh subprocess, so its peak RSS (ru_maxrss of that process) is
clean. Three kinds of memory are reported:

    peak_rss_mb        peak resident memory of the child
    over_import_mb     peak minus a child that only imports the libraries
    over_data_mb       peak minus a child that imports and builds the inputs (= solver working memory)

Benchmarks
    dense_sinkhorn   unbalanced Sinkhorn, cost = 1 - cosine of clustered unit vectors (d=64),
                     eps=0.05, tau_a=tau_b=0.5, tol=1e-6, max_iter=2000
                     numpy (reference) | rust | pot_stab (POT sinkhorn_stabilized) | pot_scaling (POT
                     "sinkhorn", not log-stabilised)
    dense_partial    entropic partial OT, same costs, mass = 0.5 (half of each side), eps=0.05
                     numpy | rust | pot_scaling (POT "sinkhorn") | pot_log (POT "sinkhorn_log")
    topk             top-k cosine candidates, k=32, float32 clustered embeddings, d=64
                     numpy (blockwise reference) | rust
    sparse_sinkhorn  unbalanced Sinkhorn on the top-k pairs (cost = 1 - sim), same parameters
                     numpy (sparse reference) | rust

POT's stopping rules are on different quantities than ours (ours: max change of a potential in
units of eps). We calibrate POT's stopThr once (n=1000) so its plan is at least as close to a
high-precision solution (our solver at tol=1e-12) as our tol=1e-6 plan is, then use that stopThr
at every size and report, per run, the L1 distance of each plan to the high-precision plan and the
max abs difference to our tol=1e-6 plan.

Usage
    python benchmarks/ot_speed/run.py                 # full run (~30-40 min on 4 cores)
    python benchmarks/ot_speed/run.py --quick         # small sizes only, for a smoke test
    python benchmarks/ot_speed/run.py --budget 120    # skip runs projected to take longer
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("OT_BENCH_CACHE", "/tmp/lblkit_ot_bench"))

EPS, TAU, TOL, MAX_ITER = 0.05, 0.5, 1e-6, 2000
MASS_FRAC = 0.5
K = 32
D = 64
REPEAT_IF_UNDER_S = 10.0  # median of 3 runs when one run takes less than this


# ============================================================================== data


def clustered(n: int, seed: int, nc: int, noise: float = 0.5, dtype=np.float64, chunk: int = 200_000):
    """n unit vectors in R^64 around nc shared cluster centres. Returns (X, labels)."""
    centres = np.random.default_rng(12345).normal(size=(nc, D)).astype(dtype)
    rng = np.random.default_rng(seed)
    lab = rng.integers(0, nc, n)
    X = np.empty((n, D), dtype=dtype)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        blk = centres[lab[s:e]] + noise * rng.standard_normal((e - s, D), dtype=dtype)
        blk /= np.linalg.norm(blk, axis=1, keepdims=True)
        X[s:e] = blk
    return X, lab


def dense_problem(n: int):
    X, _ = clustered(n, 1, nc=50)
    Y, _ = clustered(n, 2, nc=50)
    C = X @ Y.T
    np.subtract(1.0, C, out=C)  # in place: the input costs n*m*8 bytes, no temporary
    a = np.full(n, 1.0 / n)
    return C, a, a.copy()


def embeddings(n: int):
    X, lx = clustered(n, 1, nc=200, dtype=np.float32)
    Y, ly = clustered(n, 2, nc=200, dtype=np.float32)
    return X, Y, lx, ly


def cand_path(n: int, kind: str = "topk") -> Path:
    return CACHE / f"cand_{kind}_{n}.npz"


def load_cand(n: int, kind: str):
    z = np.load(cand_path(n, kind))
    return z["indptr"], z["indices"], z["cost"]


# ============================================================================== child side


def _import_all():
    import lblkit_ot_rs  # noqa: F401
    import ot  # noqa: F401

    from lblkit.ot import core  # noqa: F401


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _timed(fn, warm=None):
    if warm is not None:
        warm()
    times, out = [], None
    t0 = time.perf_counter()
    out = fn()
    times.append(time.perf_counter() - t0)
    if times[0] < REPEAT_IF_UNDER_S:
        for _ in range(2):
            t0 = time.perf_counter()
            out = fn()
            times.append(time.perf_counter() - t0)
    return out, times


def _plan_rows(C, f, g, eps, lc, r0, r1):
    with np.errstate(over="ignore", invalid="ignore"):
        T = np.exp((f[r0:r1, None] + g[None, :] - C[r0:r1]) / eps + lc)
    return np.nan_to_num(T, nan=0.0, posinf=0.0)


def _plan_metrics(C, plan_rows, eps, n, bench):
    """L1 distance to the high-precision plan and max abs difference to our tol=1e-6 plan,
    computed in row blocks (no extra n x m allocation)."""
    out = {}
    try:
        hp = np.load(CACHE / f"hp_{bench}_{n}.npz")
        ours = np.load(CACHE / f"ours_{bench}_{n}.npz")
    except FileNotFoundError:
        return out
    l1, mx, mass, tmax = 0.0, 0.0, 0.0, 0.0
    l1_ours = 0.0
    B = max(1, 2_000_000 // C.shape[1])
    for r0 in range(0, n, B):
        r1 = min(n, r0 + B)
        T = plan_rows(r0, r1)
        Th = _plan_rows(C, hp["f"], hp["g"], eps, float(hp["lc"]), r0, r1)
        To = _plan_rows(C, ours["f"], ours["g"], eps, float(ours["lc"]), r0, r1)
        l1 += float(np.abs(T - Th).sum())
        l1_ours += float(np.abs(To - Th).sum())
        mx = max(mx, float(np.abs(T - To).max()))
        mass += float(T.sum())
        tmax = max(tmax, float(To.max()))
    out.update(plan_l1_vs_exact=l1, ours_l1_vs_exact=l1_ours, plan_maxabs_vs_ours=mx,
               plan_maxabs_rel_vs_ours=mx / tmax if tmax > 0 else None, plan_mass=mass)
    return out


def child(spec: dict) -> dict:
    _import_all()
    import lblkit_ot_rs as rs
    import ot

    from lblkit.ot import core

    bench, method, n = spec["bench"], spec.get("method"), spec.get("n", 0)
    res: dict = {}
    if bench == "baseline":
        return {"peak_rss_mb": _rss_mb()}

    tiny_C, tiny_a, tiny_b = dense_problem(20)
    rs_warm = lambda: rs.sinkhorn_log_dense(tiny_C, tiny_a, tiny_b, EPS, TAU, TAU, 50, TOL)  # noqa: E731

    # ---------------------------------------------------------------- dense Sinkhorn / partial
    if bench in ("dense_sinkhorn", "dense_partial", "dense_eps"):
        eps = spec.get("eps", EPS)
        bkey = bench if bench != "dense_eps" else f"{bench}{eps:g}"
        C, a, b = dense_problem(n)
        mass = MASS_FRAC * min(a.sum(), b.sum())
        res["nnz"] = n * n
        if method == "data":
            return {"peak_rss_mb": _rss_mb()}
        partial = bench == "dense_partial"
        tol = spec.get("tol", TOL)
        max_iter = spec.get("max_iter", MAX_ITER)

        if method in ("rust", "rust_hp"):
            if partial:
                fn = lambda: rs.partial_log_dense(C, a, b, mass, eps, max_iter, tol)  # noqa: E731
            else:
                fn = lambda: rs.sinkhorn_log_dense(C, a, b, eps, TAU, TAU, max_iter, tol)  # noqa: E731
            out, times = _timed(fn, rs_warm)
            f, g = out[0], out[1]
            lc = out[2] if partial else 0.0
            it, conv = out[-2], out[-1]
            res["peak_rss_mb"] = _rss_mb()
            tag = "hp" if method == "rust_hp" else "ours"
            np.savez(CACHE / f"{tag}_{bkey}_{n}.npz", f=f, g=g, lc=lc)
            res.update(iters=int(it), converged=bool(conv))
            if method == "rust":
                res.update(_plan_metrics(C, lambda r0, r1: _plan_rows(C, f, g, eps, lc, r0, r1), eps, n, bkey))
        elif method == "numpy":
            if partial:
                fn = lambda: core._kernel_partial_log(C, a, b, mass, eps, max_iter, TOL)  # noqa: E731
            else:
                fn = lambda: core._kernel_sinkhorn_log(C, a, b, eps, TAU, TAU, max_iter, TOL)  # noqa: E731
            p, times = _timed(fn)
            res["peak_rss_mb"] = _rss_mb()
            res.update(iters=int(p.iters), converged=bool(p.converged))
            try:
                ours = np.load(CACHE / f"ours_{bkey}_{n}.npz")
                res["potential_maxabs_vs_rust"] = float(max(np.abs(p.f - ours["f"]).max(), np.abs(p.g - ours["g"]).max(),
                                                            abs(p.log_c - float(ours["lc"]))))
            except FileNotFoundError:
                pass
            res.update(_plan_metrics(C, lambda r0, r1: _plan_rows(C, p.f, p.g, eps, p.log_c, r0, r1), eps, n, bkey))
        elif method.startswith("pot"):
            thr = spec["stopThr"]
            numit = spec.get("numItermax", 20000)
            with warnings.catch_warnings(record=True) as wlist:
                warnings.simplefilter("always")
                if not partial:
                    pot_method = {"pot_stab": "sinkhorn_stabilized", "pot_scaling": "sinkhorn"}[method]
                    fn = lambda: ot.unbalanced.sinkhorn_unbalanced(  # noqa: E731
                        a, b, C, eps, TAU, method=pot_method, reg_type="entropy", stopThr=thr,
                        numItermax=numit, log=True)
                else:
                    pot_method = {"pot_scaling": "sinkhorn", "pot_log": "sinkhorn_log"}[method]
                    fn = lambda: ot.partial.entropic_partial_wasserstein(  # noqa: E731
                        a, b, C, eps, m=mass, method=pot_method, numItermax=numit, stopThr=thr, log=True)
                out, times = _timed(fn)
            res["peak_rss_mb"] = _rss_mb()
            T, log = out
            # POT checks (and logs) its error every 10th iteration and stops right after a check:
            # iterations = 10 * (checks - 1) + 1, up to +-10 when absorptions skip a check.
            res["iters_approx"] = 10 * (len(log.get("err", [])) - 1) + 1
            res["pot_warnings"] = sorted({str(w.message)[:120] for w in wlist})
            res["stopThr"] = thr
            res["finite"] = bool(np.all(np.isfinite(T)))
            res.update(_plan_metrics(C, lambda r0, r1: T[r0:r1], eps, n, bkey))
        else:
            raise ValueError(method)
        res.update(times=times, time_s=statistics.median(times), reps=len(times))
        return res

    # ---------------------------------------------------------------- top-k candidates
    if bench == "topk":
        X, Y, lx, ly = embeddings(n)
        if method == "data":
            return {"peak_rss_mb": _rss_mb()}
        if method == "rust":
            warm = lambda: rs.topk_cosine(X[:300], Y[:300], K)  # noqa: E731
            (ip, ix, sim), times = _timed(lambda: rs.topk_cosine(X, Y, K), warm)
            res["peak_rss_mb"] = _rss_mb()
            np.savez(cand_path(n), indptr=ip, indices=ix, cost=1.0 - sim)
        elif method == "numpy":
            (ip, ix, sim), times = _timed(lambda: core.topk_cosine(X, Y, K))
            res["peak_rss_mb"] = _rss_mb()
            try:
                z = np.load(cand_path(n))
                same = np.all(np.sort(ix.reshape(n, -1), 1) == z["indices"].reshape(n, -1), axis=1)
                res["rows_identical_to_rust"] = float(same.mean())
            except FileNotFoundError:
                pass
        elif method == "rust_cluster":
            # Candidates restricted to the point's own cluster (labels known): the exact top-k
            # inside each cluster. Used only where the global top-k is too slow (1M x 1M).
            def within():
                order_x, order_y = np.argsort(lx, kind="stable"), np.argsort(ly, kind="stable")
                cx = np.searchsorted(lx[order_x], np.arange(201))
                cy = np.searchsorted(ly[order_y], np.arange(201))
                ind = np.empty((n, K), np.int64)
                val = np.empty((n, K))
                for c in range(200):
                    rx, ry = order_x[cx[c]:cx[c + 1]], order_y[cy[c]:cy[c + 1]]
                    if len(rx) == 0:
                        continue
                    _, j, s = rs.topk_cosine(X[rx], Y[ry], K)
                    j = ry[j.reshape(len(rx), -1)]
                    s = s.reshape(len(rx), -1)
                    o = np.argsort(j, axis=1)
                    ind[rx] = np.take_along_axis(j, o, 1)
                    val[rx] = np.take_along_axis(s, o, 1)
                return np.arange(0, n * K + 1, K, dtype=np.int64), ind.ravel(), val.ravel()

            (ip, ix, sim), times = _timed(within, lambda: rs.topk_cosine(X[:300], Y[:300], K))
            res["peak_rss_mb"] = _rss_mb()
            np.savez(cand_path(n, "cluster"), indptr=ip, indices=ix, cost=1.0 - sim)
        else:
            raise ValueError(method)
        res.update(times=times, time_s=statistics.median(times), reps=len(times), nnz=int(len(ix)))
        return res

    # ---------------------------------------------------------------- sparse Sinkhorn
    if bench == "sparse_sinkhorn":
        kind = spec.get("cand", "topk")
        ip, ix, cost = load_cand(n, kind)
        a = np.full(n, 1.0 / n)
        b = a.copy()
        res["nnz"] = int(len(ix))
        res["empty_cols"] = int(np.sum(np.bincount(ix, minlength=n) == 0))
        if method == "data":
            return {"peak_rss_mb": _rss_mb(), "nnz": res["nnz"]}
        if method == "rust":
            out, times = _timed(lambda: rs.sinkhorn_log_sparse(ip, ix, cost, a, b, EPS, TAU, TAU, MAX_ITER, TOL), rs_warm)
            res["peak_rss_mb"] = _rss_mb()
            f, g, it, conv = out
            np.savez(CACHE / f"ours_sparse_{kind}_{n}.npz", f=f, g=g)
            vals, rm, cm = rs.plan_sparse(ip, ix, cost, f, g, EPS, 0.0)
            res.update(iters=int(it), converged=bool(conv), plan_mass=float(vals.sum()))
        elif method == "numpy":
            mi = spec.get("max_iter", MAX_ITER)
            p, times = _timed(lambda: core._kernel_sinkhorn_log_sparse(ip, ix, cost, a, b, EPS, TAU, TAU, mi, TOL))
            res["peak_rss_mb"] = _rss_mb()
            res.update(iters=int(p.iters), converged=bool(p.converged))
            try:
                z = np.load(CACHE / f"ours_sparse_{kind}_{n}.npz")
                res["potential_maxabs_vs_rust"] = float(max(np.abs(p.f - z["f"]).max(), np.abs(p.g - z["g"]).max()))
            except FileNotFoundError:
                pass
        else:
            raise ValueError(method)
        res.update(times=times, time_s=statistics.median(times), reps=len(times))
        return res

    raise ValueError(bench)


# ============================================================================== parent side


def run_child(spec: dict, timeout: float) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", json.dumps(spec)]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {**spec, "status": f"timeout after {timeout:.0f}s"}
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        tail = (p.stderr or "").strip().splitlines()[-3:]
        return {**spec, "status": f"failed (rc={p.returncode}): {' | '.join(tail)}"}
    line = [x for x in p.stdout.strip().splitlines() if x.startswith("{")][-1]
    return {**spec, **json.loads(line), "status": "ok", "child_wall_s": wall}


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def blas_info() -> dict:
    info = {"OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")}
    try:
        cfg = np.__config__.CONFIG["Build Dependencies"]["blas"]
        info["numpy_blas"] = f"{cfg.get('name')} {cfg.get('version')}"
    except Exception:  # noqa: BLE001
        pass
    try:  # ask the bundled OpenBLAS directly
        import ctypes
        import glob

        libdir = Path(np.__file__).parent.parent / "numpy.libs"
        for lib in glob.glob(str(libdir / "*openblas*.so*")):
            dll = ctypes.CDLL(lib)
            for sym in ("scipy_openblas_get_num_threads64_", "openblas_get_num_threads64_", "openblas_get_num_threads"):
                if hasattr(dll, sym):
                    info["openblas_threads"] = int(getattr(dll, sym)())
                    break
    except Exception:  # noqa: BLE001
        pass
    return info


class Runner:
    def __init__(self, budget: float, timeout: float):
        self.budget, self.timeout = budget, timeout
        self.rows: list[dict] = []
        self.data_rss: dict = {}
        self.baseline = None
        self.last: dict = {}

    def log(self, r: dict):
        keys = ("bench", "method", "n", "status", "time_s", "iters", "iters_approx", "peak_rss_mb", "plan_l1_vs_exact",
                "plan_maxabs_vs_ours", "potential_maxabs_vs_rust", "nnz")
        print("  " + "  ".join(f"{k}={r[k]:.4g}" if isinstance(r.get(k), float) else f"{k}={r.get(k)}" for k in keys if k in r),
              flush=True)

    def base(self):
        r = run_child({"bench": "baseline"}, 120)
        self.baseline = r["peak_rss_mb"]
        print(f"baseline (imports only): {self.baseline:.1f} MB", flush=True)

    def data(self, bench: str, n: int, **extra) -> float:
        key = (bench, n, extra.get("cand"))
        if key not in self.data_rss:
            r = run_child({"bench": bench, "method": "data", "n": n, **extra}, self.timeout)
            self.data_rss[key] = r.get("peak_rss_mb", float("nan"))
        return self.data_rss[key]

    def run(self, bench: str, method: str, n: int, power: float, record: bool = True, **extra) -> dict | None:
        """Run one measurement unless the previous size's time, scaled by (n/n_prev)^power,
        exceeds the budget."""
        budget = extra.pop("budget", self.budget)
        key = (bench, method, extra.get("cand"), extra.get("tag"), extra.get("eps"))
        prev = self.last.get(key)
        if prev is not None and prev[1] is None:
            r = {"bench": bench, "method": method, "n": n, **extra, "status": "skipped (previous size failed or skipped)"}
        elif prev is not None and prev[1] * (n / prev[0]) ** power > budget:
            proj = prev[1] * (n / prev[0]) ** power
            r = {"bench": bench, "method": method, "n": n, **extra, "status": f"skipped (projected {proj:.0f}s > budget {budget:.0f}s)",
                 "projected_s": proj}
        else:
            r = run_child({"bench": bench, "method": method, "n": n, **extra}, self.timeout)
        ok = r.get("status") == "ok"
        self.last[key] = (n, r.get("time_s") if ok else None)
        if ok and "peak_rss_mb" in r:
            d = self.data(bench, n, **({"cand": extra["cand"]} if "cand" in extra else {}))
            r["over_import_mb"] = r["peak_rss_mb"] - self.baseline
            r["over_data_mb"] = r["peak_rss_mb"] - d
            r["data_mb"] = d - self.baseline
        r["dense_equiv_mb"] = n * n * 8 / 2**20
        self.log(r)
        if record:
            self.rows.append(r)
        return r


def calibrate(R: Runner, bench: str, method: str, n: int, grid) -> dict:
    """Largest stopThr whose plan is at least as close to the high-precision plan as ours."""
    tried = []
    chosen = None
    for thr in grid:
        r = run_child({"bench": bench, "method": method, "n": n, "stopThr": thr}, R.timeout)
        tried.append({k: r.get(k) for k in ("stopThr", "status", "time_s", "iters_approx", "plan_l1_vs_exact",
                                             "ours_l1_vs_exact", "plan_maxabs_vs_ours")})
        print(f"  calibrate {bench}/{method} stopThr={thr:g}: L1 vs exact {r.get('plan_l1_vs_exact')} "
              f"(ours {r.get('ours_l1_vs_exact')}), maxabs vs ours {r.get('plan_maxabs_vs_ours')}", flush=True)
        if r.get("status") == "ok" and r.get("plan_l1_vs_exact") is not None and r["plan_l1_vs_exact"] <= r["ours_l1_vs_exact"]:
            chosen = thr
            break
    if chosen is None:
        chosen = grid[-1]
    return {"bench": bench, "method": method, "n": n, "chosen_stopThr": chosen, "tried": tried}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--budget", type=float, default=300.0, help="skip runs projected to exceed this many seconds")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--only", default="", help="comma list of: dense_sinkhorn, dense_partial, dense_eps, sparse "
                    "(merged into an existing results.json)")
    ap.add_argument("--tables-only", action="store_true", help="rewrite results.csv / chart.html from results.json")
    args = ap.parse_args()
    if args.child:
        print(json.dumps(child(json.loads(args.child))))
        return

    if args.tables_only:
        write_tables(json.loads((HERE / "results.json").read_text()))
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    import lblkit_ot_rs as rs
    import ot

    meta = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "cpu": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "rayon_threads": rs.num_threads(),
        "blas": blas_info(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pot": ot.__version__,
        "lblkit_ot_rs": rs.__version__,
        "params": {"eps": EPS, "tau": TAU, "tol": TOL, "max_iter": MAX_ITER, "partial_mass_frac": MASS_FRAC, "k": K, "d": D},
        "timing": f"median of 3 runs when one run takes < {REPEAT_IF_UNDER_S:.0f}s, otherwise 1 run",
    }
    print(json.dumps(meta, indent=1), flush=True)
    R = Runner(args.budget, args.timeout)
    R.base()
    only = set(args.only.split(",")) if args.only else None
    calib = []

    q = args.quick
    dense_ns = [250, 500, 1000] if q else [250, 500, 1000, 2000, 4000, 8000]
    partial_ns = [250, 500] if q else [250, 500, 1000, 2000]
    sparse_ns = [10_000, 50_000] if q else [10_000, 50_000, 100_000, 200_000, 500_000]
    big_n = None if q else 1_000_000

    # ------------------------------------------------------------------ dense Sinkhorn
    if only is None or "dense_sinkhorn" in only:
        print("\n== dense unbalanced Sinkhorn", flush=True)
        bench = "dense_sinkhorn"
        cal_n = 500 if q else 1000
        for n in sorted(set(dense_ns + [cal_n])):
            R.run(bench, "rust_hp", n, 2.5, record=False, tol=1e-12, max_iter=50_000, tag="hp")
            if n == cal_n:
                R.run(bench, "rust", n, 2.0, record=False)
                for m in ("pot_stab", "pot_scaling"):
                    calib.append(calibrate(R, bench, m, n, [1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12]))
        thr = {c["method"]: c["chosen_stopThr"] for c in calib if c["bench"] == bench}
        R.last.clear()
        for n in dense_ns:
            R.run(bench, "rust", n, 2.0)
            R.run(bench, "numpy", n, 2.0)
            R.run(bench, "pot_stab", n, 2.0, stopThr=thr["pot_stab"])
            R.run(bench, "pot_scaling", n, 2.0, stopThr=thr["pot_scaling"])

    # ------------------------------------------------------------------ dense partial
    if only is None or "dense_partial" in only:
        print("\n== dense partial OT", flush=True)
        bench = "dense_partial"
        cal_n = 500 if q else 1000
        for n in sorted(set(partial_ns + [cal_n])):
            R.run(bench, "rust_hp", n, 2.5, record=False, tol=1e-12, max_iter=50_000, tag="hp")
            if n == cal_n:
                R.run(bench, "rust", n, 2.0, record=False)
                for m in ("pot_log", "pot_scaling"):
                    calib.append(calibrate(R, bench, m, n, [1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12]))
        thr = {c["method"]: c["chosen_stopThr"] for c in calib if c["bench"] == bench}
        R.last.clear()
        for n in partial_ns:
            R.run(bench, "rust", n, 2.0)
            R.run(bench, "numpy", n, 2.0)
            R.run(bench, "pot_log", n, 2.0, stopThr=thr["pot_log"])
            R.run(bench, "pot_scaling", n, 3.0, stopThr=thr["pot_scaling"])  # POT forms diag(.) @ K: O(n^3)

    # ------------------------------------------------------------------ small-eps robustness (dense, n=1000)
    if only is None or "dense_eps" in only:
        print("\n== dense unbalanced Sinkhorn vs eps (n=1000, max_iter=10000)", flush=True)
        bench, n = "dense_eps", 1000
        thr = {c["method"]: c["chosen_stopThr"] for c in calib if c["bench"] == "dense_sinkhorn"}
        for eps in (0.05, 0.02, 0.01, 0.005, 0.002):
            R.run(bench, "rust_hp", n, 2.0, record=False, eps=eps, tol=1e-12, max_iter=200_000, tag="hp")
            R.run(bench, "rust", n, 2.0, eps=eps, max_iter=10_000)
            R.run(bench, "numpy", n, 2.0, eps=eps, max_iter=10_000)
            for m in ("pot_stab", "pot_scaling"):
                R.run(bench, m, n, 2.0, eps=eps, stopThr=thr.get(m, 1e-7), numItermax=50_000)

    # ------------------------------------------------------------------ sparse top-k pipeline
    if only is None or "sparse" in only:
        print("\n== sparse top-k pipeline", flush=True)
        for n in sparse_ns:
            R.run("topk", "rust", n, 2.0)
            R.run("topk", "numpy", n, 2.0, budget=150.0)  # NumPy top-k only up to ~2 minutes
            R.run("sparse_sinkhorn", "rust", n, 1.2, cand="topk")
            R.run("sparse_sinkhorn", "numpy", n, 1.2, cand="topk")
        if big_n:
            # global top-k at 1M x 1M is ~1.3e14 flops: run it only if projected under budget
            R.run("topk", "rust", big_n, 2.0, budget=180.0)
            if not cand_path(big_n).exists() or R.rows[-1].get("status") != "ok":
                R.run("topk", "rust_cluster", big_n, 1.0)
                cand = "cluster"
            else:
                cand = "topk"
            R.run("sparse_sinkhorn", "rust", big_n, 1.2, cand=cand)
            R.run("sparse_sinkhorn", "numpy", big_n, 1.2, cand=cand)

    out = {"meta": {**meta, "baseline_import_rss_mb": R.baseline}, "calibration": calib, "runs": R.rows}
    if only is not None and (HERE / "results.json").exists():
        # partial rerun: keep the other benches' rows from the previous results.json
        groups = {"dense_sinkhorn": {"dense_sinkhorn"}, "dense_partial": {"dense_partial"}, "dense_eps": {"dense_eps"},
                  "sparse": {"topk", "sparse_sinkhorn"}}
        redone = set().union(*(groups[o] for o in only))
        old = json.loads((HERE / "results.json").read_text())
        out["runs"] = [r for r in old["runs"] if r["bench"] not in redone] + R.rows
        out["calibration"] = [c for c in old.get("calibration", []) if c["bench"] not in redone] + calib
        out["meta"]["partial_reruns"] = old["meta"].get("partial_reruns", []) + [{"date": meta["date"], "only": sorted(only)}]
    (HERE / "results.json").write_text(json.dumps(out, indent=1, default=float))
    write_tables(out)
    print("\nwrote results.json, results.csv, chart.html", flush=True)


# ============================================================================== outputs


def write_tables(out: dict):
    import altair as alt
    import polars as pl

    cols = ["bench", "method", "n", "eps", "status", "time_s", "reps", "iters", "iters_approx", "converged", "nnz", "cand",
            "peak_rss_mb", "over_import_mb", "over_data_mb", "data_mb", "dense_equiv_mb", "plan_l1_vs_exact",
            "ours_l1_vs_exact", "plan_maxabs_vs_ours", "plan_maxabs_rel_vs_ours", "potential_maxabs_vs_rust", "stopThr",
            "rows_identical_to_rust", "empty_cols", "projected_s"]
    recs = [{c: r.get(c) for c in cols} for r in out["runs"]]
    schema = {c: pl.Float64 for c in cols}
    schema.update(bench=pl.Utf8, method=pl.Utf8, status=pl.Utf8, cand=pl.Utf8, n=pl.Int64, reps=pl.Int64, iters=pl.Int64,
                  iters_approx=pl.Int64, nnz=pl.Int64, converged=pl.Boolean, empty_cols=pl.Int64)
    df = pl.DataFrame(recs, schema=schema)
    df.write_csv(HERE / "results.csv")

    ok = df.filter(pl.col("status") == "ok").with_columns(
        (pl.col("bench") + pl.when(pl.col("cand") == "cluster").then(pl.lit(" (within-cluster cand.)")).otherwise(pl.lit(""))).alias("panel"))
    base = alt.Chart(alt.Data(values=ok.filter(pl.col("bench") != "dense_eps").to_dicts()))  # records: no pandas needed
    eps_base = alt.Chart(alt.Data(values=ok.filter(pl.col("bench") == "dense_eps").to_dicts()))
    eps_time = eps_base.mark_line(point=True).encode(
        x=alt.X("eps:Q", scale=alt.Scale(type="log"), title="eps"),
        y=alt.Y("time_s:Q", scale=alt.Scale(type="log"), title="wall time (s)"),
        color=alt.Color("method:N"),
        tooltip=["method:N", "eps:Q", "time_s:Q", "iters:Q", "iters_approx:Q", "plan_l1_vs_exact:Q"],
    ).properties(width=260, height=200, title="Dense unbalanced Sinkhorn, n = 1000: time vs eps")
    eps_err = eps_base.mark_line(point=True).encode(
        x=alt.X("eps:Q", scale=alt.Scale(type="log"), title="eps"),
        y=alt.Y("plan_l1_vs_exact:Q", scale=alt.Scale(type="log"), title="plan L1 distance to exact"),
        color=alt.Color("method:N"),
        tooltip=["method:N", "eps:Q", "plan_l1_vs_exact:Q"],
    ).properties(width=260, height=200, title="... and plan error vs eps")
    time_chart = base.mark_line(point=True).encode(
        x=alt.X("n:Q", scale=alt.Scale(type="log"), title="n = m"),
        y=alt.Y("time_s:Q", scale=alt.Scale(type="log"), title="wall time (s)"),
        color=alt.Color("method:N"),
        tooltip=["bench:N", "method:N", "n:Q", "time_s:Q", "iters:Q", "peak_rss_mb:Q", "over_data_mb:Q"],
    ).properties(width=260, height=200).facet(facet=alt.Facet("panel:N", title=None), columns=3).resolve_scale(x="independent", y="independent")
    mem_chart = base.mark_line(point=True).encode(
        x=alt.X("n:Q", scale=alt.Scale(type="log"), title="n = m"),
        y=alt.Y("peak_rss_mb:Q", scale=alt.Scale(type="log"), title="peak RSS (MB)"),
        color=alt.Color("method:N"),
        tooltip=["bench:N", "method:N", "n:Q", "peak_rss_mb:Q", "over_import_mb:Q", "over_data_mb:Q", "dense_equiv_mb:Q"],
    ).properties(width=260, height=200).facet(facet=alt.Facet("panel:N", title=None), columns=3).resolve_scale(x="independent", y="independent")
    chart = alt.vconcat(
        time_chart.properties(title="Wall time (log-log)"),
        mem_chart.properties(title="Peak resident memory of the run's process (log-log)"),
        alt.hconcat(eps_time, eps_err),
    )
    chart.save(str(HERE / "chart.html"))

    # markdown summary on stdout (pasted into README by hand)
    def t(bench, method, n, cand=None):
        f = ok.filter((pl.col("bench") == bench) & (pl.col("method") == method) & (pl.col("n") == n))
        if cand:
            f = f.filter(pl.col("cand") == cand)
        return f.row(0, named=True) if f.height else None

    print("\n### dense")
    for bench, others in (("dense_sinkhorn", ("numpy", "pot_stab", "pot_scaling")), ("dense_partial", ("numpy", "pot_log", "pot_scaling"))):
        print(f"\n{bench}\n| n | rust s | " + " | ".join(f"{o} s (x)" for o in others) + " | rust peak MB | numpy peak MB |")
        for n in sorted(set(ok.filter(pl.col("bench") == bench)["n"].to_list())):
            r = t(bench, "rust", n)
            if not r:
                continue
            cells = []
            for o in others:
                x = t(bench, o, n)
                cells.append(f"{x['time_s']:.3g} ({x['time_s'] / r['time_s']:.1f}x)" if x else "-")
            npy = t(bench, "numpy", n)
            print(f"| {n} | {r['time_s']:.3g} | " + " | ".join(cells) + f" | {r['peak_rss_mb']:.0f} | {npy['peak_rss_mb'] if npy else float('nan'):.0f} |")


if __name__ == "__main__":
    main()
