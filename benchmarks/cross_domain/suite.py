"""One command for the whole cross-domain eval: build, score, leaderboard.

    python benchmarks/cross_domain/suite.py --quick     # 1 seed, shared tiers only, every pair (~15 min on 4 cores)
    python benchmarks/cross_domain/suite.py             # 3 seeds, shared tiers + every method, every pair
    python benchmarks/cross_domain/suite.py --board     # rebuild the leaderboard from saved results

Every (part, pair) is its own job, run in parallel (--jobs, default: CPU count) with its own result
file, so a slow method never holds the rest back and nothing overwrites anything. A job that runs
past --budget minutes is stopped and recorded as "over budget": run time on real-size corpora is
part of the result. jobs.csv keeps how long each job took.

Similarity methods (tfidf_word, tfidf_char, bm25, ncd) are scored inside the shared tiers
(retrieve ranks with each; verify reports 1 - similarity under each), so they need no job of their own.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from eval.suite import data as D  # noqa: E402

PAIRS = list(D.XDOMAIN)
SLOW_FIRST = ["attack_nist", "dfars_far_hard", "dfars_far", "kev_attack", "cuad", "ics_mitigation"]


def jobs(quick: bool, pairs: list[str], methods: list[str] | None, core: bool = True) -> list[tuple[str, str, str]]:
    from lblkit.methods import methods as registry

    out = [("core", "", p) for p in pairs] if core else []
    if not quick:
        names = methods or [m.name for m in registry() if m.kind in ("link_scorer", "calibrator")]
        out += [("methods", m, p) for m in names for p in pairs if p != "dfars_far"]  # the published copy only in core
    return sorted(out, key=lambda j: (SLOW_FIRST.index(j[2]) if j[2] in SLOW_FIRST else 99, j[0] != "core"))


def run_job(job, seeds: int, parts: Path, budget_min: float, log_dir: Path) -> dict:
    part, method, pair = job
    env = dict(os.environ, XD_PARTS=str(parts), XD_METHODS=method)
    cmd = [sys.executable, str(HERE / "run.py"), "--part", part, "--seeds", str(seeds), "--names", pair]
    tag = f"{part}_{method or 'shared'}_{pair}"
    t0 = time.time()
    with open(log_dir / f"{tag}.log", "w") as fh:
        try:
            r = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=budget_min * 60, cwd=ROOT)
            status = "ok" if r.returncode == 0 else f"error {r.returncode}"
        except subprocess.TimeoutExpired:
            status = "over budget"
    sec = round(time.time() - t0, 1)
    print(f"{time.strftime('%H:%M:%S')} {tag}: {status} in {sec:.0f}s", flush=True)
    return {"part": part, "method": method or "shared tiers", "pair": pair, "seconds": sec, "status": status, "seeds": seeds}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1 seed, shared tiers only")
    ap.add_argument("--seeds", type=int)
    ap.add_argument("--pairs", nargs="*", default=PAIRS)
    ap.add_argument("--methods", nargs="*", help="only these registered methods")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--budget", type=float, default=90, help="minutes per job before it is stopped")
    ap.add_argument("--board", action="store_true", help="only rebuild the leaderboard")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--no-core", action="store_true", help="only the method jobs (e.g. to add one method)")
    a = ap.parse_args(argv)
    out = HERE / ("results_quick" if a.quick else "results")
    parts = out / "parts"
    if not a.board:
        if not a.skip_build and not all((HERE / "data" / p / "gold.csv").exists() for p in a.pairs):
            subprocess.run([sys.executable, str(HERE / "build.py")], check=True, cwd=ROOT)
        parts.mkdir(parents=True, exist_ok=True)
        logs = out / "logs"
        logs.mkdir(exist_ok=True)
        seeds = a.seeds or (1 if a.quick else 3)
        todo = jobs(a.quick, a.pairs, a.methods, core=not a.no_core)
        print(f"{len(todo)} jobs, {a.jobs} at a time, {seeds} seed(s), budget {a.budget:.0f} min each", flush=True)
        with ThreadPoolExecutor(a.jobs) as ex:
            rows = list(ex.map(lambda j: run_job(j, seeds, parts, a.budget, logs), todo))
        new = pl.DataFrame(rows)
        jf = out / "jobs.csv"
        if jf.exists():  # keep earlier jobs that were not rerun
            old = pl.read_csv(jf)
            new = pl.concat([old.join(new, on=["part", "method", "pair"], how="anti"), new], how="diagonal_relaxed")
        new.write_csv(jf)
    import importlib.util

    spec = importlib.util.spec_from_file_location("xd_summarize", HERE / "summarize.py")
    summarize = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(summarize)
    summarize.main(out)


if __name__ == "__main__":
    main()
