"""Dev-only tuning of concept-cluster OT (lblkit.ot.hier). Never touches the test seeds.

    python benchmarks/ot_dev/hier_tune.py gaps    # eval/suite/ot.py dev seeds 0-9 -> hier_tune_gaps.csv
    python benchmarks/ot_dev/hier_tune.py links   # link verify seeds 100-104   -> hier_tune_links.csv

Objective: mean AUC over the cells (gaps: gap vs covered on sim x4, NIST T0/T2/T4, CFTC
T0/T2/T4; links: wrong vs right on every verify tier of NIST and CFTC). CFTC means are reported
next to it because that is where the idea is supposed to help.
"""

from __future__ import annotations

import itertools
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hier_common as H  # noqa: E402
from lblkit.gaps.calibrate import auc  # noqa: E402
from lblkit.ot.hier import HierConfig  # noqa: E402

HERE = Path(__file__).resolve().parent
_CASES: list = []


def gap_score(cfg_kw) -> dict:
    cfg = HierConfig(**cfg_kw)
    fn = H.hier_gap_method(cfg)
    g: dict = {}
    for c in _CASES:
        o = fn(c)
        s, y = g.setdefault((c.dataset, c.tier), ([], []))
        s.append(o["gap"])
        y.append(c.gap)
    r = {f"{d}/{t}": auc(np.concatenate(s), np.concatenate(y)) for (d, t), (s, y) in g.items()}
    return {**cfg_kw, **r, "mean": float(np.mean(list(r.values()))),
            "cftc_mean": float(np.mean([v for k, v in r.items() if k.startswith("cftc")]))}


def link_score(cfg_kw) -> dict:
    cfg = HierConfig(marginals="breadth", **cfg_kw)
    r = {f"{d}/{t}": v[0] for (d, t), v in H.link_aucs(H.hier_link_fn(cfg), range(100, 105)).items()}
    return {**cfg_kw, **r, "mean": float(np.mean(list(r.values()))),
            "cftc_mean": float(np.mean([v for k, v in r.items() if k.startswith("cftc")]))}


def grid():
    base = [dict(k=1)]
    for cluster, ks, soft, cost, comb in itertools.product(
            ("spectral", "lsa"), (0.5, 1.0, 2.0), (1, 2, 3), ("chamfer", "w", "mean"),
            ("product", "normalise", "prior")):
        kw = dict(cluster=cluster, k_scale=ks, soft=soft, cluster_cost=cost, combine=comb)
        if comb == "prior":
            for pw in (0.25, 1.0):
                base.append({**kw, "prior_weight": pw})
        else:
            base.append(kw)
    return base


def stage2(best: list[dict]):
    out = []
    for kw in best:
        for ec, tc in ((0.03, 0.3), (0.3, 0.3), (0.1, 1.0), (0.3, 3.0), (0.1, 0.1)):
            out.append({**kw, "eps_c": ec, "tau_c": tc})
    return out


def warm(what: str):
    """Build the cases and fill the similarity / embedding caches (in each worker: polars and the
    Rust kernels do not survive a fork, so workers are spawned and warm their own caches)."""
    global _CASES
    if what == "gaps":
        _CASES = H.gap_cases(range(10), log=lambda *a: None)
        for c in _CASES:
            for cl in ("spectral", "lsa"):
                for ks in (0.5, 1.0, 2.0):
                    H.embedding(("gap", c.dataset, c.tier, c.seed), c.S, c.extra.get("texts"),
                                HierConfig(cluster=cl, k_scale=ks))
    else:
        for cl in ("spectral", "lsa"):
            for ks in (0.5, 1.0, 2.0):
                def touch(s, t, m, _S=None, _key=None, cfg=HierConfig(cluster=cl, k_scale=ks)):
                    H.embedding(_key, _S, (s["text"].to_list(), t["text"].to_list()), cfg)
                    return m.with_columns(pl.lit(0.0).alias("score"))
                H.link_aucs(touch, range(100, 105))


def run(what: str, procs: int = 4):
    fn = gap_score if what == "gaps" else link_score
    t0 = time.time()
    rows = []
    with get_context("spawn").Pool(procs, initializer=warm, initargs=(what,)) as pool:
        for r in pool.imap_unordered(fn, grid()):
            rows.append(r)
            if len(rows) % 20 == 0:
                print(len(rows), f"{time.time() - t0:.0f}s", flush=True)
        df = pl.DataFrame(rows, infer_schema_length=None).sort("mean", descending=True)
        top = [{k: v for k, v in r.items() if k in HierConfig.__dataclass_fields__ and v is not None}
               for r in df.head(6).to_dicts()]
        top += [{k: v for k, v in r.items() if k in HierConfig.__dataclass_fields__ and v is not None}
                for r in df.sort("cftc_mean", descending=True).head(3).to_dicts()]
        for r in pool.imap_unordered(fn, stage2([t for t in top if t.get("k") != 1])):
            rows.append(r)
    df = pl.DataFrame(rows, infer_schema_length=None).sort("mean", descending=True)
    out = HERE / f"hier_tune_{what}.csv"
    df.write_csv(out)
    with pl.Config(tbl_rows=25, tbl_width_chars=260, tbl_cols=30, float_precision=3):
        print(df.head(20))
        print(df.filter(pl.col("k") == 1))
    print("wrote", out, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "gaps")
