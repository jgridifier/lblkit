"""Gap eval of concept-cluster OT (lblkit.ot.hier) on eval/suite/ot.py's cases and metrics.

    python benchmarks/ot_dev/hier_eval.py          # test seeds 1000-1009 -> hier_eval.csv
    python benchmarks/ot_dev/hier_eval.py --dev    # dev seeds 0-9        -> hier_eval_dev.csv

Methods (gap score = mass a source cannot place):
  nearest neighbour, unbalanced OT, control: targets scrambled   eval/suite/ot.py, unchanged
  flat OT (k=1)          lblkit.ot.hier with one cluster = lblkit.ot.transport defaults
  concept clusters [..]  the two-level plan, three settings picked on dev seeds 0-9 (CONFIGS)
  kill: random clusters  each of them with every clause's cluster memberships permuted (same sizes)

If the concept level does the work, random clusters must score worse than real ones.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hier_common as H  # noqa: E402
from lblkit.ot.hier import HierConfig  # noqa: E402

E = H.E
HERE = Path(__file__).resolve().parent

# chosen on eval/suite/ot.py dev seeds 0-9 (hier_tune_gaps.csv), never on the test seeds:
CONFIGS = {
    # best mean gap AUC over all 10 dev cells: a weak soft concept prior, i.e. nearly flat OT
    "concept clusters [dev best: soft prior]": dict(cluster="lsa", k_scale=1.0, soft=3, cluster_cost="mean",
                                                    combine="prior", prior_weight=0.25, eps_c=0.3, tau_c=3.0),
    # best HOTT-style two-level plan (combine=product) on the same objective
    "concept clusters [dev best two-level]": dict(cluster="spectral", k_scale=0.5, soft=3, cluster_cost="chamfer",
                                                  combine="product"),
    # best on the CFTC dev cells alone
    "concept clusters [dev best on CFTC]": dict(cluster="lsa", k_scale=1.0, soft=1, cluster_cost="mean",
                                                combine="product", eps_c=0.1, tau_c=0.1),
}

TIMES: dict[str, float] = {}


def timed(name, fn):
    def run(c):
        t = time.perf_counter()
        out = fn(c)
        TIMES[name] = TIMES.get(name, 0.0) + time.perf_counter() - t
        return out
    return run


def methods():
    ms = [
        ("nearest neighbour (1 - max sim)", E.m_maxsim, "baseline"),
        ("unbalanced OT", E.m_unbalanced, "base"),
        ("control: targets scrambled per source", E.m_shuffled, "control"),
        ("flat OT (hier k=1)", H.hier_gap_method(HierConfig(k=1)), "baseline"),
    ]
    for name, kw in CONFIGS.items():
        cfg = HierConfig(**kw)
        ms += [(name, H.hier_gap_method(cfg), "experimental"),
               ("kill: random clusters " + name.split(" ", 2)[2], H.hier_gap_method(cfg, shuffle=True), "control")]
    return [E.Method(n, timed(n, f), s, "") for n, f, s in ms]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args(argv)
    seeds = list(range(10)) if a.dev else list(range(1000, 1010))
    t0 = time.time()
    cases = H.gap_cases(seeds)
    print(f"{len(cases)} cases built in {time.time() - t0:.0f}s")
    E.METHODS = methods()
    df = E.evaluate(cases)
    out = HERE / ("hier_eval_dev.csv" if a.dev else "hier_eval.csv")
    df.write_csv(out)
    v = df.filter((pl.col("check") == "gap vs covered") & (pl.col("metric") == "auc")).with_columns(
        cell=pl.format("{} [{}, {}]", pl.col("value").round(3), pl.col("lo").round(2), pl.col("hi").round(2)),
        key=pl.col("dataset").str.replace("cftc_units", "cftc") + "/" + pl.col("tier"))
    with pl.Config(tbl_rows=20, tbl_width_chars=300, tbl_cols=20, fmt_str_lengths=40):
        print(v.pivot(on="key", index="method", values="cell"))
    print("seconds per method over all cases:", {k: round(t, 1) for k, t in TIMES.items()})
    print("wrote", out)


if __name__ == "__main__":
    main()
