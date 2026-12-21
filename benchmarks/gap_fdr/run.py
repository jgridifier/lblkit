"""Held-out gap calls with plain and adaptive Benjamini-Hochberg (audit(gap_fdr=...)).

    python benchmarks/gap_fdr/run.py benchmarks/gap_fdr/results.csv nist,cftc_units 5

Same planted cases as the scoreboard's uncovered component (eval.suite.links.uncovered_setup),
on seeds 100+ which the scoreboard (seeds 0-2) never uses. Per run, n sources lose their links
(forgotten links: targets still there) and n lose their targets too (real gaps).
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import polars as pl
from eval.suite import data as D, links as L
from lblkit.gaps import audit

OUT, PAIRS, NS = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3])
rows = []
for nm in PAIRS:
    d = getattr(D, nm)()
    n = max(3, min(15, d.gold["source_id"].n_unique() // 6))
    for tier in ("T0", "T2", "T4"):
        for mode in ("bh", "adaptive"):
            calls = false = found = gaps = 0
            share = []
            for seed in range(100, 100 + NS):
                src, tgt, m, truth = L.uncovered_setup(d, tier, seed, n, n)
                res = audit(src, tgt, m, checks=("uncovered",), seed=seed, gap_fdr=mode)
                un = [f for f in res.findings if f.kind == "uncovered"]
                y = np.array([len(truth.get(f.source[0], set())) == 0 for f in un])
                f = np.array([f.label == "likely_gap" for f in un])
                calls += f.sum(); false += (f & ~y).sum(); found += (f & y).sum(); gaps += y.sum()
                share.append(res.metrics.get("gap_null_share", np.nan))
            rows.append({"dataset": nm, "tier": tier, "gap_fdr": mode, "calls": int(calls),
                         "false_share": false / max(1, calls), "recall": found / max(1, gaps),
                         "null_share_mean": float(np.nanmean(share)), "seeds": NS})
            print(rows[-1], flush=True)
pl.DataFrame(rows).write_csv(OUT)
