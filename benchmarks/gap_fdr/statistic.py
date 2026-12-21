"""Held-out gap calls with the similarity statistic and with the rehearsed choice (audit(gap_statistic=...)).

    python benchmarks/gap_fdr/statistic.py benchmarks/gap_fdr/statistic.csv nist,cuad,kev_attack,ics_mitigation,attack_nist,dfars_far_hard 3 benchmarks/cross_domain/data

Same planted cases as benchmarks/gap_fdr/run.py (eval.suite.links.uncovered_setup), seeds 100+.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import polars as pl
from eval.suite import data as D, links as L
from lblkit.gaps import audit
from lblkit.gaps.calibrate import auc

OUT, PAIRS, NS = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3])
XDIR = Path(sys.argv[4]) if len(sys.argv) > 4 else ROOT / "benchmarks" / "cross_domain" / "data"


def load(nm):
    if nm in ("nist", "cftc_units"):
        return getattr(D, nm)()
    d = XDIR / nm
    src = pl.read_csv(d / "source.csv").select("clause_id", "text")
    tgt = pl.read_csv(d / "target.csv").select("clause_id", "text")
    gold = pl.read_csv(d / "gold.csv").select("source_id", "target_id")
    src = src.filter(pl.col("clause_id").is_in(gold["source_id"].unique().to_list()))
    return D.LinkData(nm, "", src, tgt, gold, lambda c: c)


rows = []
for nm in PAIRS:
    d = load(nm)
    n = max(3, min(15, d.gold["source_id"].n_unique() // 6))
    for tier in (("T0", "T2", "T4") if nm in ("nist", "cftc_units") else ("T0",)):
        for mode in ("similarity", "auto"):
            calls = false = found = gaps = 0
            used, S, Y = [], [], []
            for seed in range(100, 100 + NS):
                src, tgt, m, truth = L.uncovered_setup(d, tier, seed, n, n)
                res = audit(src, tgt, m, checks=("uncovered",), seed=seed, gap_statistic=mode)
                un = [f for f in res.findings if f.kind == "uncovered" and "p" in f.evidence]
                y = np.array([len(truth.get(f.source[0], set())) == 0 for f in un])
                f = np.array([f.label == "likely_gap" for f in un])
                calls += f.sum(); false += (f & ~y).sum(); found += (f & y).sum(); gaps += y.sum()
                used.append(res.metrics.get("gap_statistic", {}).get("used", "similarity"))
                S.append(np.array([1 - f.evidence["p"] for f in un])); Y.append(y)
            rows.append({"dataset": nm, "tier": tier, "gap_statistic": mode, "used": ",".join(sorted(set(used))),
                         "auc": auc(np.concatenate(S), np.concatenate(Y)), "calls": int(calls),
                         "false_share": false / max(1, calls), "recall": found / max(1, gaps), "seeds": NS})
            print(rows[-1], flush=True)
pl.DataFrame(rows).write_csv(OUT)
