"""Held-out coverage and size of suggest()'s conformal candidate sets.

    python benchmarks/conformal_sets/run.py results_40seeds.csv kev_attack,cftc_units 40 benchmarks/cross_domain/data
    python benchmarks/conformal_sets/run.py results.csv nist,cftc_units,cuad,kev_attack,ics_mitigation,attack_nist,dfars_far_hard 5 benchmarks/cross_domain/data

Per seed (100+), 15% of the linked source clauses lose their links (forgotten links: their targets
stay in the corpus). suggest() is fitted on the rest and asked about the hidden clauses. A set
covers when it holds at least one of the clause's real targets. Nothing was tuned: the threshold is
the plain split-conformal quantile at set_alpha; set_rule="margin" is the first version, "auto" the default; set_exact=True is the split version
with an exact guarantee.
"""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT, PAIRS, NS = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3])
XDIR = Path(sys.argv[4]) if len(sys.argv) > 4 else ROOT / "benchmarks" / "cross_domain" / "data"
import numpy as np
import polars as pl
from eval.suite import data as D
from lblkit.gaps.bridge import suggest


def load(nm):
    if nm in ("nist", "cftc_units"):
        d = getattr(D, nm)()
        return d.src, d.tgt, d.gold
    d = XDIR / nm
    src = pl.read_csv(d / "source.csv").select("clause_id", "text")
    tgt = pl.read_csv(d / "target.csv").select("clause_id", "text")
    gold = pl.read_csv(d / "gold.csv").select("source_id", "target_id")
    return src.filter(pl.col("clause_id").is_in(gold["source_id"].unique().to_list())), tgt, gold


rows = []
for nm in PAIRS:
    src, tgt, gold = load(nm)
    truth = {}
    for s, t in zip(gold["source_id"], gold["target_id"]):
        truth.setdefault(s, set()).add(t)
    for alpha, rule, exact in ((0.1, "margin", False), (0.1, "auto", False), (0.2, "auto", False), (0.1, "auto", True)):
        cov, size, top3, picked = [], [], [], []
        for seed in range(100, 100 + NS):
            rng = random.Random(seed)
            linked = sorted(truth)
            hide = set(rng.sample(linked, max(5, int(0.15 * len(linked)))))
            train = gold.filter(~pl.col("source_id").is_in(list(hide)))
            sg = suggest(src, tgt, train, sources=sorted(hide), k=3, seed=seed, set_alpha=alpha, set_rule=rule,
                         set_exact=exact)
            picked.append(sg.set_rule)
            for s in sorted(hide):
                st = sg.sets.get(s, [])
                cov.append(bool(set(st) & truth[s]))
                size.append(len(st))
                t3 = set(sg.candidates.filter(pl.col("source_id") == s)["target_id"].to_list())
                top3.append(bool(t3 & truth[s]))
        size = np.array(size)
        rows.append({"pair": nm, "set_alpha": alpha, "set_rule": rule, "set_exact": exact,
                     "picked": " ".join(f"{r}:{picked.count(r)}" for r in sorted(set(picked))), "target": 1 - alpha, "coverage": float(np.mean(cov)),
                     "median_size": float(np.median(size)), "mean_size": float(size.mean()),
                     "share_size_1": float((size == 1).mean()), "p90_size": float(np.percentile(size, 90)),
                     "top3_coverage": float(np.mean(top3)), "targets": tgt.height, "clauses": len(cov)})
        print(rows[-1], flush=True)
pl.DataFrame(rows).write_csv(OUT)
