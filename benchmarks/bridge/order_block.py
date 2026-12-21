"""Reading order when the unlinked clauses are scattered (forgotten links) and when they are one
stretch (a section nobody has mapped yet), with and without the reading-order channel.

    python benchmarks/bridge/order_block.py benchmarks/bridge/order_block.csv dfars_far_hard,kev_attack,cftc_units,attack_nist,ics_mitigation,cuad

Seeds 100-102; a seventh of the linked source clauses are hidden, either at random or as one
contiguous stretch in document order. Scored: right target in the top 3, and coverage and mean size
of the 90% candidate sets.
"""
import random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, polars as pl
from eval.suite import data as D
from lblkit.gaps import suggest
OUT, PAIRS = sys.argv[1], sys.argv[2]
X = sys.argv[3] if len(sys.argv) > 3 else str(ROOT / "benchmarks" / "cross_domain" / "data")
rows = []
def load(nm):
    if nm in ("nist", "cftc_units"):
        d = getattr(D, nm)(); return d.src, d.tgt, d.gold
    src = pl.read_csv(f"{X}/{nm}/source.csv").select("clause_id", "text"); tgt = pl.read_csv(f"{X}/{nm}/target.csv").select("clause_id", "text")
    g = pl.read_csv(f"{X}/{nm}/gold.csv").select("source_id", "target_id")
    return src.filter(pl.col("clause_id").is_in(g["source_id"].unique().to_list())), tgt, g
for nm in PAIRS.split(","):
    src, tgt, g = load(nm)
    truth = {}
    for s, t in zip(g["source_id"], g["target_id"]): truth.setdefault(s, set()).add(t)
    order = [x for x in src["clause_id"].to_list() if x in truth]
    for pattern in ("scattered", "block"):
        for wo in (0.0, None):
            h3, cov, size, wsel = [], [], [], []
            for seed in range(100, 103):
                rng = random.Random(seed); n = max(5, len(order) // 7)
                if pattern == "scattered":
                    hide = set(rng.sample(order, n))
                else:
                    st = rng.randrange(0, len(order) - n); hide = set(order[st:st + n])
                sg = suggest(src, tgt, g.filter(~pl.col("source_id").is_in(list(hide))), sources=sorted(hide), k=3, seed=seed, order_weight=wo)
                c = sg.candidates.group_by("source_id").agg(pl.col("target_id"))
                h3 += [bool(set(ts) & truth[s]) for s, ts in zip(c["source_id"], c["target_id"])]
                cov += [bool(set(sg.sets.get(s, [])) & truth[s]) for s in hide]
                size += [len(sg.sets.get(s, [])) for s in hide]
                wsel.append(sg.order_weight)
            rows.append({"pair": nm, "hidden": pattern, "reading_order": wo is None, "top3": float(np.mean(h3)),
                         "set_coverage": float(np.mean(cov)), "mean_set": float(np.mean(size)),
                         "order_weights": " ".join(f"{w:g}" for w in wsel)})
            print(nm, pattern, "order" if wo is None else "no order", "top3", round(np.mean(h3), 3), "set cov", round(np.mean(cov), 3),
                  "mean set", round(np.mean(size), 1), "order w", wsel, flush=True)
pl.DataFrame(rows).write_csv(OUT)
