"""Held-out test of lblkit.gaps.suggest: can the mapping's own links teach a word bridge that
finds the right target for clauses nobody has linked yet?

    python benchmarks/bridge/run.py results.csv PAIRS SEEDS [XDOMAIN_DATA_DIR]
    python benchmarks/bridge/run.py benchmarks/bridge/results.csv nist,cftc_units,attack_nist 5

For each seed, a fifth of the linked source clauses lose their links; suggest() learns the
bridge (and picks its blend weight by cross-validation) from the remaining links only, and ranks
targets for the hidden clauses. Scored: share of hidden clauses with a real target at rank 1, in
the top 3 and in the top 10, against tf-idf alone (weight 0) on the same split. Seeds 100+; the
blend weights tried (0, 0.3, 0.5, 0.7) were looked at on NIST and the EU-US units, seeds 0-4.
"""

import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval.suite import data as D  # noqa: E402
from lblkit.gaps import suggest  # noqa: E402

OUT, PAIRS, NS = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3])
XDIR = Path(sys.argv[4]) if len(sys.argv) > 4 else ROOT / "benchmarks" / "cross_domain" / "data"


def load(name):
    if name in ("nist", "cftc_units"):
        return getattr(D, name)()
    d = XDIR / name
    src = pl.read_csv(d / "source.csv").select("clause_id", "text")
    gold = pl.read_csv(d / "gold.csv").select("source_id", "target_id")
    src = src.filter(pl.col("clause_id").is_in(gold["source_id"].unique().to_list()))
    return D.LinkData(name, "", src, pl.read_csv(d / "target.csv").select("clause_id", "text"), gold, str)


rows = []
for name in PAIRS:
    d = load(name)
    gold = defaultdict(set)
    for s, t in zip(d.gold["source_id"], d.gold["target_id"]):
        gold[s].add(t)
    for seed in range(100, 100 + NS):
        rng = random.Random(seed)
        hide = set(rng.sample(sorted(gold), max(5, len(gold) // 5)))
        mp = d.gold.filter(~pl.col("source_id").is_in(list(hide)))
        for method, w, wk, wo in (("tf-idf only", 0.0, 0.0, 0.0), ("bridge only (weight by CV)", None, 0.0, 0.0),
                                  ("suggest (bridge + neighbours, weights by CV)", None, None, 0.0),
                                  ("suggest + reading order (weights by CV)", None, None, None)):
            sg = suggest(d.src, d.tgt, mp, sources=sorted(hide), k=10, weight=w, neighbour_weight=wk, order_weight=wo,
                         seed=seed)
            c = sg.candidates
            for k in (1, 3, 10):
                got = c.filter(pl.col("rank") <= k).group_by("source_id").agg(pl.col("target_id"))
                hit = np.mean([len(set(ts) & gold[s]) > 0 for s, ts in zip(got["source_id"], got["target_id"])])
                rows.append({"dataset": name, "seed": seed, "method": method, "metric": f"hit@{k}", "value": float(hit),
                             "weight": sg.weight, "neighbour_weight": sg.neighbour_weight,
                             "order_weight": sg.order_weight, "hidden": len(hide)})
        print(name, seed, "weights", sg.weight, sg.neighbour_weight, flush=True)
    pl.DataFrame(rows).write_csv(OUT)
