"""Held-out check of calibrate()'s "confirmed right" label against random and look-alike decoys.

    python benchmarks/calib_confirm/run.py results.csv nist,cftc_units,cuad,kev_attack,ics_mitigation,attack_nist 3 benchmarks/cross_domain/data

Per pair and tier (T0: random wrong targets, T4: the most similar wrong target), 10% of the
mapping's links are rewired as in the scoreboard's verify component (eval.suite.links._rewire),
seeds 100+. calibrate(kind="random") gives the probabilities either way; confirm_against picks the
decoys the "confirmed right" test compares with.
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
from eval.suite import data as D, links as L
from eval.suite.methods import similarity
from lblkit.calib import calibrate

FAMILY = {"attack_nist": lambda c: c.split(":")[1].split("-")[0], "kev_attack": lambda c: c.split(":")[1].split(".")[0],
          "ics_mitigation": lambda c: c}


def load(nm):
    if nm in ("nist", "cftc_units"):
        return getattr(D, nm)()
    d = XDIR / nm
    src = pl.read_csv(d / "source.csv").select("clause_id", "text")
    tgt = pl.read_csv(d / "target.csv")
    gold = pl.read_csv(d / "gold.csv").select("source_id", "target_id")
    src = src.filter(pl.col("clause_id").is_in(gold["source_id"].unique().to_list()))
    if nm == "cuad":
        grp = {c: (g if g not in ("-", "", None) else c) for c, g in zip(tgt["clause_id"], tgt["group"])}
        fam = lambda c: str(grp.get(c, c))  # noqa: E731
    else:
        fam = FAMILY[nm]
    return D.LinkData(nm, "", src, tgt.select("clause_id", "text"), gold, fam)


rows = []
for nm in PAIRS:
    d = load(nm)
    for tk in ("T0", "T4"):
        surf, mode = L.VERIFY_TIERS[tk]
        for against in ("random", "near"):
            A = []
            for seed in range(100, 100 + NS):
                rng = random.Random(seed * 17 + 1)
                src, tgt = (L.surface(d, surf, seed) if nm in ("nist", "cftc_units") else (d.src, d.tgt))
                S = similarity("tfidf_word", src["text"].to_list(), tgt["text"].to_list())
                sidx = {c: i for i, c in enumerate(src["clause_id"].to_list())}
                mc = L._rewire(d.gold, tgt, d.family, rng, mode, S, sidx)
                r = calibrate(src, tgt, mc.select("source_id", "target_id"), kind="random", seed=seed, confirm_against=against)
                wrong = {(a, b): not c for a, b, c in zip(mc["source_id"], mc["target_id"], mc["correct"])}
                fs = [f for f in r.findings if f.kind == "link_verdict"]
                y = np.array([wrong[(f.source[0], f.target[0])] for f in fs])
                cr = np.array([f.label == "confirmed right" for f in fs])
                A.append(((cr & y).sum(), y.sum(), (cr & ~y).sum(), (~y).sum()))
            a = np.array(A, float).sum(0)
            rows.append({"pair": nm, "tier": tk, "confirm_against": against, "wrong_called_right": a[0] / a[1],
                         "right_confirmed": a[2] / a[3], "false_confirm_share": a[0] / max(1, a[0] + a[2]), "seeds": NS})
            print(rows[-1], flush=True)
pl.DataFrame(rows).write_csv(OUT)
