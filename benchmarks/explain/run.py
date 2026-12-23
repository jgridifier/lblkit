"""Held-out scores for the wrong-link score: fixed weights + reading order, and the learned combiner.

    python benchmarks/explain/run.py OUT.csv PAIRS TIERS SEEDS [XDOMAIN_DATA_DIR]
    python benchmarks/explain/run.py results_new.csv nist,cftc_units T0,T3,T4,T4b,T4s,T0s 3
    python benchmarks/explain/run.py results_xd.csv ics_mitigation,kev_attack T0,T3,T4,T4b 2 benchmarks/cross_domain/data
    BENCH_SHAPES=monotone python benchmarks/explain/run.py ...   # the learned combiner with bendable shapes

Held out: seeds 100+ (the order weight and the combiner's design were chosen on seeds 0-4), and on
the EU-US units only the articles outside eval.suite.lookalike.dev_articles are scored. The
cross-domain pairs (benchmarks/cross_domain, built by its build.py) were never used to choose
anything, except that the combiner's neighbouring-clause decoys were added after seeing DFARS -> FAR
same-section results (see docs/content/techniques/explain.md).

Run on a checkout that predates `combine` (main at 3d35efc), it records the old default as
"main (before)"; results.csv in this folder holds both runs.
"""
import sys, random, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT, PAIRS, TIERS, NS = sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(","), int(sys.argv[4])
XDIR = Path(sys.argv[5]) if len(sys.argv) > 5 else ROOT / "benchmarks" / "cross_domain" / "data"
import numpy as np, polars as pl
from eval.suite import data as D, links as L
from eval.suite.lookalike import dev_articles
from eval.suite.methods import similarity
from lblkit.gaps import audit
from lblkit.gaps.calibrate import auc
NEW = "combine" in audit.__code__.co_varnames
import os
SHAPES = os.environ.get("BENCH_SHAPES")  # "monotone": the learned combiner's bendable shapes (audit(shapes=...))


# same families as benchmarks/cross_domain (eval/suite/data.py on its branch)
FAMILY = {
    "attack_nist": lambda c: c.split(":")[1].split("-")[0],
    "kev_attack": lambda c: c.split(":")[1].split(".")[0],
    "ics_mitigation": lambda c: c,
    "dfars_far": lambda c: c.split(":")[1].split("-")[0][:-2] or c,
    "dfars_far_hard": lambda c: c.split(":")[1].split("-")[0][:-2] or c,
}


class XD:
    """Cross-domain pairs, read straight from build.py's output (source/target/gold CSVs).
    Wrong targets for the same-section tier are drawn from the same id prefix."""

    @staticmethod
    def cross_domain(name):
        d = XDIR / name
        src = pl.read_csv(d / "source.csv").select("clause_id", "text")
        tgt = pl.read_csv(d / "target.csv")
        gold = pl.read_csv(d / "gold.csv").select("source_id", "target_id")
        src = src.filter(pl.col("clause_id").is_in(gold["source_id"].unique().to_list()))
        if name == "cuad":
            grp = {c: (g if g not in ("-", "", None) else c) for c, g in zip(tgt["clause_id"], tgt["group"])}
            fam = lambda c: str(grp.get(c, c))  # noqa: E731
        else:
            fam = FAMILY[name]
        return D.LinkData(name, "", src, tgt.select("clause_id", "text"), gold, fam)
rows = []
def boot(sc, y, rng, B=300):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    v = [auc(sc[np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]], np.r_[np.ones(len(pos)), np.zeros(len(neg))]) for _ in range(B)]
    return np.percentile(v, [2.5, 97.5])
for nm in PAIRS:
    d = {"nist": D.nist, "cftc_units": D.cftc_units}.get(nm, lambda: XD.cross_domain(nm))()
    dev = dev_articles(d) if nm == "cftc_units" else None
    for tk in TIERS:
        surf, mode = L.VERIFY_TIERS[tk]
        R, Y, F = {}, [], {}
        t0 = time.time()
        for seed in range(100, 100 + NS):
            rng = random.Random(seed * 17 + 1)
            src, tgt = (L.surface(d, surf, seed) if nm in ("nist", "cftc_units") else (d.src, d.tgt))
            S = similarity("tfidf_word", src["text"].to_list(), tgt["text"].to_list())
            sidx = {c: i for i, c in enumerate(src["clause_id"].to_list())}
            gold = L.thin(d.gold, random.Random(seed + 99)) if tk.endswith("s") else d.gold
            mc = L._rewire(gold, tgt, d.family, rng, mode, S, sidx)
            variants = {"main (before)": {}} if not NEW else {"fixed + order": {"combine": "fixed"}, "learned": {"combine": "learned"},
                                                              "auto": {"combine": "auto"}}
            ys = None
            for vname, kw in variants.items():
                t1 = time.time()
                if SHAPES and kw.get("combine") in ("learned", "auto"):
                    kw = {**kw, "shapes": SHAPES}
                res = audit(src, tgt, mc.select("source_id", "target_id"), checks=("weak",), seed=seed, **kw)
                lt = res.link_table.join(mc, on=["source_id", "target_id"], how="left")
                k = np.ones(lt.height, bool) if dev is None else np.array([s not in dev for s in lt["source_id"]])
                y = (~lt["correct"]).to_numpy()[k]
                fl = {(f.source[0], f.target[0]) for f in res.findings if f.kind == "weak_link"}
                isf = np.array([(a, b) in fl for a, b in zip(lt["source_id"], lt["target_id"])])[k]
                R.setdefault(vname, []).append(lt["weak_score"].to_numpy()[k])
                F.setdefault(vname, []).append(((isf & y).sum(), y.sum(), (isf & ~y).sum(), (~y).sum(), time.time() - t1,
                                                float(res.params.get("combine_used", "fixed") == "learned")))
                ys = y
            Y.append(ys)
        y = np.concatenate(Y).astype(int)
        brng = np.random.default_rng(0)
        for vname in R:
            sc = np.concatenate(R[vname]); lo, hi = boot(sc, y, brng)
            f = np.array(F[vname]).sum(0)
            rows.append({"dataset": nm, "tier": tk, "method": vname, "auc": auc(sc, y), "lo": lo, "hi": hi,
                         "recall_at_flag": f[0] / max(1, f[1]), "false_alarm": f[2] / max(1, f[3]), "n": len(y), "wrong": int(y.sum()),
                         "seconds_per_audit": f[4] / NS, "share_learned": f[5] / NS})
            print(rows[-1], flush=True)
        pl.DataFrame(rows).write_csv(OUT)
