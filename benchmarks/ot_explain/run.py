"""Does the OT explanation name the clue that caused the problem, and how far do its
hold-prices-fixed counterfactuals sit from a fresh solve?

    python benchmarks/ot_explain/run.py OUT_DIR PAIRS SEEDS [XDOMAIN_DATA_DIR]
    python benchmarks/ot_explain/run.py benchmarks/ot_explain nist,cftc_units,attack_nist,kev_attack,cuad,ics_mitigation 3

Planted cause. Wrong links are planted two ways (eval.suite.links): T0 swaps a target for a random
one, so the wording should be what gives it away; T4 swaps it for the most similar target the
source does not link, so the wording cannot, and whatever catches it has to be the mapping's
structure (or competition). For every planted link the plan flags (score >= 0.5) we record which
clue pushes hardest toward its rival.

Counterfactual. score_without_structure holds the dual prices fixed; the fresh solve reruns the
plan with the structure weight at 0. Spearman correlation between the two score changes, and how
often they agree on the sign, over all links.

Held out: seeds 100+; nothing in lblkit.ot.explain was tuned (it has no parameters).
"""
import sys, random
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT, PAIRS, NS = Path(sys.argv[1]), sys.argv[2].split(","), int(sys.argv[3])
XDIR = Path(sys.argv[4]) if len(sys.argv) > 4 else ROOT / "benchmarks" / "cross_domain" / "data"
import numpy as np, polars as pl
from eval.suite import data as D, links as L
from eval.suite.methods import similarity
from lblkit.methods.ot_mapping_structure import CONFIG
from lblkit.ot.explain import PARTS, _frame
from lblkit.ot.mapstruct import mapstruct_scores
from dataclasses import replace

FAMILY = {
    "attack_nist": lambda c: c.split(":")[1].split("-")[0],
    "kev_attack": lambda c: c.split(":")[1].split(".")[0],
    "ics_mitigation": lambda c: c,
}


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


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1]) if np.std(rx) > 0 and np.std(ry) > 0 else float("nan")


cause_rows, cf_rows = [], []
for nm in PAIRS:
    d = load(nm)
    for tk in ("T0", "T4"):
        surf, mode = L.VERIFY_TIERS[tk]
        for seed in range(100, 100 + NS):
            rng = random.Random(seed * 17 + 1)
            src, tgt = (L.surface(d, surf, seed) if nm in ("nist", "cftc_units") else (d.src, d.tgt))
            S = np.asarray(similarity("tfidf_word", src["text"].to_list(), tgt["text"].to_list()), float)
            sids, tids = src["clause_id"].to_list(), tgt["clause_id"].to_list()
            mc = L._rewire(d.gold, tgt, d.family, rng, mode, S, {c: i for i, c in enumerate(sids)})
            mp, sc, info = mapstruct_scores(S, sids, tids, mc.select("source_id", "target_id"), CONFIG, keep_parts=True)
            e = _frame(mp, sc, info["parts"], tids).join(mc, on=["source_id", "target_id"], how="left")
            wrong = (~e["correct"]).to_numpy()
            flagged = wrong & (e["score"].to_numpy() >= 0.5) & (e["rival_share"] > e["share"]).to_numpy()
            D_ = np.stack([e[f"d_{p}"].to_numpy() for p in PARTS], 1)
            top = D_.argmin(1)
            for i, p in enumerate(PARTS):
                cause_rows.append({"dataset": nm, "tier": tk, "seed": seed, "clue": p, "planted_flagged": int(flagged.sum()),
                                   "top_clue": int((flagged & (top == i)).sum()), "alpha": info["alpha_effective"]})
            if tk == "T0":
                _, sc0, _ = mapstruct_scores(S, sids, tids, mc.select("source_id", "target_id"), replace(CONFIG, alpha=0.0))
                cp = e["score"].to_numpy() - e["score_without_structure"].to_numpy()
                full = sc - sc0
                ok = np.abs(full) > 1e-6
                cf_rows.append({"dataset": nm, "seed": seed, "links": len(sc), "alpha": info["alpha_effective"],
                                "spearman": spearman(cp, full), "sign_agree": float((np.sign(cp[ok]) == np.sign(full[ok])).mean()) if ok.any() else float("nan"),
                                "mean_abs_cp": float(np.abs(cp).mean()), "mean_abs_full": float(np.abs(full).mean())})
            print(nm, tk, seed, int(flagged.sum()), flush=True)

c = pl.DataFrame(cause_rows).group_by("dataset", "tier", "clue").agg(
    pl.col("top_clue").sum(), pl.col("planted_flagged").sum(), pl.col("alpha").mean())
c = c.with_columns((pl.col("top_clue") / pl.col("planted_flagged")).alias("share")).sort("dataset", "tier", "clue")
c.write_csv(OUT / "planted_cause.csv")
f = pl.DataFrame(cf_rows).group_by("dataset").agg(pl.all().exclude("dataset", "seed").mean()).sort("dataset")
f.write_csv(OUT / "counterfactual.csv")
print(c)
print(f)
