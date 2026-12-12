"""Does a wrong-link probability stay honest on a corpus pair it was never fitted on?

Leave one family of corpus pairs out: fit every transferable method on the other families,
score it on each pair of the held-out family. Families and pairs:

  nist   nist (as published), nist~para (targets paraphrased, NIST titles stripped), nist~ocr
  cftc   cftc_units (EU articles -> CFR paragraphs), cftc_units~para, cftc_clause
  cfpb   Reg E, Reg Z, Reg B and RESPA paragraphs linked to a paraphrased copy of themselves
         (needs CFPB_REGML; the copy is reworded by the suite's rule-based paraphraser)

Each test case rewires a share of the gold links (5%, 10% or 25%; random wrong targets, plus
same-family near-misses at 10%) and asks each method for P(wrong) per link.

Methods
  constant          the training pairs' wrong rate for every link (the no-information baseline)
  raw               the gaps weak score read as a probability (no calibration)
  va_transfer       Venn-Abers fitted on the other families (what lblkit does today)
  va_transfer+em    the same, re-weighted to the new pair's prior (Saerens EM)
  va_norm_transfer  Venn-Abers on the pair-normalised score (share of the pair's own random
                    decoys that score lower), fitted on the other families
  decoy[random]     two-groups model against random decoys made in the pair (zero labels)
  decoy[near]       the same with near-miss decoys (most similar unlinked targets)
  decoy[mixed]      half and half
  va_few@n          Venn-Abers on n checked links of the pair itself
  decoy+recal@n     decoy[random] bent to n checked links
  va_indomain       Venn-Abers fitted on other draws of the same pair (many labels: the ceiling)

Error control
  confirmed set     links kept as right at alpha = 0.05: lowest P(wrong) first while their mean
                    P(wrong) <= 0.05 (any calibrated method), or adaptive BH on decoy p-values
                    (decoy[random], bh). FDP = share of wrong links in that set.
  error rate        prediction-powered 95% interval for the mapping's share of wrong links
                    from n checked links + decoy[random], against the Wilson interval from the
                    n checked links alone. Coverage = how often the interval holds the truth.

    python -m eval.suite.calib_transfer --seeds 8 --jobs 4
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from lblkit.calib import TwoGroups, classical_mean, confirm_by_mean, ppi_mean, recalibrate, saerens_prior
from lblkit.calib.api import decoy_scores
from lblkit.gaps import core as G
from lblkit.gaps.calibrate import VennAbers, auc, expected_calibration_error

from . import data as D
from .links import _rewire, surface

OUT = Path(__file__).resolve().parent / "results" / "calib_transfer"
CASES = [(0.05, "random"), (0.10, "random"), (0.25, "random"), (0.10, "family")]
COLUMN = "weak_score"
N_FEW = (20, 50)
ALPHA = 0.05


def pair_specs() -> list[tuple[str, str, str, str]]:
    """(pair name, family, dataset key, surface tier)."""
    specs = [("nist", "nist", "nist", "T0"), ("nist~para", "nist", "nist", "T2"), ("nist~ocr", "nist", "nist", "T1"),
             ("cftc_units", "cftc", "cftc_units", "T0"), ("cftc_units~para", "cftc", "cftc_units", "T2"),
             ("cftc_clause", "cftc", "cftc_clause", "T0")]
    if D.cfpb_root() is not None:
        specs += [(f"cfpb_{r}~para", "cfpb", f"cfpb_{r}", "T2") for r in ("1005", "1026", "1002", "1024")]
    return specs


def _dataset(key: str):
    if key.startswith("cfpb_"):
        return D.cfpb_pairs(key.split("_")[1], n=80)
    return D.link_datasets((key,))[0]


def features(spec, seed: int) -> list[dict]:
    """Every case of one (pair, seed): link scores, labels and decoy scores."""
    name, fam, key, tier = spec
    d = _dataset(key)
    src, tgt = surface(d, tier, seed)
    rows = []
    for frac, mode in CASES:
        rng = random.Random(seed * 7919 + int(frac * 100) + (1 if mode == "family" else 0))
        mc = _rewire(d.gold, tgt, d.family, rng, mode, frac=frac)
        links = G._as_mapping(mc.select("source_id", "target_id"))
        ctx = G._Context(src, tgt, links, "tfidf", 6, seed)
        lt = G.add_context(G.annotate_links(ctx)).join(mc, on=["source_id", "target_id"])
        dec = {k: decoy_scores(ctx, links, rounds=10, frac=0.2, kind=k, seed=seed, column=COLUMN)
               for k in ("random", "near")}
        rows.append({"pair": name, "family": fam, "seed": seed, "frac": frac, "mode": mode,
                     "x": lt[COLUMN].to_list(), "y": (~lt["correct"]).cast(pl.Int8).to_list(),
                     "d_random": dec["random"].tolist(), "d_near": dec["near"].tolist()})
    return rows


# ============================================================================= methods


class VAGrid:
    """Venn-Abers evaluated on a grid of scores and interpolated (exact IVAP per point is slow)."""

    def __init__(self, x, y, grid: int = 121):
        self.va = VennAbers().fit(x, y)
        lo, hi = float(np.min(x)), float(np.max(x))
        self.g = np.linspace(lo, hi, grid)
        self.p = self.va.predict(self.g)[0]

    def predict(self, x):
        return np.interp(np.asarray(x, dtype=float), self.g, self.p)


def _norm(x, d_random):
    ds = np.sort(np.asarray(d_random))
    return np.searchsorted(ds, np.asarray(x), side="right") / len(ds)


def _few_idx(n_links: int, n: int, rng) -> np.ndarray:
    return rng.choice(n_links, size=min(n, n_links), replace=False)


_TRANSFER: dict = {}


def _transfer(family: str, train: list[dict]):
    """Calibrators fitted on the other families (cached per held-out family)."""
    if family not in _TRANSFER:
        tr = [t for t in train if t["mode"] == "random" and t["frac"] == 0.10]
        tx = np.concatenate([t["x"] for t in tr])
        ty = np.concatenate([t["y"] for t in tr])
        tu = np.concatenate([_norm(t["x"], t["d_random"]) for t in tr])
        _TRANSFER[family] = (VAGrid(tx, ty), VAGrid(tu, ty), float(ty.mean()))
    return _TRANSFER[family]


def predict_case(c: dict, train: list[dict], indomain: list[dict], rng) -> dict[str, np.ndarray]:
    x, y = np.asarray(c["x"]), np.asarray(c["y"])
    dr, dn = np.asarray(c["d_random"]), np.asarray(c["d_near"])
    va_t, va_n, prior = _transfer(c["family"], train)
    out: dict[str, np.ndarray] = {"constant": np.full(len(x), prior), "raw": np.clip(x, 0, 1)}
    va = va_t.predict(x)
    out["va_transfer"] = va
    out["va_transfer+em"] = saerens_prior(va, prior)[0]
    out["va_norm_transfer"] = va_n.predict(_norm(x, dr))
    tg = TwoGroups().fit(x, dr)
    out["decoy[random]"] = tg.predict(x)
    out["decoy[near]"] = TwoGroups().fit(x, dn).predict(x)
    mixed = np.concatenate([rng.choice(dr, len(dr) // 2, replace=False), rng.choice(dn, len(dn) // 2, replace=False)])
    out["decoy[mixed]"] = TwoGroups().fit(x, mixed).predict(x)
    for n in N_FEW:
        idx = _few_idx(len(x), n, rng)
        yl = y[idx]
        out[f"va_few@{n}"] = VAGrid(x[idx], yl).predict(x) if 0 < yl.sum() < len(yl) else np.full(len(x), (yl.sum() + 0.5) / (len(yl) + 1))
        out[f"decoy+recal@{n}"] = recalibrate(out["decoy[random]"][idx], yl)(out["decoy[random]"])
        out[f"_idx@{n}"] = idx
    ix = np.concatenate([t["x"] for t in indomain])
    iy = np.concatenate([t["y"] for t in indomain])
    out["va_indomain"] = VAGrid(ix, iy).predict(x)
    out["_bh"] = tg.confirmed(ALPHA, rule="bh")
    out["_sep"] = np.array([tg.separation, tg.pi0])
    return out


def run(seeds: int, jobs: int) -> pl.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    feat_path = OUT / "features.parquet"
    specs = pair_specs()
    t0 = time.time()
    if feat_path.exists() and json.loads((OUT / "features.json").read_text()) == {"seeds": seeds, "pairs": [s[0] for s in specs]}:
        feats = pl.read_parquet(feat_path).to_dicts()
    else:
        tasks = [(s, k) for s in specs for k in range(seeds)]
        with ProcessPoolExecutor(jobs) as ex:
            feats = [r for rows in ex.map(features, *zip(*tasks)) for r in rows]
        pl.DataFrame(feats).write_parquet(feat_path)
        (OUT / "features.json").write_text(json.dumps({"seeds": seeds, "pairs": [s[0] for s in specs]}))
    print(f"features: {len(feats)} cases, {time.time() - t0:.0f}s")

    rows = []
    rng = np.random.default_rng(0)
    for c in feats:
        train = [t for t in feats if t["family"] != c["family"]]
        indomain = [t for t in feats if t["pair"] == c["pair"] and t["seed"] != c["seed"]
                    and t["frac"] == c["frac"] and t["mode"] == c["mode"]]
        preds = predict_case(c, train, indomain, rng)
        y = np.asarray(c["y"])
        key = {k: c[k] for k in ("pair", "family", "seed", "frac", "mode")}
        for m, p in preds.items():
            if m.startswith("_"):
                continue
            conf = confirm_by_mean(p, ALPHA)
            rows.append(dict(key, method=m, p=p.tolist(), y=y.tolist(), confirmed=conf.tolist()))
        rows.append(dict(key, method="_diag", est=float(preds["_sep"][0]), lo=float(preds["_sep"][1]), hi=float("nan"), truth=float(y.mean())))
        rows.append(dict(key, method="decoy[random] bh", p=preds["decoy[random]"].tolist(), y=y.tolist(),
                         confirmed=preds["_bh"].tolist()))
        # error-rate intervals from n checked links
        for n in N_FEW:
            idx = preds[f"_idx@{n}"]
            pd = preds["decoy[random]"]
            for est_name, (e, lo, hi) in (("ppi", ppi_mean(pd, pd[idx], y[idx])), ("wilson", classical_mean(y[idx]))):
                rows.append(dict(key, method=f"error_rate:{est_name}@{n}", est=e, lo=lo, hi=hi, truth=float(y.mean())))
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_parquet(OUT / "predictions.parquet")
    return df


# ============================================================================= metrics


def _boot(fn, p, y, n_boot=400, seed=0):
    rng = np.random.default_rng(seed)
    v = fn(p, y)
    b = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        b.append(fn(p[i], y[i]))
    return float(v), float(np.nanquantile(b, 0.025)), float(np.nanquantile(b, 0.975))


def _brier_skill(p, y):
    ref = np.mean((y.mean() - y) ** 2)  # knowing only the true wrong rate
    return 1 - np.mean((p - y) ** 2) / ref if ref > 0 else np.nan


def _auc(p, y):
    return auc(p, y.astype(bool))


def summarise(df: pl.DataFrame) -> pl.DataFrame:
    pr = df.filter(~pl.col("method").str.starts_with("error_rate") & (pl.col("method") != "_diag"))
    out = []
    for (pair, fam, frac, mode, m), g in pr.group_by(["pair", "family", "frac", "mode", "method"], maintain_order=True):
        p = np.concatenate([np.asarray(v) for v in g["p"]])
        y = np.concatenate([np.asarray(v) for v in g["y"]]).astype(float)
        cf = np.concatenate([np.asarray(v) for v in g["confirmed"]])
        base = dict(pair=pair, family=fam, frac=frac, mode=mode, method=m, n=len(y))
        for metric, fn in (("ece", expected_calibration_error), ("brier_skill", _brier_skill), ("auc", _auc)):
            v, lo, hi = _boot(fn, p, y)
            out.append(dict(base, metric=metric, value=v, lo=lo, hi=hi))
        per = [(float(np.mean(np.asarray(a))), float(np.mean(np.asarray(b)))) for a, b in zip(g["p"], g["y"])]
        err = np.array([a - b for a, b in per])
        out.append(dict(base, metric="rate_error", value=float(err.mean()), lo=float(np.quantile(err, 0.025)), hi=float(np.quantile(err, 0.975))))
        k = cf.sum()
        fdp = float(((y == 1) & cf).sum() / k) if k else float("nan")
        fdps = [float(((np.asarray(b) == 1) & np.asarray(c)).sum() / max(1, int(np.asarray(c).sum()))) for b, c in zip(g["y"], g["confirmed"])]
        out.append(dict(base, metric="fdp", value=fdp, lo=float(np.quantile(fdps, 0.025)), hi=float(np.quantile(fdps, 0.975))))
        out.append(dict(base, metric="fdp_exceed", value=float(np.mean(np.array(fdps) > ALPHA)), lo=float("nan"), hi=float("nan")))
        out.append(dict(base, metric="confirmed_share", value=float(cf.mean()), lo=float("nan"), hi=float("nan")))
    er = df.filter(pl.col("method").str.starts_with("error_rate"))
    for (pair, fam, frac, mode, m), g in er.group_by(["pair", "family", "frac", "mode", "method"], maintain_order=True):
        cov = ((g["lo"] <= g["truth"]) & (g["truth"] <= g["hi"])).cast(pl.Float64)
        base = dict(pair=pair, family=fam, frac=frac, mode=mode, method=m, n=g.height)
        out.append(dict(base, metric="coverage", value=float(cov.mean()), lo=float("nan"), hi=float("nan")))
        out.append(dict(base, metric="width", value=float((g["hi"] - g["lo"]).mean()), lo=float("nan"), hi=float("nan")))
    return pl.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--summary-only", action="store_true", help="re-summarise saved predictions")
    a = ap.parse_args(argv)
    df = pl.read_parquet(OUT / "predictions.parquet") if a.summary_only else run(a.seeds, a.jobs)
    s = summarise(df)
    s.write_csv(OUT / "summary.csv")
    print(s.filter((pl.col("metric") == "ece") & (pl.col("frac") == 0.10) & (pl.col("mode") == "random"))
          .pivot(on="method", index="pair", values="value").select(pl.all().round(3) if False else pl.all()))


if __name__ == "__main__":
    main()
