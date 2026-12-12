"""Structure from the mapping (lblkit.ot.mapstruct): tune on dev seeds, report on test seeds.

    python benchmarks/ot_dev/mapstruct_eval.py tune     # dev seeds 100-104 -> mapstruct_tune.csv
    python benchmarks/ot_dev/mapstruct_eval.py test     # test seeds 0-2    -> mapstruct_eval.csv
    python benchmarks/ot_dev/mapstruct_eval.py          # both

Cells are built exactly as eval.suite.score._link_scorer builds them (same surfaces, same rewired
mapping per seed, AUC of wrong vs right links with a stratified bootstrap CI), with a seed offset
so that tuning never sees the test seeds. Every verify tier except the thinned-mapping ones.

Tuning selects, by mean dev AUC over all dataset x tier cells, (1) the diffusion of the mapping
geometry on the structure-only score and then (2) alpha / redundancy adaptation / score mode of the
fused method. The test run reports the tuned method next to:

  nearest neighbour        1 - S_ij / max_j S_ij (text only)
  unbalanced OT            the registered unbalanced_ot link scorer
  mapping_context          lblkit's default weak-link score (registered mapping_context)
  co-link only             lblkit.gaps.context.colink_support alone (mapping structure, no OT):
                           the non-transport structure baseline the method has to beat
  structure only           the tuned geometry with alpha = 1, no adaptation, no text cost
  KILL rewired             geometry and coupling from a degree-preserving random rewiring of the
                           mapping (same degrees, random neighbourhoods); must fall if structure works
  KILL text geometry       intra-corpus geometry from text similarity (beta = 1), coupling unchanged
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # the matrices are small: threaded BLAS only adds overhead

import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from eval.suite import data as D  # noqa: E402
from eval.suite import links as L  # noqa: E402
from eval.suite import methods as SM  # noqa: E402
from eval.suite import stats  # noqa: E402
from lblkit.gaps.context import colink_support  # noqa: E402
from lblkit.methods import get  # noqa: E402
from lblkit.methods.ot_mapping_structure import CONFIG  # noqa: E402
from lblkit.methods.tfidf_word import tfidf_word  # noqa: E402
from lblkit.ot.mapstruct import MapStructConfig, adjacency, mapstruct_scores, rewire_mapping  # noqa: E402

DEV = range(100, 105)
TEST = range(0, 3)
HERE = Path(__file__).parent


def cases(seeds):
    """(dataset, tier, seed, src, tgt, mapping with `correct`, S) as _link_scorer builds them."""
    out = []
    for d in D.link_datasets():
        for tier_key, (surf, mode) in L.VERIFY_TIERS.items():
            if tier_key.endswith("s"):
                continue
            for seed in seeds:
                rng = random.Random(seed * 17 + 1)
                src, tgt = L.surface(d, surf, seed)
                S = SM.similarity("tfidf_word", src["text"].to_list(), tgt["text"].to_list())
                sidx = {c: i for i, c in enumerate(src["clause_id"].to_list())}
                mc = L._rewire(d.gold, tgt, d.family, rng, mode, S, sidx)
                out.append(dict(ds=d.name, tier=tier_key, mode=mode, seed=seed, src=src, tgt=tgt, mc=mc, S=S))
    return out


def _texts(c):
    if "ts" not in c:
        a, b = c["src"]["text"].to_list(), c["tgt"]["text"].to_list()
        c["ts"], c["tt"] = tfidf_word(a, a), tfidf_word(b, b)
    return c["ts"], c["tt"]


def ms(cfg: MapStructConfig, rewire: bool = False):
    def fn(c):
        sids, tids = c["src"]["clause_id"].to_list(), c["tgt"]["clause_id"].to_list()
        ts, tt = _texts(c) if cfg.beta > 0 else (None, None)
        geo = None
        if rewire:
            geo = rewire_mapping(adjacency(sids, tids, c["mc"]), np.random.default_rng(1000 + c["seed"]))
        mp, sc, _ = mapstruct_scores(c["S"], sids, tids, c["mc"], cfg, geometry_mapping=geo, text_src=ts, text_tgt=tt)
        return mp.with_columns(pl.Series("score", sc))
    return fn


def registered(name):
    f = get(name).fn
    return lambda c: f(c["src"], c["tgt"], c["mc"].select("source_id", "target_id"))


def nearest(c):
    S, mc = c["S"], c["mc"]
    si = {x: i for i, x in enumerate(c["src"]["clause_id"].to_list())}
    tj = {x: j for j, x in enumerate(c["tgt"]["clause_id"].to_list())}
    a = np.array([si[s] for s in mc["source_id"]])
    b = np.array([tj[t] for t in mc["target_id"]])
    return mc.select("source_id", "target_id").with_columns(pl.Series("score", 1 - S[a, b] / np.maximum(S.max(1)[a], 1e-12)))


def colink(c):
    mc = c["mc"].select("source_id", "target_id")
    sup, _ = colink_support(list(zip(mc["source_id"], mc["target_id"])))
    return mc.with_columns(pl.Series("score", 1 - np.nan_to_num(sup, nan=0.0)))


def evaluate(name, fn, cs, ci: bool = True):
    t0 = time.perf_counter()
    acc: dict[tuple, tuple[list, list]] = {}
    for c in cs:
        out = fn(c)
        j = c["mc"].join(out.select("source_id", "target_id", "score"), on=["source_id", "target_id"], how="left")
        r = acc.setdefault((c["ds"], c["tier"]), ([], []))
        r[0].extend(j["score"].fill_null(0.0).to_list())
        r[1].extend((~j["correct"]).to_list())
    secs = time.perf_counter() - t0
    rows = []
    for (ds, tier), (s, y) in acc.items():
        if ci:
            v, lo, hi = stats.auc_ci(s, y)
        else:
            v, lo, hi = stats._auc(np.asarray(s, float), np.asarray(y, bool)), float("nan"), float("nan")
        rows.append(dict(method=name, dataset=ds, tier=tier, auc=v, lo=lo, hi=hi, n=len(y), seconds=secs))
    print(f"{name:34s} {secs:6.1f}s  " + " ".join(f"{r['dataset'][:4]}/{r['tier']}={r['auc']:.3f}" for r in rows), flush=True)
    return rows


def tune():
    cs = cases(DEV)
    rows = []
    best_geo, best = None, -1.0
    for steps, walk in [(0, 1.0), (1, 1.0), (2, 0.5), (2, 1.0), (3, 1.0)]:
        cfg = MapStructConfig(alpha=1.0, adapt=False, score="cost", steps=steps, walk=walk)
        r = evaluate(f"geometry steps={steps} walk={walk}", ms(cfg), cs, ci=False)
        rows += r
        mean = float(np.mean([x["auc"] for x in r]))
        if mean > best:
            best, best_geo = mean, (steps, walk)
    steps, walk = best_geo
    best_cfg, best = None, -1.0
    for score in ("cost", "plan"):
        for adapt in (True, False):
            for alpha in (0.3, 0.5, 0.7, 0.85, 1.0):
                cfg = MapStructConfig(alpha=alpha, adapt=adapt, score=score, steps=steps, walk=walk)
                r = evaluate(f"fused {score} alpha={alpha} adapt={adapt}", ms(cfg), cs, ci=False)
                rows += r
                mean = float(np.mean([x["auc"] for x in r]))
                if mean > best:
                    best, best_cfg = mean, cfg
    df = pl.DataFrame(rows)
    df.write_csv(HERE / "mapstruct_tune.csv")
    print("selected on dev:", best_cfg, f"mean dev AUC {best:.3f}")
    return best_cfg


def test(cfg: MapStructConfig = CONFIG):
    cs = cases(TEST)
    variants = [
        ("ot_mapping_structure (tuned)", ms(cfg)),
        ("structure only (alpha=1)", ms(replace(cfg, alpha=1.0, adapt=False, score="cost"))),
        ("KILL rewired mapping graph", ms(cfg, rewire=True)),
        ("KILL rewired, structure only", ms(replace(cfg, alpha=1.0, adapt=False, score="cost"), rewire=True)),
        ("KILL text geometry (beta=1)", ms(replace(cfg, beta=1.0))),
        ("KILL text geometry, structure only", ms(replace(cfg, beta=1.0, alpha=1.0, adapt=False, score="cost"))),
        ("ablation: no leave-one-out", ms(replace(cfg, loo="none"))),
        ("ablation: alpha=0 (text-only plan)", ms(replace(cfg, alpha=0.0))),
        ("nearest neighbour", nearest),
        ("unbalanced OT", registered("unbalanced_ot")),
        ("mapping_context (default)", registered("mapping_context")),
        ("co-link only (gaps.context)", colink),
    ]
    rows = []
    for name, fn in variants:
        rows += evaluate(name, fn, cs)
    df = pl.DataFrame(rows).with_columns(pl.selectors.float().round(4))
    out = HERE / "mapstruct_eval.csv"
    df.write_csv(out)
    w = df.with_columns(key=pl.col("dataset").str.slice(0, 4) + "/" + pl.col("tier")).pivot(
        on="key", index="method", values="auc")
    with pl.Config(tbl_rows=40, tbl_width_chars=250, tbl_cols=30):
        print(w)
    print("wrote", out)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("tune", "all"):
        tuned = tune()
        if tuned != CONFIG:
            print("NOTE: the plug-in's CONFIG differs from this tuning run's pick; update "
                  "lblkit/methods/ot_mapping_structure.py if the dev results changed.")
    if what in ("test", "all"):
        test()
