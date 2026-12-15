"""Sheaf consistency (lblkit.sheaf): small settings check on dev seeds, then the held-out report.

    python benchmarks/sheaf_dev/eval.py dev      # dev seeds 100-104 -> sheaf_dev.csv (settings check)
    python benchmarks/sheaf_dev/eval.py test     # test seeds 0-2    -> sheaf_eval.csv (the report)
    python benchmarks/sheaf_dev/eval.py mapping  # mapping-level index vs share of wrong links -> sheaf_mapping.csv
    python benchmarks/sheaf_dev/eval.py suggest  # place held-out source clauses -> sheaf_suggest.csv

Cells are built exactly as eval.suite.score._link_scorer builds them (benchmarks/ot_dev/mapstruct_eval.py
cases(): same surfaces, same rewired mapping per seed, AUC of wrong vs right links with a stratified
bootstrap CI). Dev seeds never overlap the test seeds.

The dev check compares the default SheafConfig with a handful of single changes (eps, lam, no
harmonic solve, max instead of log-sum-exp). It is a sanity check, not a grid search: the default
was written before it ran and is kept unless a change wins on both datasets.

The test run reports the default next to:

  nearest neighbour         1 - S_ij / max_j S_ij (text only)
  mapping_context           lblkit's default weak-link score
  ot_mapping_structure      fused GW on the mapping graph (the previous best on NIST look-alikes)
  co-link only              lblkit.gaps.context.colink_support alone
  text channel only         the sheaf model with the text channel alone (fitted temperature,
                            the source's other targets left out of the candidates): separates the
                            gain from the scoring rule from the gain from structure
  ablations                 each structural channel dropped in turn; section channel without the
                            harmonic solve
  KILL tree ids shuffled    clause ids permuted before the section trees are read: the tree carries
                            nothing, the method must fall back to text, not below it
  KILL mapping rewired      the other sources' links permuted (same degrees): co-citation and the
                            neighbours carry nothing
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import random
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks" / "ot_dev"))

import mapstruct_eval as ME  # noqa: E402

from eval.suite import data as D  # noqa: E402
from eval.suite import links as L  # noqa: E402
from eval.suite import methods as SM  # noqa: E402
from eval.suite import stats  # noqa: E402
from lblkit.methods.sheaf_consistency import CONFIG  # noqa: E402
from lblkit.sheaf import SheafConfig, consistency, score_links, suggest_targets  # noqa: E402
from lblkit.sheaf import core as SC  # noqa: E402

HERE = Path(__file__).parent
DEV = range(100, 105)
TEST = range(0, 3)


def sheaf(cfg: SheafConfig = CONFIG, kill: str = ""):
    def fn(c):
        src, tgt, mc = c["src"], c["tgt"], c["mc"].select("source_id", "target_id")
        if kill == "tree":  # permute ids before the trees are read; links follow the permutation
            rng = random.Random(1000 + c["seed"])
            ps, pt = src["clause_id"].to_list(), tgt["clause_id"].to_list()
            qs, qt = ps[:], pt[:]
            rng.shuffle(qs), rng.shuffle(qt)
            ms, mt = dict(zip(ps, qs)), dict(zip(pt, qt))
            src2 = src.with_columns(pl.Series("clause_id", [ms[x] for x in ps]))
            tgt2 = tgt.with_columns(pl.Series("clause_id", [mt[x] for x in pt]))
            mc2 = mc.with_columns(pl.col("source_id").replace(ms), pl.col("target_id").replace(mt))
            out = score_links(src2, tgt2, mc2, cfg, similarity=c["S"])
            inv_s, inv_t = {v: k for k, v in ms.items()}, {v: k for k, v in mt.items()}
            return out.with_columns(pl.col("source_id").replace(inv_s), pl.col("target_id").replace(inv_t))
        if kill == "map":
            return _rewired(c, cfg)
        return score_links(src, tgt, mc, cfg, similarity=c["S"])
    return fn


def _rewired(c, cfg):
    """Score the real links, but with every *other* source's links replaced by a degree-preserving
    permutation of the targets: co-citation and neighbour landing spots become noise."""
    sids, tids, mp, a, b = SC._index(c["src"], c["tgt"], c["mc"])
    rng = np.random.default_rng(1000 + c["seed"])
    bg = rng.permutation(b)
    S = np.asarray(c["S"], float)
    n = len(a)
    score = np.zeros(n)
    feats, cands = [], []
    for s in np.unique(a):
        mine = np.where(a == s)[0]
        rest = np.where(a != s)[0]
        aa = np.concatenate([a[mine], a[rest]])
        bb = np.concatenate([b[mine], bg[rest]])
        F, cand, _ = SC.link_features(S, sids, tids, aa, bb, cfg)
        for k, e in enumerate(mine):
            feats.append((e, F[k], cand[k]))
    order = sorted(feats, key=lambda x: x[0])
    F = np.stack([f for _, f, _ in order])
    cand = np.stack([c_ for _, _, c_ in order])
    w = SC.fit_channel_weights(F, cand, b, cfg.ridge)
    score, _, _ = SC._discord(w, F, cand, b, cfg.score)
    return mp.with_columns(pl.Series("score", score))


def table(rows, path):
    df = pl.DataFrame(rows).with_columns(pl.selectors.float().round(4))
    df.write_csv(path)
    w = df.with_columns(key=pl.col("dataset").str.slice(0, 4) + "/" + pl.col("tier")).pivot(
        on="key", index="method", values="auc", aggregate_function="first")
    w = w.with_columns(mean=pl.mean_horizontal(pl.exclude("method")).round(3))
    with pl.Config(tbl_rows=40, tbl_width_chars=250, tbl_cols=30):
        print(w)
    print("wrote", path)


def dev():
    cs = ME.cases(DEV)
    variants = [("default", sheaf())]
    variants += [(f"eps={e}", sheaf(replace(CONFIG, eps=e))) for e in (0.01, 0.2)]
    variants += [(f"lam={x}", sheaf(replace(CONFIG, lam=x))) for x in (0.3, 3.0)]
    variants += [("no harmonic solve", sheaf(replace(CONFIG, harmonic=False))),
                 ("score=max", sheaf(replace(CONFIG, score="max")))]
    rows = []
    for name, fn in variants:
        rows += ME.evaluate(name, fn, cs, ci=False)
    table(rows, HERE / "sheaf_dev.csv")


def test():
    cs = ME.cases(TEST)
    variants = [
        ("sheaf_consistency", sheaf()),
        ("text channel only", sheaf(replace(CONFIG, channels=("text",)))),
        ("ablation: no tree channel", sheaf(replace(CONFIG, channels=("text", "cocite", "section")))),
        ("ablation: no cocite channel", sheaf(replace(CONFIG, channels=("text", "tree", "section")))),
        ("ablation: no section channel", sheaf(replace(CONFIG, channels=("text", "tree", "cocite")))),
        ("ablation: section without harmonic solve", sheaf(replace(CONFIG, harmonic=False))),
        ("KILL tree ids shuffled", sheaf(kill="tree")),
        ("KILL mapping rewired", sheaf(kill="map")),
        ("nearest neighbour", ME.nearest),
        ("mapping_context (default)", ME.registered("mapping_context")),
        ("ot_mapping_structure", ME.registered("ot_mapping_structure")),
        ("co-link only (gaps.context)", ME.colink),
    ]
    rows = []
    for name, fn in variants:
        rows += ME.evaluate(name, fn, cs)
    table(rows, HERE / "sheaf_eval.csv")


# ----------------------------------------------------------------------------- mapping level


def mapping_level(seeds=TEST, rates=(0.0, 0.05, 0.1, 0.2, 0.3)):
    """Does the mapping-level index rise with the share of wrong links? Spearman over
    (rate x seed) mappings per dataset and wrong-link kind, next to the mean nearest-neighbour score."""
    from lblkit.methods import get

    mctx = get("mapping_context").fn
    rows = []
    for d in D.link_datasets():
        for mode in ("random", "lookalike"):
            for seed in seeds:
                src, tgt = L.surface(d, "T0", seed)
                S = SM.similarity("tfidf_word", src["text"].to_list(), tgt["text"].to_list())
                sidx = {c: i for i, c in enumerate(src["clause_id"].to_list())}
                tidx = {c: j for j, c in enumerate(tgt["clause_id"].to_list())}
                for r in rates:
                    if r == 0:
                        mc = d.gold.select("source_id", "target_id").with_columns(correct=pl.lit(True))
                    else:
                        mc = L._rewire(d.gold, tgt, d.family, random.Random(seed * 31 + int(r * 100)), mode, S, sidx,
                                       frac=r)
                    m = mc.select("source_id", "target_id")
                    res = consistency(src, tgt, m, similarity=S)
                    ai = np.array([sidx[s] for s in m["source_id"]])
                    bi = np.array([tidx[t] for t in m["target_id"]])
                    nn = float(np.mean(1 - S[ai, bi] / np.maximum(S.max(1)[ai], 1e-12)))
                    mx = float(mctx(src, tgt, m)["score"].mean())
                    rows.append(dict(dataset=d.name, mode=mode, seed=seed, rate=r, sheaf_index=res["index"],
                                     sheaf_excess=res["excess"], nn_mean=nn, mapping_context_mean=mx,
                                     **{f"w_{k}": v for k, v in res["weights"].items()}))
    df = pl.DataFrame(rows)
    df.write_csv(HERE / "sheaf_mapping.csv")
    summ = df.group_by("dataset", "mode").agg(
        *[pl.corr(c, "rate", method="spearman").round(3).alias(c) for c in
          ("sheaf_index", "nn_mean", "mapping_context_mean")]).sort("dataset", "mode")
    print(summ)
    print(df.group_by("dataset").agg(pl.selectors.starts_with("w_").mean().round(2)))
    print("wrote", HERE / "sheaf_mapping.csv")


# ----------------------------------------------------------------------------- placement


def suggest(seeds=TEST, frac=0.2, surf="T2", cfgs=None):
    """Hide every link of a random 20% of source clauses and ask where they land: hit@1 / hit@3
    against the hidden gold targets, sheaf vs the text channel alone vs nearest neighbour."""
    rows = []
    for d in D.link_datasets():
        for seed in seeds:
            src, tgt = L.surface(d, surf, seed)
            S = SM.similarity("tfidf_word", src["text"].to_list(), tgt["text"].to_list())
            srcs = sorted(set(d.gold["source_id"]))
            rng = random.Random(seed + 7)
            held = set(rng.sample(srcs, max(2, int(round(frac * len(srcs))))))
            keep = d.gold.filter(~pl.col("source_id").is_in(list(held))).select("source_id", "target_id")
            gold = L._gold_sets(d.gold)
            tids = tgt["clause_id"].to_list()
            sids = src["clause_id"].to_list()
            for name, cfg in (cfgs or (("sheaf", CONFIG), ("text channel only", replace(CONFIG, channels=("text",))))):
                sug = suggest_targets(src, tgt, keep, k=3, sources=sorted(held), cfg=cfg, similarity=S)
                for s in held:
                    top = sug.filter(pl.col("source_id") == s).sort("rank")["target_id"].to_list()
                    rows.append(dict(dataset=d.name, seed=seed, method=name, source=s,
                                     hit1=float(bool(top[:1]) and top[0] in gold[s]),
                                     hit3=float(any(t in gold[s] for t in top[:3]))))
            for s in held:
                i = sids.index(s)
                top = [tids[j] for j in np.argsort(-S[i])[:3]]
                rows.append(dict(dataset=d.name, seed=seed, method="nearest neighbour", source=s,
                                 hit1=float(top[0] in gold[s]), hit3=float(any(t in gold[s] for t in top))))
    df = pl.DataFrame(rows)
    out = []
    for (ds, m), g in df.group_by("dataset", "method"):
        for k in ("hit1", "hit3"):
            v, lo, hi = stats.mean_ci(g[k].to_numpy())
            out.append(dict(dataset=ds, method=m, metric=k, value=round(v, 4), lo=round(lo, 4), hi=round(hi, 4),
                            n=g.height))
    res = pl.DataFrame(out).sort("dataset", "metric", "method")
    res.write_csv(HERE / ("sheaf_suggest.csv" if cfgs is None else "sheaf_suggest_dev.csv"))
    with pl.Config(tbl_rows=40):
        print(res)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "test"
    if what == "suggest-dev":
        suggest(DEV, cfgs=[("sheaf", CONFIG), ("text channel only", replace(CONFIG, channels=("text",))),
                           ("sheaf order=1", replace(CONFIG, order=1.0))])
    else:
        {"dev": dev, "test": test, "mapping": mapping_level, "suggest": suggest}[what]()
