"""Shared pieces for the concept-cluster OT benchmarks (hier_tune.py, hier_eval.py, hier_links.py).

Gap cases come from eval/suite/ot.py (same cases and metrics); the clause texts are recorded while
the cases are built, so the LSA clustering can see them. Link cases replay
eval.suite.score._link_scorer's rewiring for any list of seeds.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import eval.suite.ot as E  # noqa: E402
from eval.suite import data as D  # noqa: E402
from eval.suite import links as L  # noqa: E402
from eval.suite import methods as SM  # noqa: E402
from lblkit.ot.hier import HierConfig, hier_transport, lsa_embedding, spectral_embedding  # noqa: E402

# ----------------------------------------------------------------------------- gap cases (eval/suite/ot.py)


def gap_cases(seeds, log=print, conformal: bool = False) -> list:
    """eval.suite.ot cases for these seeds, with c.extra['texts'] = (src_texts, tgt_texts) on the
    real-data cases (the simulated ones have no text)."""
    rec = []
    orig = E.similarity

    def recording(name, a, b):
        S = orig(name, a, b)
        rec.append((S, (list(a), list(b))))
        return S

    E.similarity = recording
    try:
        cases = [E.sim_case(st, s) for st in E.SIM_SETTINGS for s in seeds]
        for d in D.link_datasets(("nist", "cftc_units")):
            nsrc = d.gold["source_id"].n_unique()
            n_h = max(3, min(15, nsrc // 6))
            for tier in ("T0", "T2", "T4"):
                for s in seeds:
                    cases.append(E.real_case(d, tier, s, n_h, n_h, with_conformal=conformal))
            log(f"  built {d.name}")
    finally:
        E.similarity = orig
    by_id = {id(S): t for S, t in rec}
    for c in cases:
        if id(c.S) in by_id:
            c.extra["texts"] = by_id[id(c.S)]
    return cases


_EMB: dict = {}


def embedding(key, S, texts, cfg: HierConfig):
    """Cached clustering embedding: LSA when texts exist and cfg asks for it, else spectral."""
    n, m = S.shape
    k = cfg.n_clusters(n, m)
    if cfg.cluster == "lsa" and texts is not None:
        kk = (key, "lsa", cfg.lsa_dim)
        if kk not in _EMB:
            _EMB[kk] = lsa_embedding(texts[0], texts[1], cfg.lsa_dim)
        return _EMB[kk]
    kk = (key, "spectral", max(1, int(np.ceil(np.log2(max(k, 2))))))
    if kk not in _EMB:
        _EMB[kk] = spectral_embedding(S, k)
    return _EMB[kk]


def hier_gap_method(cfg: HierConfig, shuffle: bool = False):
    """eval.suite.ot method: gap = unplaced source mass of the two-level plan."""
    def fn(c):
        key = ("gap", c.dataset, c.tier, c.seed)
        texts = c.extra.get("texts")
        cf = cfg if not shuffle else HierConfig(**{**cfg.__dict__, "shuffle": 10_000 + c.seed})
        al = hier_transport(c.S, cf, embedding=embedding(key, c.S, texts, cfg), texts=texts)
        return {"gap": al.source_gap, "plan": al.plan}
    return fn


# ----------------------------------------------------------------------------- link cases (eval.suite.score)

TIERS = [k for k in L.VERIFY_TIERS if not k.endswith("s")]
_LINK: dict = {}


def link_case(d, tier_key: str, seed: int):
    """(src, tgt, S, mc) exactly as eval.suite.score._link_scorer builds them; cached."""
    key = (d.name, tier_key, seed)
    if key not in _LINK:
        surf, mode = L.VERIFY_TIERS[tier_key]
        rng = random.Random(seed * 17 + 1)
        src, tgt = L.surface(d, surf, seed)
        sk = ("S", d.name, surf, seed)
        S = _LINK.get(sk)
        if S is None:
            S = _LINK[sk] = SM.similarity("tfidf_word", src["text"].to_list(), tgt["text"].to_list())
        sidx = {c: i for i, c in enumerate(src["clause_id"].to_list())}
        mc = L._rewire(d.gold, tgt, d.family, rng, mode, S, sidx)
        _LINK[key] = (src, tgt, np.asarray(S, float), mc)
    return _LINK[key]


def hier_link_fn(cfg: HierConfig, shuffle_seed: int | None = None):
    """link_scorer-shaped fn(src, tgt, mapping) with cached similarity/embedding when the inputs
    are a cached link case."""
    def fn(src, tgt, mapping, _S=None, _key=None):
        a_txt, b_txt = src["text"].to_list(), tgt["text"].to_list()
        S = _S if _S is not None else np.asarray(SM.similarity("tfidf_word", a_txt, b_txt), float)
        sids, tids = src["clause_id"].to_list(), tgt["clause_id"].to_list()
        si = {c: i for i, c in enumerate(sids)}
        tj = {c: j for j, c in enumerate(tids)}
        mp = mapping.select("source_id", "target_id").filter(
            pl.col("source_id").is_in(list(si)) & pl.col("target_id").is_in(list(tj)))
        cf = cfg if shuffle_seed is None else HierConfig(**{**cfg.__dict__, "shuffle": shuffle_seed + len(mp)})
        emb = embedding(_key, S, (a_txt, b_txt), cfg) if _key is not None else None
        al = hier_transport(S, cf, sids=sids, tids=tids, mapping=mp, texts=(a_txt, b_txt), embedding=emb)
        sc = al.link_score(np.array([si[s] for s in mp["source_id"]], int), np.array([tj[t] for t in mp["target_id"]], int))
        return mp.with_columns(pl.Series("score", sc))
    return fn


def link_aucs(fn, seeds, lds=None, tiers=TIERS) -> dict:
    """{(dataset, tier): AUC} of wrong vs right links, pooled over seeds (as _link_scorer)."""
    from eval.suite import stats
    lds = lds or D.link_datasets()
    out = {}
    for d in lds:
        for t in tiers:
            sc, yy = [], []
            for seed in seeds:
                src, tgt, S, mc = link_case(d, t, seed)
                surf = L.VERIFY_TIERS[t][0]
                o = fn(src, tgt, mc.select("source_id", "target_id"), _S=S, _key=("link", d.name, surf, seed))
                j = mc.join(o.select("source_id", "target_id", "score"), on=["source_id", "target_id"], how="left")
                sc += j["score"].fill_null(0.0).to_list()
                yy += (~j["correct"]).to_list()
            out[(d.name, t)] = stats.auc_ci(sc, yy)
    return out
