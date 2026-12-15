"""Gromov-Wasserstein across representations (lblkit.ot.gw) on the suite's documents.

    python -m eval.suite.gw              # seeds 0-4, writes results/gw.csv and the card
    python -m eval.suite.gw --quick      # one seed
    python -m eval.suite.gw --dev        # the tuning seeds (100, 101; NIST retrieve only)
    python -m eval.suite.gw --dev2       # round 2: structure weight and partial mass, NIST seeds 100-101
    python -m eval.suite.gw --names nist --seeds 1 --out shard.parquet   # one shard of a parallel run
    python -m eval.suite.gw --merge shards/                               # summarise shards

The setting: the two sides were embedded by different models, so their vectors share no
coordinates. Here the source side is word TF-IDF reduced by SVD (LSA, 64 dims) and the target side
is character 4-gram TF-IDF reduced by its own SVD (96 dims), each fitted on its own side only. A
share of the mapping is known (anchors: 10%, 25% or 50% of the sources with their links).

  retrieve   for every other source, rank all targets. hit@1, hit@3, recall@10 (chance from the
             hypergeometric). Tiers T0 (as is) and T2 (target reworded: paraphrase + a third
             rulebook's vocabulary).
  verify     10% of the gold links rewired to a wrong target (T0 random, T4 the most similar wrong
             target under tfidf_word). Sources in 5 folds: each fold's links are scored with the
             other folds' links (wrong ones included) as anchors. AUC, wrong vs right; chance 0.5.
  uncovered  links.uncovered_setup: some sources lose their links (missing link), others their
             targets (real gap). Can the score tell them apart? AUC; chance 0.5.

Methods, all with no shared coordinates:
  gromov_wasserstein          fused semi-relaxed GW (lblkit.ot.gw.align_spaces, default GWConfig)
  relative representations    each clause as its cosines to its own side's anchors (Moschella et al.
                              2023); the anchor cost GW starts from
  ridge map                   least-squares map from source space to target space fitted on the anchors
  pure GW, no anchors         shape only
Round 2 variants (options of the same plug-in, see VARIANTS): pinned anchors, section-tree plus
cross-reference distances blended into each side's geometry, partial transport, and per-clause
distortion as a gap score (uncovered component). The shuffled-geometry kill test relabels the whole
target geometry, structure included. "reference: structure anchor profile, no GW" is an ablation:
structure and anchors with no transport at all.
References, with shared coordinates (not competitors, an upper line): tfidf_word nearest
neighbour on the raw texts, and for verify ot_mapping_structure and 1 - similarity.

Kill tests: (1) the target geometry is shuffled (its distance matrix relabelled at random) while the
anchor cost is kept: the shape term must stop helping, so GW should fall to or below relative
representations; (2) the source space is random noise: everything should sit at chance.

The GWConfig defaults (alpha, eps, tau, knn, annealing) were chosen on NIST retrieve, seeds 100-101;
CFTC units and clauses were never looked at while tuning and are the held-out pairs.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.suite import data as D  # noqa: E402
from eval.suite import links as L  # noqa: E402
from eval.suite import stats  # noqa: E402
from eval.suite.methods import similarity  # noqa: E402
from lblkit.gaps.calibrate import auc  # noqa: E402
from lblkit.gaps.text import Vectorizer  # noqa: E402
from lblkit.methods.tfidf_char import _char_grams, _hash_matrix  # noqa: E402
from lblkit.ot import gw as GW  # noqa: E402

OUT = HERE / "results"
SCORES = ROOT / "eval" / "scores"
FRACS = (0.1, 0.25, 0.5)
HELD_OUT = {"cftc_units", "cftc_clause"}


# ----------------------------------------------------------------------------- spaces


def _lsa(X: np.ndarray, d: int) -> np.ndarray:
    X = X - X.mean(0)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    d = min(d, len(S))
    return U[:, :d] * S[:d]


def word_space(texts: list[str], d: int = 64) -> np.ndarray:
    v = Vectorizer().fit(texts)
    return _lsa(np.asarray(v.transform(texts), float), d)


def char_space(texts: list[str], d: int = 96) -> np.ndarray:
    X = _hash_matrix(texts, 1 << 13, _char_grams).astype(float)
    df = (X > 0).sum(0)
    X = np.log1p(X) * (np.log((1 + len(X)) / (1 + df)) + 1.0)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return _lsa(X, d)


def ridge_map(X, Y, anchors, lam: float = 1.0) -> np.ndarray:
    A = X[[a for a, _ in anchors]]
    B = Y[[b for _, b in anchors]]
    W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ B)
    return GW._unit(X @ W) @ GW._unit(Y).T


# Round 2 variants (options on the same plug-in). STRUCT_W and MASS were picked on NIST seeds 100-101
# (python -m eval.suite.gw --dev2), before any CFTC run; see the docs page for the dev table.
STRUCT_W = 0.25
MASS = 0.7
VARIANTS = {
    "gromov_wasserstein": {},
    "gromov_wasserstein + pin": dict(pin=True),
    "gromov_wasserstein + structure": dict(structure="tree+xref"),
    "gromov_wasserstein + structure + pin": dict(structure="tree+xref", pin=True),
    "gromov_wasserstein + structure + pin + partial": dict(structure="tree+xref", pin=True, mass=MASS),
}
COMBO = "gromov_wasserstein + structure + pin"   # the variant whose distortion is tried as a gap feature


def variants(cfg, w=None, mass=None):
    w = STRUCT_W if w is None else w
    mass = MASS if mass is None else mass
    out = {}
    for k, kw in VARIANTS.items():
        kw = dict(kw)
        if "structure" in kw:
            kw["structure_weight"] = w
        if "mass" in kw:
            kw["mass"] = mass
        out[k] = replace(cfg, **kw)
    return out


def geometry(X, Y, cfg, src, tgt):
    """Distances computed once per case: embedding (C1e, C2e) and structural (S1, S2)."""
    s_ids, t_ids = src["clause_id"].to_list(), tgt["clause_id"].to_list()
    return dict(C1e=GW.intra_distance(X, cfg.knn, cfg.geometry), C2e=GW.intra_distance(Y, cfg.knn, cfg.geometry),
                S1=GW.structural_distance(s_ids, src["text"].to_list()),
                S2=GW.structural_distance(t_ids, tgt["text"].to_list()))


def structure_profile(S1, S2, anchors):
    """Ablation, no GW: score target j for source i by how well i's structural distances to the anchored
    sources match j's distances to their anchored targets (one linearisation step of pinned GW)."""
    ai = np.array([i for i, _ in anchors])
    bj = np.array([j for _, j in anchors])
    A, B = S1[:, ai], S2[:, bj]
    return -((A**2).mean(1)[:, None] + (B**2).mean(1)[None, :] - 2 * A @ B.T / len(ai))


def _scores(X, Y, anchors, cfg, kill: str | None = None, rng=None, geo=None, vcfgs=None,
            distortion=False) -> dict[str, np.ndarray]:
    """Source x target scores (higher = more alike) for every cross-space method."""
    out = {"relative representations": -GW.relative_cost(X, Y, anchors), "ridge map": ridge_map(X, Y, anchors)}
    p = rng.permutation(len(Y)) if kill == "shuffled geometry" else None
    M = GW._anchor_cost(X, Y, anchors)
    for name, vc in (vcfgs or {"gromov_wasserstein": cfg}).items():
        C1, C2 = geo["C1e"], geo["C2e"]
        if vc.structure != "none":
            C1 = vc.structure_weight * geo["S1"] + (1 - vc.structure_weight) * C1
            C2 = vc.structure_weight * geo["S2"] + (1 - vc.structure_weight) * C2
        if p is not None:  # kill test: the target's whole geometry (structure included) relabelled at random
            C2 = C2[np.ix_(p, p)]
        if vc.readout == "auto":
            vc = replace(vc, readout=GW.choose_readout(anchors))
        t = time.time()
        res = GW.fused_gw(C1, C2, M, cfg=vc, pinned=anchors if vc.pin else None)
        out[name] = res.similarity()
        out["_seconds:" + name] = time.time() - t
        out["_backend"] = res.backend
        if distortion:
            out["_distortion:" + name] = res.distortion()
    S2 = geo["S2"] if p is None else geo["S2"][np.ix_(p, p)]
    out["reference: structure anchor profile, no GW"] = structure_profile(geo["S1"], S2, anchors)
    return out


# ----------------------------------------------------------------------------- cases


def _ids(d):
    sid = d.src["clause_id"].to_list()
    tid = d.tgt["clause_id"].to_list()
    return sid, tid, {c: i for i, c in enumerate(sid)}, {c: j for j, c in enumerate(tid)}


def _gold(mapping, si, tj):
    g: dict[int, set[int]] = {}
    for s, t in zip(mapping["source_id"].to_list(), mapping["target_id"].to_list()):
        if s in si and t in tj:
            g.setdefault(si[s], set()).add(tj[t])
    return g


def _hits(S, rows, gold, k):
    out = []
    for i in rows:
        o = np.argsort(-S[i])[:k]
        out.append(float(len(set(o.tolist()) & gold[i]) > 0))
    return out


def _recall(S, rows, gold, k=10):
    return [len(set(np.argsort(-S[i])[:k].tolist()) & gold[i]) / len(gold[i]) for i in rows]


def retrieve(d: D.LinkData, tier: str, seed: int, cfg, kill=None, vcfgs=None) -> list[dict]:
    src, tgt = L.surface(d, tier, seed)
    sid, tid, si, tj = _ids(d)
    gold = _gold(d.gold, si, tj)
    X, Y = word_space(src["text"].to_list()), char_space(tgt["text"].to_list())
    rng = np.random.default_rng(seed)
    if kill == "random source space":
        X = rng.normal(size=X.shape)
    srcs = sorted(gold)
    rng.shuffle(srcs)
    geo = geometry(X, Y, cfg, src, tgt)
    rows = []
    for frac in FRACS:
        na = max(2, int(frac * len(srcs)))
        A, H = srcs[:na], srcs[na:]
        anchors = [(i, j) for i in A for j in sorted(gold[i])]
        sc = _scores(X, Y, anchors, cfg, kill, rng, geo, vcfgs)
        if kill is None:
            sc["reference: tfidf_word, shared coordinates"] = similarity("tfidf_word", src["text"].to_list(),
                                                                         tgt["text"].to_list())
            if frac == FRACS[0]:
                pure = GW.fused_gw(geo["C1e"], geo["C2e"], None, cfg=cfg)
                sc["pure GW, no anchors"] = pure.similarity()
        ch1 = np.mean([stats.chance_hit_at_k(len(tid), len(gold[i]), 1) for i in H])
        ch3 = np.mean([stats.chance_hit_at_k(len(tid), len(gold[i]), 3) for i in H])
        for m, S in sc.items():
            if m.startswith("_"):
                continue
            base = dict(dataset=d.name, tier=tier, anchors=frac, seed=seed, method=m, kill=kill or "")
            rows.append(dict(base, component="retrieve", metric="hit@1", value=float(np.mean(_hits(S, H, gold, 1))),
                             chance=ch1, n=len(H)))
            rows.append(dict(base, component="retrieve", metric="hit@3", value=float(np.mean(_hits(S, H, gold, 3))),
                             chance=ch3, n=len(H)))
            rows.append(dict(base, component="retrieve", metric="recall@10", value=float(np.mean(_recall(S, H, gold))),
                             chance=10 / len(tid), n=len(H)))
        for k, v in sc.items():
            if k.startswith("_seconds:"):
                rows.append(dict(dataset=d.name, tier=tier, anchors=frac, seed=seed, method=k.split(":", 1)[1],
                                 kill=kill or "", component="runtime", metric="seconds", value=v, chance=None, n=1,
                                 note=sc["_backend"]))
    return rows


def _link_scores(S, si_list, tj_list):
    """1 - S_ij / max_j S_ij: how far the link falls short of the row's best (higher = more wrong)."""
    out = []
    for i, j in zip(si_list, tj_list):
        r = S[i]
        mx = r.max()
        out.append(1.0 - (r[j] - r.min()) / (mx - r.min() + 1e-12))
    return np.array(out)


def verify(d: D.LinkData, tier: str, seed: int, cfg, vcfgs=None) -> list[dict]:
    mode = {"T0": "random", "T4": "lookalike"}[tier]
    sid, tid, si, tj = _ids(d)
    texts_s, texts_t = d.src["text"].to_list(), d.tgt["text"].to_list()
    S_ref = similarity("tfidf_word", texts_s, texts_t)
    mc = L._rewire(d.gold, d.tgt, d.family, random.Random(seed * 17 + 1), mode, S=S_ref, sidx=si)
    mc = mc.filter(pl.col("source_id").is_in(list(si)) & pl.col("target_id").is_in(list(tj)))
    X, Y = word_space(texts_s), char_space(texts_t)
    srcs = sorted({si[s] for s in mc["source_id"]})
    rng = np.random.default_rng(seed)
    rng.shuffle(srcs)
    fold = {s: k % 5 for k, s in enumerate(srcs)}
    L_s = np.array([si[s] for s in mc["source_id"]])
    L_t = np.array([tj[t] for t in mc["target_id"]])
    wrong = ~mc["correct"].to_numpy()
    geo = geometry(X, Y, cfg, d.src, d.tgt)
    scores: dict[str, np.ndarray] = {}
    for f in range(5):
        test = np.array([fold[i] == f for i in L_s])
        anchors = [(int(i), int(j)) for i, j, t in zip(L_s, L_t, test) if not t]
        sc = _scores(X, Y, anchors, cfg, None, rng, geo, vcfgs)
        for m, S in sc.items():
            if m.startswith("_"):
                continue
            v = scores.setdefault(m, np.zeros(len(L_s)))
            if m.startswith("gromov_wasserstein"):  # plan share against the source's fair share, as Alignment.link_score
                k = np.bincount(L_s[test], minlength=len(sid))[L_s[test]]
                v[test] = 1 - np.clip(S[L_s[test], L_t[test]] * k, 0, 1)
            else:
                v[test] = _link_scores(S, L_s[test], L_t[test])
    scores["reference: 1 - tfidf_word, shared coordinates"] = 1 - S_ref[L_s, L_t]
    try:
        from lblkit.methods import get

        ms = get("ot_mapping_structure").fn(d.src, d.tgt, mc.select("source_id", "target_id"))
        j = mc.join(ms, on=["source_id", "target_id"], how="left")
        scores["reference: ot_mapping_structure, shared coordinates"] = j["score"].fill_null(0.5).to_numpy()
    except Exception:  # pragma: no cover - reference only
        pass
    rows = []
    for m, v in scores.items():
        rows.append(dict(dataset=d.name, tier=tier, anchors=0.8, seed=seed, method=m, kill="", component="verify",
                         metric="auc", value=float(auc(v, wrong)), chance=0.5, n=int(wrong.sum()), scores=v.tolist(),
                         labels=wrong.tolist()))
    return rows


def uncovered(d: D.LinkData, tier: str, seed: int, cfg, vcfgs=None) -> list[dict]:
    n = len(set(d.gold["source_id"]))
    src, tgt, m, truth = L.uncovered_setup(d, tier, seed, max(4, n // 8), max(4, n // 8))
    sid, tid = src["clause_id"].to_list(), tgt["clause_id"].to_list()
    si, tj = {c: i for i, c in enumerate(sid)}, {c: j for j, c in enumerate(tid)}
    X, Y = word_space(src["text"].to_list()), char_space(tgt["text"].to_list())
    anchors = [(si[s], tj[t]) for s, t in zip(m["source_id"].to_list(), m["target_id"].to_list()) if s in si and t in tj]
    linked = {s for s, _ in anchors}
    probe = [i for i, c in enumerate(sid) if i not in linked and c in truth]
    is_gap = np.array([not truth[sid[i]] for i in probe])
    geo = geometry(X, Y, cfg, src, tgt)
    sc = _scores(X, Y, anchors, cfg, None, np.random.default_rng(seed), geo, vcfgs, distortion=True)
    S_ref = similarity("tfidf_word", src["text"].to_list(), tgt["text"].to_list())
    sc["reference: 1 - max tfidf_word, shared coordinates"] = S_ref
    vals = {}
    for meth, S in sc.items():
        if meth.startswith("_distortion:"):
            vals["distortion: " + meth.split(":", 1)[1]] = np.asarray(S)[probe]
        elif not meth.startswith("_"):
            vals[meth] = 1 - S[probe].max(1)  # GW: a real gap spreads its mass thinly; a missing link concentrates it
    if "distortion: " + COMBO in vals:  # distortion as one more feature next to the best plain gap score
        vals["ridge map + distortion (rank mean)"] = (_rank(vals["ridge map"]) + _rank(vals["distortion: " + COMBO])) / 2
    rows = []
    for meth, v in vals.items():
        rows.append(dict(dataset=d.name, tier=tier, anchors=0.75, seed=seed, method=meth, kill="", component="uncovered",
                         metric="auc", value=float(auc(v, is_gap)), chance=0.5, n=int(is_gap.sum()), scores=v.tolist(),
                         labels=is_gap.tolist()))
    return rows


def isometry(d: D.LinkData, cfg) -> list[dict]:
    """The question GW bets on, asked directly: across pairs of gold links (i -> j, k -> l), does the
    source distance C1[i, k] track the target distance C2[j, l]? Pearson correlation, per geometry.
    Near 0 means the two documents' geometries do not mirror each other and no GW variant can use it.
    Bootstrap 95% interval over gold links. A user can run this on their own pair before trusting GW."""
    src, tgt = d.src, d.tgt
    sid, tid, si, tj = _ids(d)
    links = [(si[s], tj[t]) for s, t in zip(d.gold["source_id"].to_list(), d.gold["target_id"].to_list()) if s in si and t in tj]
    X, Y = word_space(src["text"].to_list()), char_space(tgt["text"].to_list())
    s_ids, t_ids = src["clause_id"].to_list(), tgt["clause_id"].to_list()
    geos = {"embedding distances": (GW.intra_distance(X, cfg.knn, cfg.geometry), GW.intra_distance(Y, cfg.knn, cfg.geometry)),
            "section tree": (GW.structural_distance(s_ids), GW.structural_distance(t_ids)),
            "section tree + citations": (GW.structural_distance(s_ids, src["text"].to_list()),
                                         GW.structural_distance(t_ids, tgt["text"].to_list()))}
    rows = []
    rng = np.random.default_rng(0)
    for name, (C1, C2) in geos.items():
        v = GW.mirror_score(C1, C2, links)
        boot = [GW.mirror_score(C1, C2, [links[t] for t in rng.integers(0, len(links), len(links))]) for _ in range(200)]
        lo, hi = (float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))) if np.isfinite(v) else (np.nan, np.nan)
        rows.append(dict(dataset=d.name, tier="T0", anchors=None, seed=0, method=name, kill="", component="isometry",
                         metric="pearson", value=v, lo=lo, hi=hi, chance=0.0, n=len(links)))
    return rows


# ----------------------------------------------------------------------------- run, summary, card


def _rank(v):
    v = np.asarray(v, float)
    return np.argsort(np.argsort(v)) / max(len(v) - 1, 1)


def run(seeds, names=("nist", "cftc_units", "cftc_clause"), dev=False, cfg=None, vcfgs=None) -> pl.DataFrame:
    cfg = cfg or GW.GWConfig()
    vcfgs = vcfgs or variants(cfg)
    rows = []
    for d in D.link_datasets(names):
        if not dev and 0 in seeds:
            rows += isometry(d, cfg)
        for seed in seeds:
            for tier in ("T0", "T2"):
                rows += retrieve(d, tier, seed, cfg, None, vcfgs)
            if dev:
                continue
            for kill in ("shuffled geometry", "random source space"):
                rows += retrieve(d, "T0", seed, cfg, kill, vcfgs)
            for tier in ("T0", "T4"):
                rows += verify(d, tier, seed, cfg, vcfgs)
            for tier in ("T0", "T4"):
                rows += uncovered(d, tier, seed, cfg, vcfgs)
            print(f"  {d.name} seed {seed} done", flush=True)
    return pl.DataFrame(rows, infer_schema_length=None)


def summarise(raw: pl.DataFrame) -> pl.DataFrame:
    out = []
    keys = ["component", "dataset", "tier", "anchors", "kill", "method", "metric"]
    for k, g in raw.group_by(keys, maintain_order=True):
        r = dict(zip(keys, k))
        if r["component"] == "isometry":
            v, lo, hi = float(g["value"][0]), float(g["lo"][0]), float(g["hi"][0])
        elif r["metric"] == "auc" and "scores" in g.columns:
            s = np.concatenate([np.asarray(x, float) for x in g["scores"].to_list()])
            y = np.concatenate([np.asarray(x, bool) for x in g["labels"].to_list()])
            v, lo, hi = stats.auc_ci(s, y)  # pooled over seeds
        else:
            v, lo, hi = stats.mean_ci(g["value"].to_numpy())
        ch = g["chance"].drop_nulls()
        out.append(dict(r, value=v, lo=lo, hi=hi, chance=float(ch.mean()) if ch.len() else None, n=int(g["n"].sum()),
                        held_out=r["dataset"] in HELD_OUT))
    return pl.DataFrame(out, infer_schema_length=None)


def write_card(summ: pl.DataFrame, seeds: int) -> Path:
    from lblkit import __version__
    from lblkit.methods import get

    m = get("gromov_wasserstein")
    rows = []
    for r in summ.filter(pl.col("component") != "runtime").iter_rows(named=True):
        tier = r["tier"] + (f", {int(r['anchors'] * 100)}% anchors" if r["component"] == "retrieve" else "")
        if r["kill"]:
            tier += f", kill test: {r['kill']}"
        rows.append(dict(component=r["component"], check="cross-representation: no shared coordinates",
                         dataset=r["dataset"], tier=tier, variant="held out" if r["held_out"] else "tuning pair",
                         method=r["method"], metric=r["metric"], value=r["value"], lo=r["lo"], hi=r["hi"],
                         chance=r["chance"], n=r["n"], gate=None, passed=None, note="",
                         is_method=r["method"].startswith("gromov_wasserstein")))
    card = {"schema": "lblkit.method-score/v1", "method": m.name, "kind": m.kind, "status": m.status,
            "summary": m.summary, "reference": m.reference, "lblkit_version": __version__, "seeds": seeds,
            "datasets": sorted({r["dataset"] for r in rows}),
            "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "python -m eval.suite.gw (word-LSA source vs char-LSA target; tuned on NIST seeds 100-101)",
            "rows": rows}
    SCORES.mkdir(parents=True, exist_ok=True)
    path = SCORES / "gromov_wasserstein.json"
    path.write_text(json.dumps(card, indent=1, default=float) + "\n")
    return path


def dev2(seeds=(100, 101)) -> pl.DataFrame:
    """The round-2 choices, on NIST tuning seeds only: structure weight and partial mass."""
    cfg = GW.GWConfig()
    v = {}
    for w in (0.25, 0.5, 0.75):
        v[f"structure + pin, w={w}"] = replace(cfg, structure="tree+xref", structure_weight=w, pin=True)
    for m in (0.7, 0.9):
        v[f"structure + pin + partial, w=0.5, mass={m}"] = replace(cfg, structure="tree+xref", structure_weight=0.5,
                                                                    pin=True, mass=m)
    raw = run(list(seeds), ("nist",), dev=True, vcfgs=v)
    summ = (raw.filter(pl.col("metric").is_in(["hit@1", "hit@3"]))
            .group_by("method", "metric").agg(pl.col("value").mean()).sort("metric", "value", descending=[False, True]))
    OUT.mkdir(parents=True, exist_ok=True)
    summ.write_csv(OUT / "gw_dev2.csv")
    with pl.Config(tbl_rows=50, fmt_str_lengths=60):
        print(summ)
    return summ


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--dev2", action="store_true", help="pick STRUCT_W and MASS on NIST seeds 100-101")
    ap.add_argument("--names", default="nist,cftc_units,cftc_clause")
    ap.add_argument("--merge", default=None, help="summarise a folder of shard parquet files into gw.csv and the card")
    ap.add_argument("--out", default=None, help="write the raw rows here (parquet) instead of summarising")
    a = ap.parse_args(argv)
    if a.dev2:
        return dev2()
    if a.merge:
        raw = pl.concat([pl.read_parquet(f) for f in sorted(Path(a.merge).glob("*.parquet"))], how="diagonal_relaxed")
        summ = summarise(raw)
        OUT.mkdir(parents=True, exist_ok=True)
        summ.write_csv(OUT / "gw.csv")
        print("wrote", OUT / "gw.csv", "and", write_card(summ, int(raw["seed"].n_unique())))
        return summ
    if a.out:  # one shard of a parallel run; merge with --merge
        raw = run(list(range(1 if a.quick else a.seeds)), tuple(a.names.split(",")))
        raw.write_parquet(a.out)
        return raw
    if a.dev:
        raw = run([100, 101], ("nist",), dev=True)
    else:
        raw = run(list(range(1 if a.quick else a.seeds)))
    summ = summarise(raw)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_dev" if a.dev else ""
    summ.write_csv(OUT / f"gw{tag}.csv")
    show = summ.filter(pl.col("metric").is_in(["hit@3", "auc"]) & (pl.col("kill") == ""))
    with pl.Config(tbl_rows=200, fmt_str_lengths=50):
        print(show.select("component", "dataset", "tier", "anchors", "method", "metric", "value", "lo", "hi"))
    if not a.dev and not a.quick:
        print("wrote", write_card(summ, a.seeds))
    return summ


if __name__ == "__main__":
    main()
