"""Gromov-Wasserstein across representations (lblkit.ot.gw) on the suite's documents.

    python -m eval.suite.gw              # seeds 0-4, writes results/gw.csv and the card
    python -m eval.suite.gw --quick      # one seed
    python -m eval.suite.gw --dev        # the tuning seeds (100, 101; NIST retrieve only)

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


def _scores(X, Y, anchors, cfg, kill: str | None = None, rng=None) -> dict[str, np.ndarray]:
    """Source x target scores (higher = more alike) for every cross-space method."""
    out = {"relative representations": -GW.relative_cost(X, Y, anchors), "ridge map": ridge_map(X, Y, anchors)}
    C1, C2 = GW.intra_distance(X, cfg.knn, cfg.geometry), GW.intra_distance(Y, cfg.knn, cfg.geometry)
    if kill == "shuffled geometry":
        p = rng.permutation(len(C2))
        C2 = C2[np.ix_(p, p)]
    t = time.time()
    if cfg.readout == "auto":
        cfg = replace(cfg, readout=GW.choose_readout(anchors))
    res = GW.fused_gw(C1, C2, GW._anchor_cost(X, Y, anchors), cfg=cfg)
    out["gromov_wasserstein"] = res.similarity()
    out["_seconds"] = time.time() - t
    out["_backend"] = res.backend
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


def retrieve(d: D.LinkData, tier: str, seed: int, cfg, kill=None) -> list[dict]:
    src, tgt = L.surface(d, tier, seed)
    sid, tid, si, tj = _ids(d)
    gold = _gold(d.gold, si, tj)
    X, Y = word_space(src["text"].to_list()), char_space(tgt["text"].to_list())
    rng = np.random.default_rng(seed)
    if kill == "random source space":
        X = rng.normal(size=X.shape)
    srcs = sorted(gold)
    rng.shuffle(srcs)
    rows = []
    for frac in FRACS:
        na = max(2, int(frac * len(srcs)))
        A, H = srcs[:na], srcs[na:]
        anchors = [(i, j) for i in A for j in sorted(gold[i])]
        sc = _scores(X, Y, anchors, cfg, kill, rng)
        if kill is None:
            sc["reference: tfidf_word, shared coordinates"] = similarity("tfidf_word", src["text"].to_list(),
                                                                         tgt["text"].to_list())
            if frac == FRACS[0]:
                pure = GW.fused_gw(GW.intra_distance(X, cfg.knn), GW.intra_distance(Y, cfg.knn), None, cfg=cfg)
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
        rows.append(dict(dataset=d.name, tier=tier, anchors=frac, seed=seed, method="gromov_wasserstein", kill=kill or "",
                         component="runtime", metric="seconds", value=sc["_seconds"], chance=None, n=1,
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


def verify(d: D.LinkData, tier: str, seed: int, cfg) -> list[dict]:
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
    scores: dict[str, np.ndarray] = {}
    for f in range(5):
        test = np.array([fold[i] == f for i in L_s])
        anchors = [(int(i), int(j)) for i, j, t in zip(L_s, L_t, test) if not t]
        sc = _scores(X, Y, anchors, cfg)
        for m, S in sc.items():
            if m.startswith("_"):
                continue
            v = scores.setdefault(m, np.zeros(len(L_s)))
            if m == "gromov_wasserstein":  # plan share against the source's fair share, as Alignment.link_score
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


def uncovered(d: D.LinkData, tier: str, seed: int, cfg) -> list[dict]:
    n = len(set(d.gold["source_id"]))
    src, tgt, m, truth = L.uncovered_setup(d, tier, seed, max(4, n // 8), max(4, n // 8))
    sid, tid = src["clause_id"].to_list(), tgt["clause_id"].to_list()
    si, tj = {c: i for i, c in enumerate(sid)}, {c: j for j, c in enumerate(tid)}
    X, Y = word_space(src["text"].to_list()), char_space(tgt["text"].to_list())
    anchors = [(si[s], tj[t]) for s, t in zip(m["source_id"].to_list(), m["target_id"].to_list()) if s in si and t in tj]
    linked = {s for s, _ in anchors}
    probe = [i for i, c in enumerate(sid) if i not in linked and c in truth]
    is_gap = np.array([not truth[sid[i]] for i in probe])
    sc = _scores(X, Y, anchors, cfg)
    S_ref = similarity("tfidf_word", src["text"].to_list(), tgt["text"].to_list())
    sc["reference: 1 - max tfidf_word, shared coordinates"] = S_ref
    rows = []
    for meth, S in sc.items():
        if meth.startswith("_"):
            continue
        v = 1 - S[probe].max(1)  # GW: a real gap spreads its mass thinly; a missing link concentrates it
        rows.append(dict(dataset=d.name, tier=tier, anchors=0.75, seed=seed, method=meth, kill="", component="uncovered",
                         metric="auc", value=float(auc(v, is_gap)), chance=0.5, n=int(is_gap.sum()), scores=v.tolist(),
                         labels=is_gap.tolist()))
    return rows


# ----------------------------------------------------------------------------- run, summary, card


def run(seeds, names=("nist", "cftc_units", "cftc_clause"), dev=False, cfg=None) -> pl.DataFrame:
    cfg = cfg or GW.GWConfig()
    rows = []
    for d in D.link_datasets(names):
        for seed in seeds:
            for tier in ("T0", "T2"):
                rows += retrieve(d, tier, seed, cfg)
            if dev:
                continue
            for kill in ("shuffled geometry", "random source space"):
                rows += retrieve(d, "T0", seed, cfg, kill)
            for tier in ("T0", "T4"):
                rows += verify(d, tier, seed, cfg)
            for tier in ("T0", "T4"):
                rows += uncovered(d, tier, seed, cfg)
            print(f"  {d.name} seed {seed} done", flush=True)
    return pl.DataFrame(rows, infer_schema_length=None)


def summarise(raw: pl.DataFrame) -> pl.DataFrame:
    out = []
    keys = ["component", "dataset", "tier", "anchors", "kill", "method", "metric"]
    for k, g in raw.group_by(keys, maintain_order=True):
        r = dict(zip(keys, k))
        if r["metric"] == "auc" and "scores" in g.columns:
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
                         is_method=r["method"] == "gromov_wasserstein"))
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args(argv)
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
