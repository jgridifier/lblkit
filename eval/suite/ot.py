"""Partial and unbalanced optimal transport as a gap finder: does the mass a source cannot
place tell you it has no counterpart?

    python -m eval.suite.ot                # test seeds (1000+), every setting
    python -m eval.suite.ot --quick        # 2 seeds
    python -m eval.suite.ot --dev          # tuning seeds (0-9), kept apart from the test seeds
    python -m eval.suite.ot --cards        # also write eval/scores/<method>.json

Every source clause gets a gap score; a real gap is a source whose counterparts are not in the
target corpus. Two populations:

    gap vs covered        all sources (no mapping needed: the corpus-to-corpus question)
    gap vs missing link   only sources with no link yet (the `uncovered` component's question;
                          lblkit's conformal check is scored next to OT here)

Data
    nist        NIST 800-171r3 -> 800-53r5 official links; the linked targets of some sources
                are deleted (real gaps), some other sources lose their links but keep their
                targets (missing links). Tiers T0 (as is), T2 (target reworded), T4 (each deleted
                target comes back as a meaning-flipped look-alike).
    cftc_units  the same on the CFTC -> EU margin units (texts are paraphrases).
    sim         simulated corpora with known structure, settings:
                  clean     one target per topic, 20% of topics have no target
                  breadth   some targets cover 3-5 topics and topics have 1-8 sources
                            (popular sources compete for a broad target's mass)
                  lookalike every gap topic has a covered sibling topic close by
                  surplus   the target corpus is 3x larger, mostly unrelated clauses

Metrics: AUC and average precision of the gap score (chance: 0.5 and the gap rate), the false
discovery proportion and recall of gaps flagged at BH q = 0.1 by methods that give p-values,
and hit@1 of where each covered source sends most of its mass (nearest neighbour as baseline).

Solvers come from lblkit.ot when it is importable and from eval/suite/ot_ref.py (a small NumPy
stand-in, checked against POT) otherwise; the results file records which.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from eval.suite import stats  # noqa: E402
from eval.suite.data import LinkData, link_datasets  # noqa: E402
from eval.suite.links import _FLIPS, surface  # noqa: E402
from eval.suite.methods import similarity  # noqa: E402

OUT = ROOT / "eval" / "suite" / "results"
SCORES = ROOT / "eval" / "scores"
Q = 0.1  # BH level for flagged gaps


# ----------------------------------------------------------------------------- solvers


def api():
    """(name, module) of the solvers: lblkit.ot if it is on this branch, else the stand-in."""
    try:
        import lblkit.ot as m  # noqa: F401
        if all(hasattr(m, f) for f in ("unbalanced", "partial", "balanced")):
            return "lblkit.ot", m
    except ImportError:
        pass
    from eval.suite import ot_ref
    return "eval.suite.ot_ref (stand-in)", ot_ref


SOLVER_NAME, OT = api()


# ----------------------------------------------------------------------------- cases


@dataclass
class Case:
    dataset: str
    tier: str
    seed: int
    S: np.ndarray                       # similarity, sources x targets
    gap: np.ndarray                     # bool per source: no counterpart in the target corpus
    linked: np.ndarray                  # bool per source: has a link in the mapping we are given
    truth: list[set[int]]               # per source: indices of its right targets (empty for gaps)
    src_fam: list[str] | None = None    # ontology labels (None: not available)
    tgt_fam: list[str] | None = None
    extra: dict = field(default_factory=dict)  # e.g. lblkit's own conformal scores


def _families(d: LinkData) -> tuple[dict, dict] | None:
    if d.name != "nist":
        return None
    base = ROOT / "benchmarks" / "nist_171_53" / "data"
    s = pl.read_csv(base / "source.csv")
    t = pl.read_csv(base / "target.csv")
    if "heading" not in s.columns or "heading" not in t.columns:
        return None
    return dict(zip(s["clause_id"], s["heading"])), dict(zip(t["clause_id"], t["heading"]))


def real_case(d: LinkData, tier: str, seed: int, n_hidden: int, n_gap: int, with_conformal: bool = True) -> Case:
    rng = random.Random(seed)
    src, tgt = surface(d, "T2" if tier == "T2" else "T0", seed)
    m = d.gold.select("source_id", "target_id")
    reqs = sorted(set(m["source_id"]))
    pick = rng.sample(reqs, n_hidden + n_gap)
    hidden, gaps = set(pick[:n_hidden]), set(pick[n_hidden:])
    removed = set(m.filter(pl.col("source_id").is_in(list(gaps)))["target_id"])
    tgt_e = tgt.filter(~pl.col("clause_id").is_in(list(removed)))
    if tier == "T4":
        dec = []
        for r in tgt.filter(pl.col("clause_id").is_in(list(removed))).iter_rows(named=True):
            for f in _FLIPS:
                nt = f(r["text"])
                if nt and nt != r["text"]:
                    dec.append({"clause_id": r["clause_id"] + "#decoy", "text": nt})
                    break
        if dec:
            tgt_e = pl.concat([tgt_e, pl.DataFrame(dec, schema=tgt_e.schema)])
    m_e = m.filter(~pl.col("source_id").is_in(list(hidden | gaps)) & ~pl.col("target_id").is_in(list(removed)))
    sids = src["clause_id"].to_list()
    tids = tgt_e["clause_id"].to_list()
    tix = {c: j for j, c in enumerate(tids)}
    gold = {s: set(g["target_id"]) - removed for (s,), g in m.group_by("source_id")}
    truth = [{tix[t] for t in gold.get(s, set()) if t in tix} for s in sids]
    gap = np.array([len(t) == 0 for t in truth])
    linked = np.array([s in set(m_e["source_id"]) for s in sids])
    S = similarity("tfidf_word", src["text"].to_list(), tgt_e["text"].to_list())
    fam = _families(d)
    sf = tf = None
    if fam:
        sf = [fam[0].get(s, "") for s in sids]
        tf = [fam[1].get(t.removesuffix("#decoy"), "") for t in tids]
    extra = {}
    if with_conformal:
        from lblkit.gaps import audit
        res = audit(src, tgt_e, m_e, checks=("uncovered",), alpha=Q, seed=seed)
        sidx = {c: i for i, c in enumerate(sids)}
        p = np.full(len(sids), np.nan)
        for f in res.findings:
            if f.kind == "uncovered":
                p[sidx[f.source[0]]] = f.evidence["p"]
        extra["lblkit_conformal_p"] = p
    return Case(d.name, tier, seed, S, gap, linked, truth, sf, tf, extra)


SIM_SETTINGS = ("clean", "breadth", "lookalike", "surplus")


def sim_case(setting: str, seed: int, n_fam: int = 8, per_fam: int = 6, dim: int = 48,
             noise: float = 1.1, gap_rate: float = 0.2) -> Case:
    """Topics in families; sources sit near their topic; targets near the topics they cover."""
    rng = np.random.default_rng(seed * 7919 + SIM_SETTINGS.index(setting))
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)  # noqa: E731
    fam_c = unit(rng.normal(size=(n_fam, dim)))
    jitter = lambda k, r: r * unit(rng.normal(size=(k, dim)))  # noqa: E731  random offsets of length r
    sib = 0.8 if setting == "lookalike" else 2.0  # how far a topic sits from its family centre
    topics = unit(fam_c[np.repeat(np.arange(n_fam), per_fam)] + jitter(n_fam * per_fam, sib))
    n_top = len(topics)
    tfam = np.repeat(np.arange(n_fam), per_fam)
    # lookalike: topics in a family sit closer together, so a gap topic's covered siblings
    # look like a counterpart
    gaps = rng.choice(n_top, size=int(gap_rate * n_top), replace=False)
    covered = np.setdiff1d(np.arange(n_top), gaps)
    # sources
    n_src_t = rng.integers(1, 9, n_top) if setting == "breadth" else rng.integers(1, 3, n_top)
    s_topic = np.repeat(np.arange(n_top), n_src_t)
    X = unit(topics[s_topic] + jitter(len(s_topic), noise))
    # targets: each covers 1 topic, or 3-5 neighbouring topics in its family when broad
    t_cover: list[list[int]] = []
    pool = list(rng.permutation(covered))
    while pool:
        t = pool.pop()
        if setting == "breadth" and rng.random() < 0.3:
            same = [u for u in pool if tfam[u] == tfam[t]][: int(rng.integers(2, 5))]
            for u in same:
                pool.remove(u)
            t_cover.append([t, *same])
        else:
            t_cover.append([t])
    Y = unit(np.stack([topics[c].mean(0) for c in t_cover]) + jitter(len(t_cover), noise))
    y_fam = [str(tfam[c[0]]) for c in t_cover]
    if setting == "surplus":
        k = 2 * len(t_cover)
        far = unit(rng.normal(size=(k, dim)))
        Y = np.vstack([Y, far])
        y_fam += [f"x{int(i)}" for i in rng.integers(0, n_fam, k)]
    S = X @ Y.T
    cover_of = {}
    for j, c in enumerate(t_cover):
        for t in c:
            cover_of.setdefault(t, set()).add(j)
    truth = [cover_of.get(int(t), set()) for t in s_topic]
    gap = np.array([len(t) == 0 for t in truth])
    linked = (~gap) & (rng.random(len(gap)) < 0.5)  # half the covered sources already mapped
    return Case("sim", setting, seed, S, gap, linked, truth, [str(tfam[t]) for t in s_topic], y_fam)


# ----------------------------------------------------------------------------- methods

EPS, RHO, MASS_SLACK, TOPK = 0.05, 0.1, 0.9, 10


def _cost(c: Case) -> np.ndarray:
    return 1.0 - c.S


def _ab(c: Case):
    n, m = c.S.shape
    return np.full(n, 1 / n), np.full(m, 1 / m)


def _unplaced(T: np.ndarray, a: np.ndarray) -> np.ndarray:
    return 1.0 - T.sum(1) / a


def m_maxsim(c: Case):
    return {"gap": -c.S.max(1), "plan": c.S}


def m_balanced(c: Case):
    a, b = _ab(c)
    T = OT.balanced(_cost(c), a, b, eps=EPS)
    # every source is fully placed; what is left is how dissimilar its forced partners are
    return {"gap": -(T * c.S).sum(1) / a, "plan": T}


def m_unbalanced(c: Case, C=None, b=None):
    a, b0 = _ab(c)
    T = OT.unbalanced(_cost(c) if C is None else C, a, b0 if b is None else b, eps=EPS, rho=RHO)
    return {"gap": _unplaced(T, a), "plan": T}


def m_partial(c: Case):
    a, b = _ab(c)
    T = OT.partial(_cost(c), a, b, mass=MASS_SLACK * min(a.sum(), b.sum()), eps=EPS)
    return {"gap": _unplaced(T, a), "plan": T}


def m_breadth(c: Case, tau: float = 0.05):
    """Target marginals from a label-free breadth estimate: how many sources would pick it."""
    P = np.exp((c.S - c.S.max(1, keepdims=True)) / tau)
    P /= P.sum(1, keepdims=True)
    br = P.sum(0)
    b = 0.5 * br / br.sum() + 0.5 / len(br)
    return m_unbalanced(c, b=b)


def m_mask(c: Case, penalty: float = 1.0):
    if c.src_fam is None:
        return None
    sf = np.array(c.src_fam)[:, None]
    tf = np.array(c.tgt_fam)[None, :]
    return m_unbalanced(c, C=_cost(c) + penalty * (sf != tf))


def m_topk(c: Case, k: int = TOPK):
    C = _cost(c).copy()
    keep = np.argsort(-c.S, axis=1)[:, :k]
    mask = np.ones_like(C, bool)
    np.put_along_axis(mask, keep, False, axis=1)
    C[mask] = 50.0  # outside the top k: effectively no edge
    return m_unbalanced(c, C=C)


def m_shuffled(c: Case):
    """Kill test for the competition story: each source keeps its own similarities but they are
    dealt to random targets, so sources no longer compete for the same targets. If this scores
    as well as unbalanced OT, OT's gap score comes from each source's own similarity spread
    (what nearest neighbour already sees), not from transport."""
    rng = np.random.default_rng(c.seed)
    S = np.array([rng.permutation(r) for r in c.S])
    return m_unbalanced(Case(c.dataset, c.tier, c.seed, S, c.gap, c.linked, c.truth))


@dataclass
class Method:
    name: str
    fn: Callable[[Case], dict | None]
    status: str          # baseline | base | enhancement | control
    summary: str
    card: str | None = None  # eval/scores/<card>.json; set once the plug-in names are agreed


METHODS = [
    Method("nearest neighbour (1 - max sim)", m_maxsim, "baseline", "A source's gap score is minus its best similarity."),
    Method("balanced OT", m_balanced, "baseline", "Sinkhorn with every source and target used exactly; gap = low similarity where the mass is forced."),
    Method("unbalanced OT", m_unbalanced, "base", "KL-relaxed marginals; gap = share of a source's mass left unplaced.", card="unbalanced_ot"),
    Method("partial OT", m_partial, "base", f"Move {MASS_SLACK:.0%} of the mass; gap = share left unplaced.", card="partial_ot"),
    Method("unbalanced + breadth marginals", m_breadth, "enhancement", "Target mass from a label-free estimate of how many sources each target serves."),
    Method("unbalanced + ontology mask", m_mask, "enhancement", "Moving mass across families (an ontology both corpora share) costs extra."),
    Method(f"unbalanced, top-{TOPK} sparse", m_topk, "enhancement", f"Only each source's {TOPK} best targets are edges (the scaling path); should match dense."),
    Method("control: targets scrambled per source", m_shuffled, "control", "Kill test: sources keep their own similarities but stop competing for the same targets."),
]


# ----------------------------------------------------------------------------- scoring


def avg_precision(score: np.ndarray, y: np.ndarray) -> float:
    o = np.argsort(-score, kind="stable")
    yy = y[o]
    if not yy.any():
        return float("nan")
    prec = np.cumsum(yy) / np.arange(1, len(yy) + 1)
    return float(prec[yy].mean())


def ap_ci(score, y, seed=0, n_boot=stats.N_BOOT):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    if not len(pos) or not len(neg):
        return (float("nan"),) * 3
    b = [avg_precision(score[i], y[i]) for i in
         (np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n_boot))]
    return avg_precision(score, y), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def conformal_p(score: np.ndarray, calib: np.ndarray) -> np.ndarray:
    """p-value of 'this source is covered': share of known-covered sources scoring at least as high."""
    cs = np.sort(score[calib])
    n = len(cs)
    return (n - np.searchsorted(cs, score, side="left") + 1) / (n + 1)


def bh(p: np.ndarray, q: float = Q) -> np.ndarray:
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    flag = np.zeros(len(p), bool)
    pv = p[ok]
    if not len(pv):
        return flag
    o = np.argsort(pv)
    th = q * np.arange(1, len(pv) + 1) / len(pv)
    below = np.flatnonzero(pv[o] <= th)
    if len(below):
        idx = np.flatnonzero(ok)[o[: below.max() + 1]]
        flag[idx] = True
    return flag


def evaluate(cases: list[Case], log=print) -> pl.DataFrame:
    rows = []
    groups: dict[tuple, list[Case]] = {}
    for c in cases:
        groups.setdefault((c.dataset, c.tier), []).append(c)
    for (ds, tier), cs in groups.items():
        per = {}
        t0 = time.time()
        for m in METHODS:
            outs = [m.fn(c) for c in cs]
            if any(o is None for o in outs):
                continue
            per[m.name] = outs
        if "lblkit_conformal_p" in cs[0].extra:
            per["lblkit conformal (existing check)"] = [{"gap": 1 - np.nan_to_num(c.extra["lblkit_conformal_p"], nan=1.0),
                                                         "p": c.extra["lblkit_conformal_p"], "plan": None} for c in cs]
        for name, outs in per.items():
            for check, pop in (("gap vs covered", lambda c: np.ones(len(c.gap), bool)),
                               ("gap vs missing link", lambda c: ~c.linked)):
                if name.startswith("lblkit conformal") and check == "gap vs covered":
                    continue
                y = np.concatenate([c.gap[pop(c)] for c in cs])
                s = np.concatenate([o["gap"][pop(c)] for o, c in zip(outs, cs)])
                if not len(y) or y.all() or not y.any():
                    continue
                n = len(y)
                for metric, (v, lo, hi), ch in (("auc", stats.auc_ci(s, y), 0.5), ("avg precision", ap_ci(s, y), float(y.mean()))):
                    rows.append(dict(dataset=ds, tier=tier, check=check, method=name, metric=metric,
                                     value=v, lo=lo, hi=hi, chance=ch, n=n))
                # flagged gaps: conformal p against the known-covered sources, then BH
                F, Y = [], []
                for o, c in zip(outs, cs):
                    p = o.get("p")
                    if p is None:
                        if c.linked.sum() < 5:
                            continue
                        p = conformal_p(o["gap"], c.linked)
                    p = np.where(pop(c) & ~c.linked, p, np.nan)
                    F.append(bh(p)[pop(c)])
                    Y.append(c.gap[pop(c)])
                if F and check == "gap vs missing link":
                    f, yy = np.concatenate(F), np.concatenate(Y)
                    rows.append(dict(dataset=ds, tier=tier, check="flagged at BH q=0.1", method=name, metric="fdp",
                                     **dict(zip(("value", "lo", "hi"), stats.ratio_ci((f & ~yy).astype(float), f.astype(float)))),
                                     chance=None, n=int(f.sum())))
                    rows.append(dict(dataset=ds, tier=tier, check="flagged at BH q=0.1", method=name, metric="recall",
                                     **dict(zip(("value", "lo", "hi"), stats.ratio_ci((f & yy).astype(float), yy.astype(float)))),
                                     chance=float(f.mean()), n=int(yy.sum())))
            # where covered sources send their mass
            if outs[0].get("plan") is not None:
                hits = []
                for o, c in zip(outs, cs):
                    best = np.asarray(o["plan"]).argmax(1)
                    hits += [best[i] in c.truth[i] for i in range(len(c.truth)) if c.truth[i]]
                v = stats.mean_ci(np.array(hits, float))
                rows.append(dict(dataset=ds, tier=tier, check="covered sources: top target", method=name, metric="hit@1",
                                 value=v[0], lo=v[1], hi=v[2], chance=None, n=len(hits)))
        log(f"  {ds} {tier}: {len(cs)} cases, {time.time() - t0:.1f}s")
    df = pl.DataFrame(rows, infer_schema_length=None)
    status = {m.name: m.status for m in METHODS} | {"lblkit conformal (existing check)": "baseline"}
    return df.with_columns(pl.col("method").replace_strict(status, default="baseline").alias("status"),
                           pl.lit(SOLVER_NAME).alias("solver"))


def build_cases(seeds: list[int], log=print) -> list[Case]:
    cases = []
    for setting in SIM_SETTINGS:
        cases += [sim_case(setting, s) for s in seeds]
    for d in link_datasets(("nist", "cftc_units")):
        nsrc = d.gold["source_id"].n_unique()
        n_h = max(3, min(15, nsrc // 6))
        for tier in ("T0", "T2", "T4"):
            for s in seeds:
                cases.append(real_case(d, tier, s, n_h, n_h))
        log(f"  built {d.name}")
    return cases


def write_cards(df: pl.DataFrame, seeds: int) -> list[str]:
    """eval/scores/<plug-in>.json for each method whose plug-in is registered (others are skipped,
    so a stand-in run never writes a card for a method that does not exist yet)."""
    from datetime import datetime, timezone
    from lblkit.methods import methods
    known = {m.name for m in methods()}
    SCORES.mkdir(parents=True, exist_ok=True)
    nn = METHODS[0].name
    wrote = []
    for m in METHODS:
        if not m.card or m.card not in known:
            continue
        sub = df.filter(pl.col("method").is_in([m.name, nn])).with_columns((pl.col("method") == m.name).alias("is_method"))
        card = {"schema": "lblkit.method-score/v1", "method": m.card, "kind": "other", "status": m.status,
                "summary": m.summary, "reference": "Chizat et al. 2018 (unbalanced); Chapel et al. 2020 (partial)",
                "lblkit_version": "0.1.0", "seeds": seeds, "datasets": sorted(set(sub["dataset"])),
                "when": datetime.now(timezone.utc).isoformat(timespec="seconds"), "solver": SOLVER_NAME,
                "rows": [dict(component="ot_gaps", variant="", gate=None, passed=None, note="", **r)
                         for r in sub.drop("status", "solver").to_dicts()]}
        (SCORES / f"{m.card}.json").write_text(json.dumps(card, indent=1, default=float))
        wrote.append(m.card)
    return wrote


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--cards", action="store_true")
    a = ap.parse_args(argv)
    seeds = list(range(10)) if a.dev else list(range(1000, 1002 if a.quick else 1010))
    print(f"solver: {SOLVER_NAME}; seeds {seeds[0]}..{seeds[-1]}")
    cases = build_cases(seeds)
    df = evaluate(cases)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / ("ot_dev.csv" if a.dev else "ot.csv")
    df.write_csv(out)
    print(f"wrote {out} ({df.height} rows)")
    if a.cards and not a.dev:
        print("score cards:", write_cards(df, len(seeds)) or "none (no OT plug-ins registered yet)")
    return df


if __name__ == "__main__":
    main()
