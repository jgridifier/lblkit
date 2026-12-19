"""Coverage holes (lblkit.holes): does it name missing topics, and does it help the per-clause test?

    python -m eval.suite.holes              # held-out seeds 0-9, writes results/holes.csv and the card
    python -m eval.suite.holes --quick      # 2 seeds, no card
    python -m eval.suite.holes --dev        # the seeds looked at while building (100-104, NIST only)

Two kinds of case on each benchmark pair (NIST 800-171 -> 800-53; EU margin RTS -> CFTC, at
article/paragraph level and at clause level):

  topic      a whole branch of the target corpus is deleted (every target under one id prefix,
             e.g. 800-53 AC-2 and its enhancements, or one CFR section), chosen so that between 3
             and a sixth of the source clauses lose every right target: a topic the other side
             lacks. On top, a few other sources lose their links while their targets stay (missing
             links, not gaps). The branch is picked on the target side, so nothing about the
             source graph the method builds decides where the hole is.
  scattered  links.uncovered_setup as in the main suite: single sources lose their targets (lone
             gaps) and others lose only their links. No topic hole exists, so region claims here
             are false alarms.

Tiers: T0 as is; T2 targets reworded (links.surface); T4 every deleted target comes back as a
near-identical decoy that says something else.

Clause metrics (unlinked sources; positive = real gap): AUC of the gap score; recall and false
discovery proportion of the clauses each method flags at alpha 0.1 (for coverage_holes these are
its per-clause verdicts, which the region layer never changes). member_recall / member_fdp: the
same, counting every clause inside a flagged region as flagged (a place to look, not a verdict).
Region metrics (topic cases): hole_hit = the method's first region overlaps the planted topic
with Jaccard >= 0.5; hole_found = some region flagged at alpha does; region_fdp = share of
flagged regions with fewer than half real gaps; shore_hit (T0, T2) = one of the first three
"where it would sit" targets is a sibling of the deleted branch (shares its parent prefix).
Scattered cases: false_regions = flagged multi-clause regions per case.

Methods
  coverage_holes          this method (defaults fixed on the dev seeds before any held-out run)
  conformal               lblkit.gaps uncovered check: conformal p per clause, BH (the default)
  concept_weighted_bh     lblkit.twosample.gap_ledger(weighted="concept"): k-means concepts,
                          weights by how many of a concept's clauses are uncovered
  1-max_sim               nearest-neighbour baseline
  flags->components       conformal BH flags, joined into regions along the same source graph
  jsm_gap_pattern         lblkit.gaps JSM patterns (unmapped clauses sharing never-covered terms)
  mmd_thin_region         lblkit.twosample.compare witness peaks (source regions the target lacks)
Ablations of this method: field=raw, search=balls (Kulldorff circles), null=permute, text-only
and tree-only graphs; kill test: the same graph with clause labels shuffled (rewired).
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
from eval.suite.stats import auc_ci, mean_ci, ratio_ci  # noqa: E402
from lblkit.holes import HolesConfig, find_holes, source_graph  # noqa: E402
from lblkit.sheaf.core import _ancestors  # noqa: E402

OUT = HERE / "results"
SCORES = ROOT / "eval" / "scores"
ALPHA = 0.1
BASE = HolesConfig()
VARIANTS = {
    "coverage_holes": BASE,
    "field=raw": replace(BASE, field="raw"),
    "search=balls": replace(BASE, search="balls"),
    "null=permute": replace(BASE, null="permute"),
    "graph=text only": replace(BASE, use_tree=False),
    "graph=tree only": replace(BASE, use_text=False),
}


# ----------------------------------------------------------------------------- cases


def _decoys(tgt: pl.DataFrame, removed: set[str]) -> pl.DataFrame:
    dec = []
    for r in tgt.filter(pl.col("clause_id").is_in(list(removed))).iter_rows(named=True):
        for f in L._FLIPS:
            nt = f(r["text"])
            if nt and nt != r["text"]:
                dec.append({"clause_id": r["clause_id"] + "#decoy", "text": nt})
                break
    return pl.DataFrame(dec, schema={"clause_id": pl.Utf8, "text": pl.Utf8}) if dec else tgt.clear().select("clause_id", "text")


def topic_groups(d: D.LinkData, lo: int = 3, hi: int | None = None) -> list[tuple[str, set[str], set[str]]]:
    """Target branches (id prefix -> targets under it) whose deletion leaves lo..hi sources with no
    right target. Returns (prefix, targets, orphaned sources)."""
    m = d.gold.select("source_id", "target_id")
    nsrc = m["source_id"].n_unique()
    hi = hi or max(lo + 1, nsrc // 6)
    tids = d.tgt["clause_id"].to_list()
    under: dict[str, set[str]] = {}
    for t in tids:
        for a in _ancestors(t)[:-1]:  # proper prefixes only: a branch, not a leaf
            under.setdefault(a, set()).add(t)
    tg = {s: set(g["target_id"]) for (s,), g in m.group_by("source_id")}
    out = []
    for pre, ts in under.items():
        if len(ts) == len(tids):
            continue
        orphan = {s for s, g in tg.items() if g and g <= ts}
        if lo <= len(orphan) <= hi:
            out.append((pre, ts, orphan))
    # keep the smallest branch per orphan set (a parent with the same orphans adds nothing)
    best: dict[frozenset, tuple] = {}
    for pre, ts, orphan in out:
        k = frozenset(orphan)
        if k not in best or len(ts) < len(best[k][1]):
            best[k] = (pre, ts, orphan)
    return sorted(best.values(), key=lambda x: x[0])


def topic_case(d: D.LinkData, tier: str, seed: int):
    rng = random.Random(seed)
    groups = topic_groups(d)
    if not groups:
        return None
    pre, removed, orphan = groups[rng.randrange(len(groups))]
    src, tgt = L.surface(d, "T2" if tier == "T2" else "T0", seed)
    m = d.gold.select("source_id", "target_id")
    nsrc = m["source_id"].n_unique()
    n_h = max(3, min(15, nsrc // 6))
    rest = sorted(set(m["source_id"]) - orphan)
    # missing links: sources whose links vanish while their targets stay
    rest_ok = [s for s in rest if set(m.filter(pl.col("source_id") == s)["target_id"]) - removed]
    hidden = set(rng.sample(rest_ok, min(n_h, len(rest_ok))))
    tgt_e = tgt.filter(~pl.col("clause_id").is_in(list(removed)))
    if tier == "T4":
        tgt_e = pl.concat([tgt_e.select("clause_id", "text"), _decoys(tgt, removed)])
    m_e = m.filter(~pl.col("source_id").is_in(list(hidden)) & ~pl.col("target_id").is_in(list(removed)))
    truth = {s: set(g["target_id"]) - removed for (s,), g in m.group_by("source_id")}
    gaps = {s for s, t in truth.items() if not t}
    parent = pre.rsplit("/", 1)[0] if "/" in pre else pre
    return dict(src=src.select("clause_id", "text"), tgt=tgt_e.select("clause_id", "text"), m=m_e, truth=truth,
                gaps=gaps, topic=orphan & gaps, prefix=pre, parent=parent)


def scattered_case(d: D.LinkData, tier: str, seed: int):
    nsrc = d.gold["source_id"].n_unique()
    n_h = max(3, min(15, nsrc // 6))
    src, tgt_e, m_e, truth = L.uncovered_setup(d, tier, seed, n_h, n_h)
    gaps = {s for s, t in truth.items() if not t}
    return dict(src=src.select("clause_id", "text"), tgt=tgt_e.select("clause_id", "text"), m=m_e, truth=truth,
                gaps=gaps, topic=set(), prefix=None, parent=None)


# ----------------------------------------------------------------------------- methods


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def _rewire(A: np.ndarray, seed: int) -> np.ndarray:
    perm = np.random.default_rng(seed + 7919).permutation(A.shape[0])
    return A[np.ix_(perm, perm)]


def run_ours(case, cfg: HolesConfig, seed: int, graph=None):
    t0 = time.perf_counter()
    r = find_holes(case["src"], case["tgt"], case["m"], replace(cfg, seed=seed), graph=graph)
    c = r.clauses.filter(~pl.col("linked"))
    regions = [(set(h["members"]), h["q"], h["shore"]) for h in r.holes.sort(["q", "stat"], descending=[False, True]).iter_rows(named=True)]
    return dict(ids=c["source_id"].to_list(), score=c["e"].to_numpy(), flag=c["flag"].to_numpy(),
                members=c["in_hole"].to_numpy(), regions=regions, seconds=time.perf_counter() - t0)


def run_baselines(case, seed: int):
    from lblkit.gaps import audit
    from lblkit.twosample import compare
    from lblkit.twosample.api import gap_ledger

    out = {}
    src, tgt, m = case["src"], case["tgt"], case["m"]
    ours = find_holes(src, tgt, m, replace(BASE, n_perm=1, seed=seed))  # field and per-clause q, no search
    c = ours.clauses.filter(~pl.col("linked"))
    ids = c["source_id"].to_list()
    unc = {f.source[0]: f for f in audit(src, tgt, m, checks=("uncovered",), alpha=ALPHA, seed=seed).findings
           if f.kind == "uncovered"}
    out["conformal"] = dict(ids=ids, score=np.array([1 - unc[i].evidence["p"] if i in unc else 0.0 for i in ids]),
                            flag=np.array([unc[i].label == "likely_gap" if i in unc else False for i in ids]))
    out["1-max_sim"] = dict(ids=ids, score=-c["best_sim"].to_numpy(), flag=None)
    led = gap_ledger(src, tgt, m, q=ALPHA, weighted="concept", seed=seed)
    by = {f.source[0]: f for f in led.findings}
    sc = np.array([-np.log(max(by[i].evidence["p"], 1e-12) / max(by[i].evidence["weight"], 1e-12)) if i in by else 0.0 for i in ids])
    out["concept_weighted_bh"] = dict(ids=ids, score=sc, flag=np.array([by[i].label == "likely_gap" if i in by else False for i in ids]))
    # regions from the baselines
    A = source_graph(src, BASE)
    idx = {s: i for i, s in enumerate(src["clause_id"].to_list())}
    fl = [s for s, f in zip(ids, out["conformal"]["flag"]) if f]
    comps, seen = [], set()
    for s in fl:
        if s in seen:
            continue
        stack, comp = [s], set()
        while stack:
            v = stack.pop()
            if v in seen:
                continue
            seen.add(v)
            comp.add(v)
            for u in np.flatnonzero(A[idx[v]]):
                us = src["clause_id"][int(u)]
                if us in fl and us not in seen:
                    stack.append(us)
        comps.append(comp)
    comps.sort(key=lambda s: -len(s))
    big = [s for s in comps if len(s) >= 2]
    inr = set().union(*big) if big else set()
    out["flags->components"] = dict(regions=[(s, 0.0, []) for s in big], ids=ids, members=np.array([i in inr for i in ids]))
    res = audit(src, tgt, m, checks=("jsm",), alpha=ALPHA, seed=seed)
    jsm = sorted((f for f in res.findings if f.kind == "gap_pattern"), key=lambda f: -len(f.source))
    out["jsm_gap_pattern"] = dict(regions=[(set(f.source), 0.0, []) for f in jsm if len(f.source) >= 2])
    tw = compare(src, tgt, seed=seed)
    thin = sorted((f for f in tw.findings if f.kind == "thin_region" and f.source), key=lambda f: -f.score)
    out["mmd_thin_region"] = dict(regions=[(set(f.source), f.evidence.get("adjusted_p") if f.evidence.get("adjusted_p") is not None else 1.0, [])
                                           for f in thin if len(f.source) >= 2])
    return out


# ----------------------------------------------------------------------------- scoring one case


def clause_rows(case, name, r, base):
    if r.get("score") is None:
        return []
    y = np.array([s in case["gaps"] for s in r["ids"]])
    rows = [dict(base, method=name, metric="auc_parts", y=y.tolist(), s=np.asarray(r["score"], float).tolist())]
    if r.get("flag") is not None:
        f = np.asarray(r["flag"], bool)
        rows.append(dict(base, method=name, metric="flags", tp=int((f & y).sum()), fp=int((f & ~y).sum()), pos=int(y.sum())))
    return rows


def member_rows(case, name, r, base):
    """Clauses inside a flagged region, scored as if each were flagged (a place to look, not a verdict)."""
    if r.get("members") is None:
        return []
    y = np.array([s in case["gaps"] for s in r["ids"]])
    f = np.asarray(r["members"], bool)
    return [dict(base, method=name, metric="members", tp=int((f & y).sum()), fp=int((f & ~y).sum()), pos=int(y.sum()))]


def region_rows(case, name, regions, base, flagged_all: bool):
    topic = case["topic"]
    rows = []
    flagged = [(s, q, sh) for s, q, sh in regions if flagged_all or q <= ALPHA]
    if topic:
        first = regions[0][0] if regions else set()
        hit = _jaccard(first, topic) >= 0.5
        found = any(_jaccard(s, topic) >= 0.5 for s, _, _ in flagged)
        bad = sum(1 for s, _, _ in flagged if len(s & case["gaps"]) < len(s) / 2)
        rows.append(dict(base, method=name, metric="hole_hit", value=float(hit)))
        rows.append(dict(base, method=name, metric="hole_found", value=float(found)))
        rows.append(dict(base, method=name, metric="region_flags", bad=bad, n=len(flagged)))
        if base["tier"] in ("T0", "T2") and regions and regions[0][2] is not None and case["parent"]:
            sh = regions[0][2][:3]
            ok = any(case["parent"] in _ancestors(t) for t in sh)
            rows.append(dict(base, method=name, metric="shore_hit", value=float(ok)))
    else:
        bad = sum(1 for s, _, _ in flagged if len(s & case["gaps"]) < len(s) / 2)
        rows.append(dict(base, method=name, metric="false_regions", value=float(bad)))
        rows.append(dict(base, method=name, metric="region_flags", bad=bad, n=len(flagged)))
    return rows


def evaluate(datasets, seeds, tiers=("T0", "T2", "T4"), setups=("topic", "scattered"), variants=VARIANTS,
             baselines=True, kill=True, log=print):
    raw = []
    for d in datasets:
        for setup in setups:
            for tier in tiers:
                for seed in seeds:
                    case = topic_case(d, tier, seed) if setup == "topic" else scattered_case(d, tier, seed)
                    if case is None:
                        continue
                    base = dict(dataset=d.name, setup=setup, tier=tier, seed=seed)
                    for name, cfg in variants.items():
                        r = run_ours(case, cfg, seed)
                        raw += clause_rows(case, name, r, base)
                        raw += member_rows(case, name, r, base)
                        raw += region_rows(case, name, r["regions"], base, flagged_all=False)
                        raw.append(dict(base, method=name, metric="seconds", value=r["seconds"]))
                    if kill:
                        A = source_graph(case["src"], BASE)
                        r = run_ours(case, BASE, seed, graph=_rewire(A, seed))
                        raw += clause_rows(case, "kill: rewired graph", r, base)
                        raw += region_rows(case, "kill: rewired graph", r["regions"], base, flagged_all=False)
                    if baselines:
                        for name, r in run_baselines(case, seed).items():
                            raw += clause_rows(case, name, r, base)
                            raw += member_rows(case, name, r, base)
                            if "regions" in r:
                                fa = name in ("flags->components", "jsm_gap_pattern")
                                raw += region_rows(case, name, [(s, q, None) for s, q, _ in r["regions"]], base, flagged_all=fa)
                    log(f"{d.name} {setup} {tier} seed {seed}: gaps {len(case['gaps'])} topic {len(case['topic'])}")
    return raw


# ----------------------------------------------------------------------------- summary


def summarise(raw: list[dict]) -> pl.DataFrame:
    out = []
    keys = {}
    for r in raw:
        keys.setdefault((r["dataset"], r["setup"], r["tier"], r["method"], r["metric"]), []).append(r)
    for (ds, setup, tier, meth, metric), rs in keys.items():
        row = dict(dataset=ds, setup=setup, tier=tier, method=meth)
        if metric == "auc_parts":
            y = np.concatenate([np.array(r["y"], bool) for r in rs])
            s = np.concatenate([np.array(r["s"], float) for r in rs])
            if y.all() or not y.any():
                continue
            v, lo, hi = auc_ci(s, y)
            out.append(dict(row, metric="auc", value=v, lo=lo, hi=hi, n=len(y)))
        elif metric == "flags":
            tp = np.array([r["tp"] for r in rs], float)
            fp = np.array([r["fp"] for r in rs], float)
            pos = np.array([r["pos"] for r in rs], float)
            v, lo, hi = ratio_ci(tp, pos)
            out.append(dict(row, metric="recall", value=v, lo=lo, hi=hi, n=int(pos.sum())))
            if (tp + fp).sum() > 0:
                v, lo, hi = ratio_ci(fp, tp + fp)
                out.append(dict(row, metric="fdp", value=v, lo=lo, hi=hi, n=int((tp + fp).sum())))
        elif metric == "members":
            tp = np.array([r["tp"] for r in rs], float)
            fp = np.array([r["fp"] for r in rs], float)
            pos = np.array([r["pos"] for r in rs], float)
            v, lo, hi = ratio_ci(tp, pos)
            out.append(dict(row, metric="member_recall", value=v, lo=lo, hi=hi, n=int(pos.sum())))
            if (tp + fp).sum() > 0:
                v, lo, hi = ratio_ci(fp, tp + fp)
                out.append(dict(row, metric="member_fdp", value=v, lo=lo, hi=hi, n=int((tp + fp).sum())))
        elif metric == "region_flags":
            bad = np.array([r["bad"] for r in rs], float)
            n = np.array([r["n"] for r in rs], float)
            if n.sum() > 0:
                v, lo, hi = ratio_ci(bad, n)
                out.append(dict(row, metric="region_fdp", value=v, lo=lo, hi=hi, n=int(n.sum())))
        else:
            v, lo, hi = mean_ci(np.array([r["value"] for r in rs], float))
            out.append(dict(row, metric=metric, value=v, lo=lo, hi=hi, n=len(rs)))
    return pl.DataFrame(out)


def write_card(summ: pl.DataFrame, seeds: int) -> Path:
    from lblkit import __version__
    from lblkit.methods import get

    m = get("coverage_holes")
    rows = []
    for r in summ.iter_rows(named=True):
        rows.append(dict(component="holes" if r["setup"] == "topic" else "uncovered",
                         check=("missing topic (a target branch deleted)" if r["setup"] == "topic"
                                else "lone gaps vs missing links (no topic hole)"),
                         dataset=r["dataset"], tier=r["tier"], variant=r["setup"], method=r["method"], metric=r["metric"],
                         value=r["value"], lo=r["lo"], hi=r["hi"], chance=0.5 if r["metric"] == "auc" else None,
                         n=int(r["n"]), gate=None, passed=None, note="", is_method=r["method"] == "coverage_holes"))
    card = {"schema": "lblkit.method-score/v1", "method": m.name, "kind": m.kind, "status": m.status,
            "summary": m.summary, "reference": m.reference, "lblkit_version": __version__, "seeds": seeds,
            "datasets": sorted({r["dataset"] for r in rows}),
            "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "python -m eval.suite.holes (target branches deleted, and lone gaps, in NIST and CFTC-EU)",
            "rows": rows}
    SCORES.mkdir(parents=True, exist_ok=True)
    path = SCORES / "coverage_holes.json"
    path.write_text(json.dumps(card, indent=1, default=float) + "\n")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--datasets", default="nist,cftc_units,cftc_clause")
    ap.add_argument("--no-baselines", action="store_true")
    a = ap.parse_args(argv)
    names = ("nist",) if a.dev else tuple(a.datasets.split(","))
    seeds = list(range(100, 105)) if a.dev else list(range(2 if a.quick else a.seeds))
    datasets = D.link_datasets(names)
    raw = evaluate(datasets, seeds, baselines=not a.no_baselines)
    summ = summarise(raw)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_dev" if a.dev else ("_quick" if a.quick else "")
    summ.write_csv(OUT / f"holes{tag}.csv")
    with pl.Config(tbl_rows=400, tbl_cols=16):
        print(summ.filter(pl.col("metric").is_in(["auc", "hole_hit", "hole_found", "region_fdp", "recall", "fdp", "member_recall", "member_fdp", "false_regions", "shore_hit"]))
              .pivot(on="metric", index=["dataset", "setup", "tier", "method"], values="value"))
    if not a.dev and not a.quick:
        print("wrote", write_card(summ, len(seeds)))
    return summ


if __name__ == "__main__":
    main()
