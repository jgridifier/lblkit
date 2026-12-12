"""Optimal transport (lblkit.ot) scored on the suite's own mapping checks.

    python -m eval.suite.ot              # seeds 0-2, every check, writes results/ot.csv
    python -m eval.suite.ot --quick      # one seed
    python -m eval.suite.ot --cards      # also write eval/scores/unbalanced_ot.json

Seeds 0-2 only. The transport defaults (OTConfig) were tuned on seeds 100-104, so nothing here
is tuned on what it is scored on; the settings are read from OTConfig, never restated.

What runs: the default configuration ("ot:unbalanced") and each switch alone on top of it:
balanced, partial, breadth marginals, co-cluster mask, fused Gromov-Wasserstein (structure 0.3)
and top-10 sparsity. "ot:unbalanced+breadth" is the registered plug-in `unbalanced_ot`.

    verify      10% of the gold links rewired to a wrong target (tiers T0-T4, T4p, T4b as in
                links.py). Score: 1 - plan mass on the link / the source's fair share. Baselines:
                lblkit_weak, mapping_context, 1 - sim, relative similarity (1 - S_ij / max_j S_ij),
                a popularity prior (target in-degree in the mapping) and judge x prior (similarity
                times in-degree).
    uncovered   links.uncovered_setup: some sources lose their links (missing link), others lose
                their targets (real gap). Score: the unclipped source gap; likely-gap calls from
                align() at alpha 0.1. Baselines: lblkit_conformal, 1 - max sim.
    natural     sources and targets the real mapping never cites (CFTC: 10 EU articles, 43 US
                units; NIST: 859 of 1014 800-53 controls), against those it cites, with the full
                mapping and with none. No planted gap: every CFTC element was found comparable,
                so this stands in for the card's kill test on real gaps.
    retrieve    plan rows as a ranking (no mapping), against tfidf_word.
    kill tests  (1) similarity rows shuffled across sources: the plan should fall to the
                popularity prior (gain <= 0.01); (2) plan against judge x prior, paired; (3) plan
                against the same plan with no competition for targets (tau_b ~ 0) and against
                relative similarity S_ij / max_j S_ij (the controls in benchmarks/ot_dev/link_controls.py).
    runtime     seconds per solve and the backend used.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.suite import board as B  # noqa: E402
from eval.suite import data as D  # noqa: E402
from eval.suite import links as L  # noqa: E402
from eval.suite import stats  # noqa: E402
from eval.suite.methods import similarity  # noqa: E402
from lblkit.gaps import audit  # noqa: E402
from lblkit.ot import OTConfig, align, transport  # noqa: E402

OUT = ROOT / "eval" / "suite" / "results"
SCORES = ROOT / "eval" / "scores"
ALPHA = 0.1
FGW, TOPK = 0.3, 10
PLUGIN = "ot:unbalanced+breadth"  # = lblkit/methods/unbalanced_ot.py
COMPONENT_N, COMPONENT_K, COMPONENT_T = "natural gaps", "kill tests", "runtime"
VERIFY_KEYS = ("T0", "T1", "T2", "T3", "T4", "T4p", "T4b")


def configs() -> dict[str, OTConfig]:
    base = OTConfig()
    cs = [base, replace(base, mode="balanced"), replace(base, mode="partial"), replace(base, marginals="breadth"),
          replace(base, mask="cocluster"), replace(base, structure=FGW), replace(base, topk=TOPK)]
    return {"ot:" + c.tag(): c for c in cs}


# ----------------------------------------------------------------------------- helpers


class Clock:
    """Seconds per solve, backend and convergence, by (dataset, method)."""

    def __init__(self):
        self.runs: dict[tuple[str, str], list[tuple[float, str, bool]]] = {}

    def solve(self, key, cfg, S, **kw):
        t0 = time.perf_counter()
        al = transport(S, cfg, **kw)
        self.add(key, time.perf_counter() - t0, al.backend, al.converged)
        return al

    def add(self, key, secs, backend, converged):
        self.runs.setdefault(key, []).append((secs, backend, bool(converged)))


class Sims:
    """tfidf_word similarities, cached per corpus pair (FGW needs the within-corpus ones too)."""

    def __init__(self):
        self.cache: dict[tuple, np.ndarray] = {}

    def __call__(self, a: pl.DataFrame, b: pl.DataFrame) -> np.ndarray:
        ta, tb = tuple(a["text"].to_list()), tuple(b["text"].to_list())
        k = (hash(ta), hash(tb))
        if k not in self.cache:
            self.cache[k] = similarity("tfidf_word", list(ta), list(tb))
        return self.cache[k]


def _auc(s, y) -> float:
    """Mann-Whitney AUC with mid-ranks for ties."""
    s, y = np.asarray(s, float), np.asarray(y, bool)
    o = np.argsort(s, kind="mergesort")
    ss = s[o]
    r = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_diff_ci(s1, s0, y, seed: int = 0, n_boot: int = stats.N_BOOT):
    """AUC(s1) - AUC(s0) on the same cases, stratified paired bootstrap."""
    s1, s0, y = np.asarray(s1, float), np.asarray(s0, float), np.asarray(y, bool)
    if y.all() or not y.any():
        return float("nan"), float("nan"), float("nan")
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
        d.append(_auc(s1[i], y[i]) - _auc(s0[i], y[i]))
    return _auc(s1, y) - _auc(s0, y), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def priors(S: np.ndarray, si: np.ndarray, ti: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Wrong-link scores that use nothing a transport plan adds: the popularity prior (a link to a
    target the mapping rarely uses is suspect) and judge x prior (similarity times that in-degree)."""
    indeg = np.bincount(ti, minlength=S.shape[1])[ti].astype(float)
    return -indeg, -(S[si, ti] * indeg)


def _idx(df: pl.DataFrame) -> dict[str, int]:
    return {c: i for i, c in enumerate(df["clause_id"].to_list())}


def _kw(cfg: OTConfig, sids, tids, mapping, src, tgt, sims: Sims) -> dict:
    kw = dict(sids=sids, tids=tids, mapping=mapping)
    if cfg.structure:
        kw.update(src_sim=sims(src, src), tgt_sim=sims(tgt, tgt))
    return kw


# ----------------------------------------------------------------------------- verify + kill tests


def verify(board: B.Board, datasets, seeds: int, clock: Clock, sims: Sims, log=print):
    cfgs = configs()
    for d in datasets:
        for key in VERIFY_KEYS:
            surf, mode = L.VERIFY_TIERS[key]
            cases: dict[str, list] = {}
            y_all: list[bool] = []
            for seed in range(seeds):
                rng = random.Random(seed * 17 + 1)  # the same rewiring as links.verify and score._link_scorer
                src, tgt = L.surface(d, surf, seed)
                S = sims(src, tgt)
                sidx, tidx = _idx(src), _idx(tgt)
                mc = L._rewire(d.gold, tgt, d.family, rng, mode, S, sidx)
                m = mc.select("source_id", "target_id")
                si = np.array([sidx[s] for s in mc["source_id"]])
                ti = np.array([tidx[t] for t in mc["target_id"]])
                y_all.extend((~mc["correct"]).to_list())
                res = audit(src, tgt, m, checks=("weak",), seed=seed)
                lt = m.join(res.link_table, on=["source_id", "target_id"], how="left")
                pop, jxp = priors(S, si, ti)
                got = {"lblkit_weak": lt["weak_raw"].to_numpy(), "mapping_context": lt["weak_ctx"].to_numpy(),
                       "1-sim:tfidf_word": -S[si, ti], "relative similarity": 1 - S[si, ti] / np.maximum(S.max(1)[si], 1e-12),
                       "popularity prior": pop, "judge x prior": jxp}
                sids, tids = src["clause_id"].to_list(), tgt["clause_id"].to_list()
                perm = np.random.default_rng(seed + 7).permutation(S.shape[0])
                for name, cfg in cfgs.items():
                    al = clock.solve((d.name, name), cfg, S, **_kw(cfg, sids, tids, m, src, tgt, sims))
                    got[name] = al.link_score(si, ti)
                    if name in ("ot:unbalanced", PLUGIN):
                        # kill test 1: each source gets another's similarity row (only the mapping's shape is left)
                        sh = transport(S[perm], cfg, sids=sids, tids=tids, mapping=m)
                        got[name + " [rows shuffled]"] = sh.link_score(si, ti)
                        # control: targets take any amount of mass, so sources stop competing for them
                        nc = transport(S, replace(cfg, tau_b=1e-6), sids=sids, tids=tids, mapping=m)
                        got[name + " [no competition]"] = nc.link_score(si, ti)
                for k, v in got.items():
                    cases.setdefault(k, []).extend(np.asarray(v, float).tolist())
            y = np.array(y_all, bool)
            var = f"{key}: {L.VARIANT[mode]}" + (" + paraphrased target" if key == "T4p" else "")
            for k, sc in cases.items():
                board.add(L.COMPONENT_V, "flag wrong links", d.name, key, k, "auc", stats.auc_ci(sc, y),
                          chance=0.5, n=len(y), variant=var)
            for name in cfgs:
                board.add(COMPONENT_K, "plan minus judge x prior", d.name, key, name, "auc_gain",
                          auc_diff_ci(cases[name], cases["judge x prior"], y), n=len(y), variant=var,
                          note="drop rule: the plan never beats judge x prior")
                if name + " [no competition]" in cases:
                    for ctl, chk in ((name + " [no competition]", "plan minus no competition"),
                                     ("relative similarity", "plan minus relative similarity")):
                        board.add(COMPONENT_K, chk, d.name, key, name, "auc_gain", auc_diff_ci(cases[name], cases[ctl], y),
                                  n=len(y), variant=var, note="above zero: competition for targets adds something")
                if name + " [rows shuffled]" in cases:
                    g = auc_diff_ci(cases[name + " [rows shuffled]"], cases["popularity prior"], y)
                    board.add(COMPONENT_K, "rows shuffled minus popularity", d.name, key, name, "auc_gain", g,
                              n=len(y), variant=var, note="pass: gain <= 0.01" + ("" if g[0] <= 0.01 else "; failed"))
            log(f"verify {d.name} {key}: " + ", ".join(
                f"{k}={_auc(cases[k], y):.3f}" for k in ("lblkit_weak", "judge x prior", "relative similarity", "ot:unbalanced", PLUGIN,
                                                         PLUGIN + " [no competition]", PLUGIN + " [rows shuffled]")))


# ----------------------------------------------------------------------------- uncovered


def uncovered(board: B.Board, datasets, seeds: int, clock: Clock, sims: Sims, log=print):
    cfgs = configs()
    for d in datasets:
        nsrc = d.gold["source_id"].n_unique()
        n_h = max(3, min(15, nsrc // 6))  # as links.uncovered
        cited = set(d.gold["source_id"].to_list())
        for tier in ("T0", "T1", "T2", "T4"):
            Y, sc, fl = [], {}, {}
            for seed in range(seeds):
                src, tgt_e, m_e, truth = L.uncovered_setup(d, tier, seed, n_h, n_h)
                S = sims(src, tgt_e)
                base = audit(src, tgt_e, m_e, checks=("uncovered",), alpha=ALPHA, seed=seed)  # as links._uncovered_case
                bf = {f.source[0]: f for f in base.findings if f.kind == "uncovered"}
                # sources the real mapping never cites are not planted gaps or planted missing links:
                # they are scored in natural() instead (links._uncovered_case counts them as gaps)
                order = sorted(x for x in bf if x in cited)
                sidx = _idx(src)
                y = np.array([len(truth.get(s, set())) == 0 for s in order], bool)
                Y.append(y)
                sc.setdefault("lblkit_conformal", []).append(np.array([1 - bf[s].evidence["p"] for s in order]))
                fl.setdefault("lblkit_conformal", []).append(np.array([bf[s].label == "likely_gap" for s in order], bool))
                sc.setdefault("1-max_sim:tfidf_word", []).append(np.array([-S[sidx[s]].max() for s in order]))
                for name, cfg in cfgs.items():
                    ss = (sims(src, src), sims(tgt_e, tgt_e)) if cfg.structure else None
                    t0 = time.perf_counter()
                    res = align(src, tgt_e, m_e, cfg, similarity=S, alpha=ALPHA, structure_sims=ss)
                    al = res.alignment
                    clock.add((d.name, name), time.perf_counter() - t0, al.backend, al.converged)
                    by = {f.source[0]: f for f in res.findings if f.kind == "uncovered"}
                    sc.setdefault(name, []).append(np.array([by[s].evidence["unmatched_share"] for s in order]))
                    fl.setdefault(name, []).append(np.array([by[s].label == "likely_gap" for s in order], bool))
            y = np.concatenate(Y)
            var = "deleted targets replaced by meaning-flipped decoys" if tier == "T4" else ""
            if (~y).sum() < 10:
                var = (var + "; " if var else "") + f"only {(~y).sum()} missing-link cases: deleting a gap's targets orphans " \
                    "the other sources that share them, so this tier cannot be read on this corpus pair"
            for k, v in sc.items():
                board.add(L.COMPONENT_U, "gap vs missing link", d.name, tier, k, "auc",
                          stats.auc_ci(np.concatenate(v), y), chance=0.5, n=len(y), variant=var)
            for k, v in fl.items():
                f = np.concatenate(v)
                board.add(L.COMPONENT_U, "likely-gap calls", d.name, tier, k, "fdp",
                          stats.ratio_ci((f & ~y).astype(float), f.astype(float)), n=int(f.sum()), variant=var,
                          note="no likely-gap calls" if not f.any() else "")
                board.add(L.COMPONENT_U, "likely-gap calls", d.name, tier, k, "recall",
                          stats.ratio_ci((f & y).astype(float), y.astype(float)), chance=float(f.mean()),
                          n=int(y.sum()), variant=var)
            log(f"uncovered {d.name} {tier}: " + ", ".join(
                f"{k}={_auc(np.concatenate(sc[k]), y):.3f}"
                for k in ("lblkit_conformal", "1-max_sim:tfidf_word", "ot:unbalanced", PLUGIN)))


# ----------------------------------------------------------------------------- natural gaps


def natural(board: B.Board, datasets, clock: Clock, sims: Sims, log=print):
    for d in datasets:
        src, tgt = d.src, d.tgt
        S = sims(src, tgt)
        sids, tids = src["clause_id"].to_list(), tgt["clause_id"].to_list()
        gold = d.gold.select("source_id", "target_id")
        ys = ~np.isin(sids, gold["source_id"].unique().to_list())
        yt = ~np.isin(tids, gold["target_id"].unique().to_list())
        scores = {"1-max_sim:tfidf_word | ": (-S.max(1), -S.max(0))}
        for name, cfg in configs().items():
            for tag, mp in (("full mapping", gold), ("no mapping", None)):
                al = clock.solve((d.name, name), cfg, S, **_kw(cfg, sids, tids, mp, src, tgt, sims))
                scores[f"{name} | {tag}"] = (al.source_gap, al.target_gap)
        for side, y, j in (("source", ys, 0), ("target", yt, 1)):
            if y.all() or not y.any():
                continue
            for k, v in scores.items():
                name, _, tag = k.partition(" | ")
                note = "capacities come from the same citations: partly circular" \
                    if tag == "full mapping" and "breadth" in name else ""
                board.add(COMPONENT_N, f"uncited vs cited ({side})", d.name, "T0", name, "auc",
                          stats.auc_ci(v[j], y), chance=0.5, n=len(y),
                          variant=f"{side} side, {tag or 'no mapping needed'}; {int(y.sum())} of {len(y)} never cited",
                          note=note)
        log(f"natural {d.name}: uncited sources {int(ys.sum())}/{len(ys)}, targets {int(yt.sum())}/{len(yt)}")


# ----------------------------------------------------------------------------- retrieve


def retrieve(board: B.Board, datasets, seeds: int, clock: Clock, sims: Sims, log=print):
    cfgs = {k: c for k, c in configs().items() if c.marginals == "uniform"}  # breadth needs a mapping
    for d in datasets:
        good = L._gold_sets(d.gold)
        for tier in ("T0", "T1", "T2"):
            rows: dict[str, dict[str, list]] = {}
            chance: dict[str, list] = {"hit@1": [], "hit@3": [], "recall@10": []}
            for seed in range(seeds):
                src, tgt = L.surface(d, tier, seed)
                S = sims(src, tgt)
                sids, tids = src["clause_id"].to_list(), tgt["clause_id"].to_list()
                tidx = _idx(tgt)
                rank = {"tfidf_word": S}
                for name, cfg in cfgs.items():
                    al = clock.solve((d.name, name), cfg, S, **_kw(cfg, sids, tids, None, src, tgt, sims))
                    rank[name] = al.plan
                for i, s in enumerate(sids):
                    g = {tidx[t] for t in good.get(s, ()) if t in tidx}
                    if not g:
                        continue
                    for k in ("hit@1", "hit@3"):
                        chance[k].append(stats.chance_hit_at_k(len(tids), len(g), int(k[-1])))
                    chance["recall@10"].append(stats.chance_recall_at_k(len(tids), len(g), 10))
                    for name, R in rank.items():
                        o = np.lexsort((-S[i], -R[i]))  # plan first, similarity breaks ties (zeros under top-k)
                        r = rows.setdefault(name, {"hit@1": [], "hit@3": [], "recall@10": []})
                        r["hit@1"].append(float(o[0] in g))
                        r["hit@3"].append(float(bool(g & set(o[:3].tolist()))))
                        r["recall@10"].append(len(g & set(o[:10].tolist())) / len(g))
            for name, r in rows.items():
                for k, v in r.items():
                    board.add(L.COMPONENT_R, "rank targets", d.name, tier, name, k, stats.mean_ci(v),
                              chance=float(np.mean(chance[k])), n=len(v), variant="no mapping")
            log(f"retrieve {d.name} {tier}: hit@3 " + ", ".join(
                f"{k}={np.mean(v['hit@3']):.3f}" for k, v in rows.items() if k in ("tfidf_word", "ot:unbalanced")))


# ----------------------------------------------------------------------------- runtime, card, main


def runtime(board: B.Board, clock: Clock):
    for (ds, name), runs in sorted(clock.runs.items()):
        secs = np.array([r[0] for r in runs])
        backends = sorted({r[1] for r in runs})
        conv = sum(r[2] for r in runs)
        board.add(COMPONENT_T, "seconds per solve", ds, "-", name, "seconds",
                  (float(secs.mean()), float(secs.min()), float(secs.max())), n=len(runs),
                  note=f"backend {'/'.join(backends)}; converged {conv}/{len(runs)}")


def write_card(df: pl.DataFrame, seeds: int) -> Path:
    """eval/scores/unbalanced_ot.json in the suite's card format: the plug-in's rows and lblkit's own
    default for each check (the full comparison stays in results/ot.csv)."""
    from lblkit import __version__
    from lblkit.methods import get

    m = get("unbalanced_ot")
    mine = [PLUGIN, "ot:unbalanced"]
    ref = ["lblkit_weak", "lblkit_conformal", "tfidf_word"]
    # retrieve has no mapping, so the plug-in's breadth marginals fall back to uniform: there it is ot:unbalanced
    keep = (pl.col("method").is_in(ref)
            | ((pl.col("method") == PLUGIN) & (pl.col("component") != L.COMPONENT_R))
            | ((pl.col("method") == "ot:unbalanced") & (pl.col("component") == L.COMPONENT_R)))
    sub = df.filter(keep & (pl.col("component") != COMPONENT_N) | (keep & (pl.col("variant").str.contains("no mapping"))))
    sub = sub.with_columns(
        pl.col("method").is_in(mine).alias("is_method"),
        pl.when(pl.col("method").is_in(mine)).then(pl.lit(m.name)).otherwise(pl.col("method")).alias("method"),
        pl.when(pl.col("component") == L.COMPONENT_V).then(pl.col("tier").str.slice(0, 2))
        .otherwise(pl.col("tier")).alias("tier"))
    card = {
        "schema": "lblkit.method-score/v1", "method": m.name, "kind": m.kind, "status": m.status,
        "summary": m.summary, "reference": m.reference, "lblkit_version": __version__, "seeds": seeds,
        "datasets": sorted(set(sub["dataset"])), "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": asdict(OTConfig(marginals="breadth")),
        "rows": [{k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()} for r in sub.to_dicts()],
    }
    SCORES.mkdir(parents=True, exist_ok=True)
    p = SCORES / f"{m.name}.json"
    p.write_text(json.dumps(card, indent=1))
    return p


PARTS = ("verify", "uncovered", "natural", "retrieve")


def run(seeds: int = 3, names=("nist", "cftc_units"), parts=PARTS, log=print) -> pl.DataFrame:
    datasets = D.link_datasets(names)
    if not datasets:
        raise SystemExit("no link datasets found: run python benchmarks/nist_171_53/prepare.py first")
    b, clock, sims = B.Board(), Clock(), Sims()
    if "verify" in parts:
        verify(b, datasets, seeds, clock, sims, log)
    if "uncovered" in parts:
        uncovered(b, datasets, seeds, clock, sims, log)
    if "natural" in parts:
        natural(b, datasets, clock, sims, log)
    if "retrieve" in parts:
        retrieve(b, datasets, seeds, clock, sims, log)
    runtime(b, clock)
    return b.frame()


def main(argv=None):
    ap = argparse.ArgumentParser(description="score lblkit.ot on the suite's mapping checks (seeds 0-2)")
    ap.add_argument("--quick", action="store_true", help="one seed")
    ap.add_argument("--cards", action="store_true", help="also write eval/scores/unbalanced_ot.json")
    ap.add_argument("--only", nargs="*", choices=PARTS, default=None)
    ap.add_argument("--datasets", nargs="*", default=["nist", "cftc_units"])
    a = ap.parse_args(argv)
    seeds = 1 if a.quick else 3
    df = run(seeds, tuple(a.datasets), tuple(a.only) if a.only else PARTS)
    OUT.mkdir(parents=True, exist_ok=True)
    full = not a.quick and not a.only and a.datasets == ["nist", "cftc_units"]
    out = OUT / ("ot.csv" if full else "ot_dev.csv")
    df.write_csv(out)
    print(f"wrote {out} ({df.height} rows)")
    if a.cards and full:
        print("card:", write_card(df, seeds))
    return df


if __name__ == "__main__":
    main()
