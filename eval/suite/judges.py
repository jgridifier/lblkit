"""Judge panels that are not independent: can lblkit.judges find the echoes, and does fusing
around them beat plain Dawid-Skene?

    python -m eval.suite.judges                 # full grid, 20 test seeds (about 30 min on 4 cores)
    python -m eval.suite.judges --quick         # 3 seeds, main grid only
    python -m eval.suite.judges --dev           # the tuning seeds (0-9), kept apart from the test seeds

Simulated panels (lblkit.judges.simulate) with known dependence:

    independent       7 independent judges (no dependence: checks the fixes do no harm)
    family_minority   3 agents sharing training data + 4 independent judges
    family_majority   5 agents sharing training data + 3 independent judges (the block can outvote)
    rubber_stamps     4 judges, 3 analysts who copy one of them 85% of the time
    mixed             a family of 3, an analyst copying one of them, 3 independent, one more copier

crossed with judge accuracy (hard: 0.60-0.75, easy: 0.75-0.90 sensitivity and specificity) and
decoys (none, 40 as tricky as real wrong links). Stress rows: 20 and 80 decoys, decoys that are
easier than real wrong links (families fooled 30% as often), judges who vote on only 60% of items.

Detection: AUC over judge pairs (truly dependent vs not; chance 0.5), and the precision and
recall of each test's flags (chance precision = share of pairs that are dependent).
Fusion, on the real (non-decoy) items: accuracy, expected calibration error of P(right), Brier
score, and "block wins": among items where a dependent block was wrong together while most of
the other judges were right, the share the method got wrong.

The default settings of lblkit.judges.fuse were chosen on the dev seeds (0-9, hard judges); every
number reported comes from the test seeds (1000+), which were not looked at while tuning.

Writes eval/suite/results/judges.csv (summary with 95% bootstrap intervals over panels) and
judges_raw.parquet (one row per panel x method x metric).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from eval.suite.stats import mean_ci  # noqa: E402
from lblkit.judges import (SCENARIOS, as_panel, bvr, copy_detect, crowdkit_aggregate, decoy_coaccept,  # noqa: E402
                           fuse, have_crowdkit, majority, simulate, structure)
from lblkit.judges import ds  # noqa: E402
from lblkit.judges.data import MISSING  # noqa: E402

OUT = ROOT / "eval" / "suite" / "results"
SCORES = ROOT / "eval" / "scores"
ACC = {"hard": (0.60, 0.75), "easy": (0.75, 0.90)}
N_ITEMS, WRONG_RATE = 300, 0.3
N_GOLD = 30
DETECTOR_SCORE = {"decoy": "decoy", "bvr": "bvr", "copy": "copy", "structure": "structure"}

# fusion variants scored; the first is lblkit's default
FUSIONS = {
    "fuse (default)": dict(),
    "fuse, down-weight": dict(strategy="downweight"),
    "fuse, all four tests": dict(detectors=("decoy", "bvr", "copy", "structure"), combine=("decoy", "decoy_or_two")),
    "fuse, any test": dict(detectors=("decoy", "bvr", "copy"), combine="any", rounds=2),
}


def conditions(full: bool):
    main = [dict(scenario=s, acc=a, n_decoys=d, hardness=1.0, coverage=1.0, group="main")
            for s in SCENARIOS for a in ACC for d in (0, 40)]
    if not full:
        return main
    stress = []
    for s in ("family_majority", "mixed", "rubber_stamps"):
        for d in (20, 80):
            stress.append(dict(scenario=s, acc="hard", n_decoys=d, hardness=1.0, coverage=1.0, group="decoys"))
        stress.append(dict(scenario=s, acc="hard", n_decoys=40, hardness=0.3, coverage=1.0, group="easy decoys"))
        stress.append(dict(scenario=s, acc="hard", n_decoys=40, hardness=1.0, coverage=0.6, group="sparse votes"))
    return main + stress


def _auc(s, y):
    s = np.nan_to_num(np.asarray(s, float), nan=-np.inf)
    y = np.asarray(y, bool)
    if y.all() or not y.any():
        return float("nan")
    pos, neg = s[y], s[~y]
    return float(((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])).mean())


def _ece(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def block_items(panel, y, blocks):
    """Items where some dependent block (>= 2 judges) voted unanimously wrong while most of the
    remaining judges voted right."""
    idx = {j: k for k, j in enumerate(panel.judges)}
    out = np.zeros(panel.n_items, bool)
    for b in blocks:
        if len(b) < 2:
            continue
        cols = [idx[j] for j in b]
        rest = [k for k in range(panel.n_judges) if k not in cols]
        B = panel.V[:, cols]
        R = panel.V[:, rest]
        voted = (B != MISSING).all(1)
        wrong = voted & (B == (1 - y)[:, None]).all(1)
        rv = R != MISSING
        right_share = np.where(rv, R == y[:, None], False).sum(1) / np.maximum(rv.sum(1), 1)
        out |= wrong & (right_share > 0.5)
    return out


def run_one(cond: dict, seed: int, n_boot: int = 49, crowdkit: bool = True) -> list[dict]:
    sp = simulate(SCENARIOS[cond["scenario"]], n_items=N_ITEMS, wrong_rate=WRONG_RATE, n_decoys=cond["n_decoys"],
                  acc=ACC[cond["acc"]], decoy_hardness=cond["hardness"], coverage=cond["coverage"], seed=seed)
    p = as_panel(sp.votes)
    y = np.array([sp.truth[i] for i in p.items], np.int8)
    real = ~p.decoy
    key = dict(cond, seed=seed)
    rows = []

    def add(component, method, metric, value, **extra):
        rows.append(dict(key, component=component, method=method, metric=metric, value=float(value), **extra))

    # ---- detection, each test on its own
    pairs = [(a, b) for i, a in enumerate(p.judges) for b in p.judges[i + 1:]]
    lab = np.array([frozenset(x) in sp.dependent for x in pairs])
    add("detect", "chance", "auc", 0.5)
    add("detect", "chance", "precision", lab.mean())
    tests = {}
    if cond["n_decoys"]:
        t = decoy_coaccept(sp.votes)
        tests["decoy co-acceptance"] = (t, -np.log10(t["p_value"].to_numpy().clip(1e-300)), t["flagged"].to_numpy())
    f = ds.fit(p.V, p.known)
    t = bvr(sp.votes, n_boot=n_boot, seed=seed, fit=f)
    tests["leftover agreement (BVR)"] = (t, t["bvr"].to_numpy(), t["flagged"].to_numpy())
    t = copy_detect(sp.votes, fit=f)
    tests["copy detection"] = (t, t["log_bf"].to_numpy(), t["flagged"].to_numpy())
    t = structure(sp.votes)
    tests["learned structure"] = (t, t["strength"].to_numpy(), t["flagged"].to_numpy())
    for name, (t, score, flag) in tests.items():
        tl = np.array([frozenset(x) in sp.dependent for x in t.select("judge_a", "judge_b").iter_rows()])
        if len(tl) == 0:
            continue
        add("detect", name, "auc", _auc(score, tl))
        if flag.any():
            add("detect", name, "precision", tl[flag].mean())
        if tl.any():
            add("detect", name, "recall", flag[tl].mean())
        add("detect", name, "false flags", (~tl & flag).sum() / max(1, (~tl).sum()))

    rows.extend(dict(key, **r) for r in _direction(sp, tests["copy detection"][0]))

    # ---- fusion
    blk = block_items(p, y, sp.blocks)
    preds: dict[str, np.ndarray] = {
        "majority vote": majority(sp.votes)["p_right"].to_numpy(),
        "Dawid-Skene": ds.fit(p.V).post,
    }
    if cond["n_decoys"]:
        preds["Dawid-Skene + decoys"] = ds.fit(p.V, p.known).post
    if crowdkit and have_crowdkit():
        votes_real = sp.votes
        for m, label in (("ck_ds", "crowd-kit Dawid-Skene"), ("ck_glad", "crowd-kit GLAD"), ("ck_mace", "crowd-kit MACE")):
            try:
                preds[label] = crowdkit_aggregate(votes_real, m, seed=seed)["p_right"].to_numpy()
            except Exception:  # an aggregator that fails to converge is scored as missing
                pass
    groups_found = {}
    for name, kw in FUSIONS.items():
        r = fuse(sp.votes, n_boot=n_boot, seed=seed, **kw)
        preds[name] = r.fit.post
        groups_found[name] = r.groups
    oracle = [b for b in sp.blocks if len(b) > 1]
    preds["fuse, true groups (ceiling)"] = fuse(sp.votes, groups=oracle).fit.post
    rng = np.random.default_rng(seed + 7)
    gold_idx = rng.choice(np.nonzero(real)[0], N_GOLD, replace=False)
    gold = pl.DataFrame({"item_id": [p.items[i] for i in gold_idx], "truth": y[gold_idx].astype(int)})
    preds[f"fuse + {N_GOLD} checked links"] = fuse(sp.votes, gold, n_boot=n_boot, seed=seed).fit.post
    score_mask = real.copy()
    score_mask[gold_idx] = False  # checked links are not scored, for every method
    for name, pr in preds.items():
        m = score_mask
        add("fuse", name, "accuracy", ((pr[m] >= 0.5) == y[m]).mean())
        add("fuse", name, "ece", _ece(pr[m], y[m]))
        add("fuse", name, "brier", np.mean((pr[m] - y[m]) ** 2))
        bm = blk & m
        if bm.any():
            add("fuse", name, "block wins", ((pr[bm] >= 0.5) != y[bm]).mean())
    # did the default find the right groups?
    found = {frozenset(x) for g in groups_found["fuse (default)"] for x in _pairs(g)}
    true = sp.dependent
    if true:
        add("groups", "fuse (default)", "recall", len(found & true) / len(true))
    add("groups", "fuse (default)", "false pairs", len(found - true) / max(1, len(lab) - len(true)))
    return rows


def _direction(sp, t: pl.DataFrame) -> list[dict]:
    """Copy detection's 'who copied whom' on the true copy pairs it flagged."""
    calls = []
    for r in t.filter(pl.col("flagged")).iter_rows(named=True):
        a, b = r["judge_a"], r["judge_b"]
        for stamp, src in ((a, b), (b, a)):
            if sp.copies.get(stamp) == src:
                calls.append("right" if r["copier"] == stamp else ("unclear" if r["copier"] == "unclear" else "wrong"))
    if not calls:
        return []
    return [dict(component="direction", method="copy detection", metric=f"copier named {k}", value=float(np.mean([c == k for c in calls])))
            for k in ("right", "wrong", "unclear")]


def direction_only(cond: dict, seed: int) -> list[dict]:
    sp = simulate(SCENARIOS[cond["scenario"]], n_items=N_ITEMS, wrong_rate=WRONG_RATE, n_decoys=cond["n_decoys"],
                  acc=ACC[cond["acc"]], decoy_hardness=cond["hardness"], coverage=cond["coverage"], seed=seed)
    p = as_panel(sp.votes)
    t = copy_detect(sp.votes, fit=ds.fit(p.V, p.known))
    return [dict(cond, seed=seed, **r) for r in _direction(sp, t)]


def _dir_job(args):
    return direction_only(*args)


def _pairs(g):
    return [(a, b) for i, a in enumerate(g) for b in g[i + 1:]]


def _job(args):
    cond, seed, ck = args
    return run_one(cond, seed, crowdkit=ck)


def summarise(raw: pl.DataFrame) -> pl.DataFrame:
    keys = ["group", "scenario", "acc", "n_decoys", "hardness", "coverage", "component", "method", "metric"]
    out = []
    for k, g in raw.group_by(keys, maintain_order=True):
        v = g["value"].drop_nans().to_numpy()
        mean, lo, hi = mean_ci(v, seed=0)
        out.append(dict(zip(keys, k), mean=mean, lo=lo, hi=hi, n=len(v)))
    return pl.DataFrame(out)


CARD_TESTS = {"decoy_coaccept": "decoy co-acceptance", "bvr_residual": "leftover agreement (BVR)",
              "copy_detection": "copy detection", "dependency_structure": "learned structure"}
CARD_FUSE = ["majority vote", "Dawid-Skene", "Dawid-Skene + decoys", "fuse (default)", "fuse, true groups (ceiling)"]


def write_cards(summ: pl.DataFrame, seeds: int, scores_dir: Path = SCORES) -> list[Path]:
    """Score cards (lblkit.method-score/v1) for the five judge plug-ins, from the test-seed summary,
    so the method pages show these numbers like every other plug-in."""
    from datetime import datetime, timezone

    from lblkit import __version__
    from lblkit.methods import get

    d = summ.filter(pl.col("group") == "main").with_columns(
        (pl.col("acc") + " judges, " + pl.when(pl.col("n_decoys") > 0).then(pl.col("n_decoys").cast(str) + " decoys")
         .otherwise(pl.lit("no decoys"))).alias("setting"))
    written = []
    for name in [*CARD_TESTS, "dependence_aware_fusion"]:
        m = get(name)
        if name in CARD_TESTS:
            sub = d.filter((pl.col("component") == "detect") & pl.col("method").is_in([CARD_TESTS[name], "chance"])
                           & pl.col("metric").is_in(["auc", "precision", "recall"]) & (pl.col("scenario") != "independent"))
            check, mine = "finds dependent judge pairs", CARD_TESTS[name]
        else:
            sub = d.filter((pl.col("component") == "fuse") & pl.col("method").is_in(CARD_FUSE)
                           & pl.col("metric").is_in(["accuracy", "block wins", "ece"]))
            check, mine = "fused verdicts on simulated judge panels", "fuse (default)"
        chance = {(r["scenario"], r["setting"], r["metric"]): r["mean"]
                  for r in sub.filter(pl.col("method") == "chance").iter_rows(named=True)}
        rows = [dict(component="judges", check=check, dataset=r["scenario"], tier=r["setting"], variant="",
                     method=r["method"], metric=r["metric"], value=r["mean"], lo=r["lo"], hi=r["hi"],
                     chance=chance.get((r["scenario"], r["setting"], r["metric"])), n=int(r["n"]), gate=None, passed=None,
                     note="", is_method=r["method"] == mine)
                for r in sub.filter(pl.col("method") != "chance").iter_rows(named=True)]
        card = {"schema": "lblkit.method-score/v1", "method": name, "kind": m.kind, "status": m.status,
                "summary": m.summary, "reference": m.reference, "lblkit_version": __version__, "seeds": seeds,
                "datasets": sorted({r["dataset"] for r in rows}), "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source": "python -m eval.suite.judges (simulated judge panels, test seeds)", "rows": rows}
        scores_dir.mkdir(parents=True, exist_ok=True)
        path = scores_dir / f"{name}.json"
        path.write_text(json.dumps(card, indent=1, default=float) + "\n")
        written.append(path)
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dev", action="store_true", help="use the tuning seeds 0-9 instead of the test seeds")
    ap.add_argument("--crowdkit-seeds", type=int, default=10,
                    help="run the (slow) crowd-kit baselines on the main grid for this many seeds only")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--direction", action="store_true", help="only (re)score copy direction and merge it into judges.csv")
    ap.add_argument("--cards", action="store_true", help="only rewrite the score cards from an existing judges.csv")
    a = ap.parse_args(argv)
    n = 3 if a.quick else a.seeds
    if a.direction:
        jobs = [(c, s) for c in conditions(False) if c["scenario"] in ("rubber_stamps", "mixed")
                for s in range(1000, 1000 + n)]
        with ProcessPoolExecutor(a.workers) as ex:
            rows = [r for rr in ex.map(_dir_job, jobs) for r in rr]
        new = summarise(pl.DataFrame(rows, infer_schema_length=None))
        path = a.out / "judges.csv"
        old = pl.read_csv(path, infer_schema_length=None).filter(pl.col("component") != "direction")
        pl.concat([old, new.select(old.columns)], how="vertical_relaxed").write_csv(path)
        print(new.select("scenario", "acc", "n_decoys", "mean", "lo", "hi", "n"))
        return new
    if a.cards:
        summ = pl.read_csv(a.out / "judges.csv", infer_schema_length=None)
        for p in write_cards(summ, int(summ.filter(pl.col("group") == "main")["n"].max())):
            print("wrote", p)
        return summ
    seeds = list(range(10)) if a.dev else list(range(1000, 1000 + n))
    ck = set(seeds[: a.crowdkit_seeds]) if not a.dev else set()
    jobs = [(c, s, s in ck and c["group"] == "main") for c in conditions(not a.quick) for s in seeds]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(_job, jobs, chunksize=2)):
            rows.extend(r)
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(jobs)} panels, {time.time() - t0:.0f}s", flush=True)
    raw = pl.DataFrame(rows, infer_schema_length=None)
    a.out.mkdir(parents=True, exist_ok=True)
    tag = "_dev" if a.dev else ""
    raw.write_parquet(a.out / f"judges_raw{tag}.parquet")
    summ = summarise(raw)
    summ.write_csv(a.out / f"judges{tag}.csv")
    print(f"{len(jobs)} panels in {time.time() - t0:.0f}s -> {a.out / f'judges{tag}.csv'}")
    if not a.dev and not a.quick and a.out == OUT:
        for p in write_cards(summ, n):
            print("wrote", p)
    return summ


if __name__ == "__main__":
    main()
