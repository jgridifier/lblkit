"""Score lblkit on the held-out cross-domain pairs (build them first with build.py).

    python benchmarks/cross_domain/run.py --part core --seeds 3      # shared tiers T0-T5 + real tiers
    python benchmarks/cross_domain/run.py --part methods --seeds 3   # every registered method with an eval hook
    python benchmarks/cross_domain/run.py --part ot|gw|recapture     # the harnesses of the "other" kind
    python benchmarks/cross_domain/run.py --summary                  # merge parts -> results/

Nothing here was tuned: every lblkit default, threshold and calibration is used as shipped, and
none of these documents was looked at while any method was built. The score of today's default
(tfidf_word retrieval, the lblkit_weak+context link check, lblkit_conformal for gaps) is the
yardstick every other method is compared with.

Real tiers (truth the publisher gives, not perturbations we made):
  R1 real gaps     sources the publisher says have no counterpart (ATT&CK techniques CTID marked
                   non_mappable; DoD-unique DFARS sections) mixed with linked sources whose links we
                   hide. Can lblkit tell a true gap from a missing link? AUC, FDP and recall of the
                   likely-gap calls at alpha 0.1.
  R2 retracted     links CTID published for ATT&CK 10.1/12.1/14.1 and removed by 16.1, put back in
                   the 16.1 mapping. Are the retracted links ranked as more likely wrong? AUC; also
                   without the two bulk removals (CA-8 and SR-6), which were policy changes.
  T5 calibration   Venn-Abers fitted on NIST 800-171 -> 800-53 (in-domain for today's users), ECE on
                   each new pair.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from eval.suite import board as B  # noqa: E402
from eval.suite import data as D  # noqa: E402
from eval.suite import links as L  # noqa: E402
from eval.suite import stats  # noqa: E402
from eval.suite.methods import similarity  # noqa: E402
from lblkit.gaps import audit  # noqa: E402

RES = HERE / "results"
PARTS = Path(os.environ.get("XD_PARTS") or RES / "parts")  # suite.py --quick writes elsewhere
NAMES = D.XDOMAIN


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- real tiers


def real_gaps(b: B.Board, d: D.LinkData, seeds: int, n_max: int = 60):
    gap_src = d.notes.get("gap_src")
    if gap_src is None or gap_src.height == 0:
        return
    Y, C, F, M = [], [], [], []
    for seed in range(seeds):
        rng = random.Random(seed + 500)
        linked = sorted(set(d.gold["source_id"].to_list()))
        n = min(n_max, gap_src.height, max(3, len(linked) // 6))
        hidden = set(rng.sample(linked, n))
        gaps = gap_src.sample(n, seed=seed + 500)
        src = pl.concat([d.src, gaps])
        m = d.gold.filter(~pl.col("source_id").is_in(list(hidden)))
        res = audit(src, d.tgt, m, checks=("uncovered",), alpha=0.1, seed=seed)
        S = similarity("tfidf_word", src["text"].to_list(), d.tgt["text"].to_list())
        sidx = {c: i for i, c in enumerate(src["clause_id"].to_list())}
        gset = set(gaps["clause_id"].to_list())
        for f in (f for f in res.findings if f.kind == "uncovered"):
            sid = f.source[0]
            if sid not in gset and sid not in hidden:
                continue
            Y.append(sid in gset)
            C.append(1 - f.evidence["p"])
            F.append(f.label == "likely_gap")
            M.append(-float(S[sidx[sid]].max()))
    y, c, f, mx = map(np.asarray, (Y, C, F, M))
    y, f = y.astype(bool), f.astype(bool)
    v = "publisher's own no-counterpart sources vs linked sources with links hidden"
    b.add(L.COMPONENT_U, "gap vs missing link", d.name, "R1", "lblkit_conformal", "auc", stats.auc_ci(c, y), chance=0.5, n=len(y), variant=v)
    b.add(L.COMPONENT_U, "gap vs missing link", d.name, "R1", "1-max_sim:tfidf_word", "auc", stats.auc_ci(mx, y), chance=0.5, n=len(y), variant=v)
    b.add(L.COMPONENT_U, "likely-gap calls", d.name, "R1", "lblkit_conformal", "fdp",
          stats.ratio_ci((f & ~y).astype(float), f.astype(float)), n=int(f.sum()), variant=v,
          note="no likely-gap calls" if not f.any() else "")
    b.add(L.COMPONENT_U, "likely-gap calls", d.name, "R1", "lblkit_conformal", "recall",
          stats.ratio_ci((f & y).astype(float), y.astype(float)), chance=float(f.mean()) if len(f) else None, n=int(y.sum()), variant=v)


BULK = {"53:ca-8", "53:sr-6"}  # removed from every technique at once: a scope decision, not a fix


def retracted(b: B.Board, d: D.LinkData, seeds: int, scorers=()):
    ret = d.notes.get("retracted")
    if ret is None or ret.height == 0:
        return
    for label, rr in (("all retracted links", ret),
                      ("retracted one by one (CA-8, SR-6 bulk removals left out)", ret.filter(~pl.col("target_id").is_in(list(BULK))))):
        mc = pl.concat([d.gold.with_columns(pl.lit(True).alias("correct")),
                        rr.select("source_id", "target_id").with_columns(pl.lit(False).alias("correct"))])
        y = (~mc["correct"]).to_numpy()
        a, t = d.src["text"].to_list(), d.tgt["text"].to_list()
        Ss = {s: similarity(s, a, t) for s in ("tfidf_word", "tfidf_char", "bm25")}
        cases: dict[str, list] = {}
        for seed in range(seeds):
            for m, sc in L.score_links(d.src, d.tgt, mc, Ss, seed).items():
                cases.setdefault(m, []).append(sc)
        for m in scorers:
            out = m.fn(d.src, d.tgt, mc.select("source_id", "target_id"))
            j = mc.join(out.select("source_id", "target_id", "score"), on=["source_id", "target_id"], how="left")
            cases[m.name] = [j["score"].fill_null(0.0).to_numpy()]
        for m, scs in cases.items():
            sc = np.mean(np.vstack(scs), axis=0)
            b.add(L.COMPONENT_V, "flag wrong links", d.name, "R2", m, "auc", stats.auc_ci(sc, y), chance=0.5,
                  n=int(y.sum()), variant=label)


# ----------------------------------------------------------------------------- parts


def part_core(seeds: int, names):
    lds = D.link_datasets(names)
    nist = D.nist()
    from lblkit.methods import methods

    scorers = [m for m in methods() if m.kind == "link_scorer"]
    for d in lds:
        b = B.Board()
        log(d.name, "retrieve")
        L.retrieve(b, [d], seeds)
        log(d.name, "verify")
        L.verify(b, [d], seeds)
        log(d.name, "uncovered")
        L.uncovered(b, [d], seeds)
        log(d.name, "real gaps / retracted")
        real_gaps(b, d, seeds)
        retracted(b, d, seeds, scorers)
        if nist is not None:
            log(d.name, "calibration fitted on nist")
            L.verify_heldout_calibration(b, nist, d, seeds)
        save(b, f"core_{d.name}")


def capped(d: D.LinkData, n: int) -> D.LinkData:
    if d.gold.height <= n:
        return d
    from dataclasses import replace

    return replace(d, gold=d.gold.sample(n, seed=0).sort("source_id", "target_id"))


def part_methods(seeds: int, names):
    from eval.suite import score as SC
    from lblkit.methods import methods

    lds = D.link_datasets(names)
    nist = D.nist()
    only = set(os.environ.get("XD_METHODS", "").split(",")) - {""}
    for m in methods():
        if m.kind not in SC.RUNNERS or (only and m.name not in only):
            continue
        log("method", m.name)
        b = B.Board()
        sets = ([nist] if (m.kind == "calibrator" and nist is not None) else []) + lds
        if m.kind == "calibrator":  # isotonic fits are quadratic in links: cap each pair at 1,500 links
            sets = [capped(d, 1500) for d in sets]
        SC.RUNNERS[m.kind](b, m, sets, seeds)
        save(b, f"method_{m.name}__{'-'.join(names)}")


def part_other(kind: str, seeds: int, names):
    if kind == "ot":
        from eval.suite import ot

        df = ot.run(seeds, names=tuple(names))
    elif kind == "gw":
        from eval.suite import gw

        df = gw.summarise(gw.run(list(range(seeds)), names=tuple(names)))
    else:
        from eval.suite import recapture

        df = recapture.summarise(pl.DataFrame(recapture.documents(list(range(seeds)), names=tuple(names)), infer_schema_length=None))
    PARTS.mkdir(parents=True, exist_ok=True)
    df.write_parquet(PARTS / f"{kind}__{'-'.join(names)}.parquet")
    log(kind, df.height, "rows")


def save(b: B.Board, tag: str):
    PARTS.mkdir(parents=True, exist_ok=True)
    b.frame().write_parquet(PARTS / f"{tag}.parquet")
    log("saved", tag)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["core", "methods", "ot", "gw", "recapture"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--names", nargs="*", default=list(NAMES))
    a = ap.parse_args(argv)
    if a.part == "core":
        part_core(a.seeds, a.names)
    elif a.part == "methods":
        part_methods(a.seeds, a.names)
    elif a.part:
        part_other(a.part, a.seeds, a.names)


if __name__ == "__main__":
    main()
