"""Benchmark lblkit.gaps on NIST SP 800-171 Rev 3 -> SP 800-53 Rev 5 (official source controls).

The official mapping is the ground truth. We break it in known ways and measure what the
audit finds back:

  E0 clean     audit the untouched official mapping; every weak-link flag is a false alarm.
  E1 gaps      hide the links of 15 requirements (missing links) and delete the source controls
               of 15 others from the target corpus (real gaps). Can the audit tell them apart,
               keep its false discovery rate under alpha, and point to the hidden link?
  E2 weak      rewire 10% of links to a wrong control: random (easy) or same family (hard).
               Ranking quality (AUC, precision at k) unsupervised; then Venn-Abers calibration
               from half the links labelled, scored on the other half (ECE, Brier).
  E3 cycles    triangle requirement -> control -> base control (enhancements roll up to their
               base control, an official structure). Corrupt and drop direct links; does the
               triangle check find them?

    python benchmarks/nist_171_53/prepare.py
    python benchmarks/nist_171_53/run.py [--seeds 20]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import polars as pl

from lblkit.gaps import audit
from lblkit.gaps.calibrate import auc, expected_calibration_error

HERE = Path(__file__).parent
DATA = HERE / "data"


def load():
    src = pl.read_csv(DATA / "source.csv")
    tgt = pl.read_csv(DATA / "target.csv")
    m = pl.read_csv(DATA / "mapping.csv")
    return src, tgt, m


def family(cid: str) -> str:
    return cid.split(":")[1].split("-")[0]


def base_of(cid: str) -> str:
    return cid.split(".")[0]


# ----------------------------------------------------------------------------- E0


def e0_clean(src, tgt, m):
    res = audit(src, tgt, m, checks=("uncovered", "partial", "weak", "conflict", "direction"), direction="all")
    lt = res.link_table
    by_kind = res.summary["by_kind"]
    return {
        "links": lt.height,
        "weak_link_flags": by_kind.get("weak_link", 0),
        "weak_link_false_alarm_rate": by_kind.get("weak_link", 0) / lt.height,
        "partial_coverage_flags": by_kind.get("partial_coverage", 0),
        "conflict_flags": by_kind.get("conflict", 0),
        "direction_labels": res.summary["direction_labels"],
        "median_link_rank": float(lt["rank_target"].median()),
        "share_links_rank1": float((lt["rank_target"] == 0).mean()),
        "share_links_top10": float((lt["rank_target"] < 10).mean()),
        "examples": [
            {"kind": f.kind, "source": f.source, "target": f.target, "score": round(f.score, 3), "reason": f.reason}
            for f in res.findings
            if f.kind in ("weak_link", "partial_coverage", "conflict")
        ][:8],
    }


# ----------------------------------------------------------------------------- E1


def e1_gaps(src, tgt, m, seed, n_hidden=15, n_gap=15, alpha=0.1):
    rng = random.Random(seed)
    reqs = sorted(set(m["source_id"]))
    pick = rng.sample(reqs, n_hidden + n_gap)
    hidden, gaps = set(pick[:n_hidden]), set(pick[n_hidden:])
    removed = set(m.filter(pl.col("source_id").is_in(list(gaps)))["target_id"])
    tgt_e = tgt.filter(~pl.col("clause_id").is_in(list(removed)))
    m_e = m.filter(~pl.col("source_id").is_in(list(hidden | gaps)) & ~pl.col("target_id").is_in(list(removed)))
    truth_targets = {s: set(g["target_id"]) - removed for (s,), g in m.group_by("source_id")}
    res = audit(src, tgt_e, m_e, checks=("uncovered", "rough"), alpha=alpha, seed=seed)
    unc = [f for f in res.findings if f.kind == "uncovered"]
    rough = {f.source[0]: [c["target_id"] for c in f.evidence["candidates"]] for f in res.findings if f.kind == "inconsistent_coverage"}
    y, s, flagged = [], [], []
    hit1 = hit3 = n_h = 0
    for f in unc:
        sid = f.source[0]
        is_gap = len(truth_targets.get(sid, set())) == 0
        y.append(is_gap)
        s.append(1 - f.evidence["p"])
        flagged.append(f.label == "likely_gap")
        if not is_gap:
            n_h += 1
            cands = [c["target_id"] for c in f.evidence["candidates"]]
            tt = truth_targets[sid]
            hit1 += bool(set(cands[:1]) & tt)
            hit3 += bool((set(cands[:3]) | set(rough.get(sid, [])[:1])) & tt)
    y, s, flagged = np.array(y), np.array(s), np.array(flagged)
    tp = int((flagged & y).sum())
    return {
        "uncovered": len(unc),
        "real_gaps": int(y.sum()),
        "missing_links": int((~y).sum()),
        "auc_gap_vs_missing": auc(s, y),
        "flagged_likely_gap": int(flagged.sum()),
        "fdp": float((flagged & ~y).sum() / max(flagged.sum(), 1)),
        "recall_likely_gap": tp / max(y.sum(), 1),
        "hidden_link_hit1": hit1 / max(n_h, 1),
        "hidden_link_hit3": hit3 / max(n_h, 1),
    }


# ----------------------------------------------------------------------------- E2


def corrupt(m, tgt, rng, frac, hard):
    ids = tgt["clause_id"].to_list()
    by_fam: dict[str, list[str]] = {}
    for c in ids:
        by_fam.setdefault(family(c), []).append(c)
    rows = m.to_dicts()
    k = max(1, int(round(frac * len(rows))))
    bad = set(rng.sample(range(len(rows)), k))
    true_of = {}
    for r in rows:
        true_of.setdefault(r["source_id"], set()).add(r["target_id"])
    out = []
    for i, r in enumerate(rows):
        r = dict(r)
        r["correct"] = True
        if i in bad:
            pool = by_fam[family(r["target_id"])] if hard else ids
            pool = [c for c in pool if c not in true_of[r["source_id"]]]
            r["target_id"] = rng.choice(pool)
            r["correct"] = False
        out.append(r)
    return pl.DataFrame(out).unique(["source_id", "target_id"], keep="first", maintain_order=True)


def e2_weak(src, tgt, m, seed, frac=0.1, hard=False):
    rng = random.Random(seed)
    mc = corrupt(m, tgt, rng, frac, hard)
    truth = mc.select("source_id", "target_id", "correct")
    res = audit(src, tgt, mc.select("source_id", "target_id"), checks=("weak",), seed=seed)
    lt = res.link_table.join(truth, on=["source_id", "target_id"])
    wrong = (~lt["correct"]).to_numpy()
    raw = lt["weak_raw"].to_numpy()
    k = int(wrong.sum())
    topk = np.argsort(-raw)[:k]
    flagged = {(f.source[0], f.target[0]) for f in res.findings if f.kind == "weak_link"}
    fl = np.array([(a, b) in flagged for a, b in zip(lt["source_id"], lt["target_id"])])
    out = {
        "links": lt.height,
        "wrong": k,
        "auc_weak_score": auc(raw, wrong),
        "auc_similarity_only": auc(-lt["sim"].to_numpy(), wrong),
        "precision_at_k": float(wrong[topk].mean()),
        "flag_precision": float((fl & wrong).sum() / max(fl.sum(), 1)),
        "flag_recall": float((fl & wrong).sum() / max(k, 1)),
    }
    # calibration: half the links labelled, scored on the other half
    idx = list(range(lt.height))
    rng.shuffle(idx)
    cal, test = idx[: len(idx) // 2], idx[len(idx) // 2 :]
    lab = lt[cal].select("source_id", "target_id", "correct")
    if lab["correct"].n_unique() == 2 and (~lab["correct"]).sum() >= 2:
        res2 = audit(src, tgt, mc.select("source_id", "target_id"), checks=("weak",), labelled=lab, seed=seed)
        lt2 = res2.link_table.join(truth, on=["source_id", "target_id"])
        from lblkit.gaps.calibrate import VennAbers

        va = VennAbers().fit(lt2[cal]["weak_raw"].to_numpy(), (~lt2[cal]["correct"]).cast(pl.Int8).to_numpy())
        p, p0, p1 = va.predict(lt2[test]["weak_raw"].to_numpy())
        yt = (~lt2[test]["correct"]).cast(pl.Int8).to_numpy()
        rawt = lt2[test]["weak_raw"].to_numpy()
        out.update(
            {
                "calibrated_ece": expected_calibration_error(p, yt),
                "raw_ece": expected_calibration_error(rawt, yt),
                "calibrated_brier": float(np.mean((p - yt) ** 2)),
                "raw_brier": float(np.mean((rawt - yt) ** 2)),
                "mean_interval_width": float(np.mean(p1 - p0)),
            }
        )
    return out


# ----------------------------------------------------------------------------- E3


def e3_cycles(src, tgt, m, seed, frac=0.1):
    """A = requirements, B = controls (official A->B), C = base controls (B->C by structure).
    Direct A->C is the composition, then 10% of A->C links are rewired and 10% dropped, and
    5% of A->B links rewired as background noise."""
    rng = random.Random(seed)
    ab = m.select("source_id", "target_id")
    ids = tgt["clause_id"].to_list()
    bases = sorted({base_of(c) for c in ids})
    bc = pl.DataFrame({"source_id": ids, "target_id": [base_of(c) for c in ids]})
    ac = ab.with_columns(pl.col("target_id").map_elements(base_of, return_dtype=pl.String)).unique(maintain_order=True)
    rows = ac.to_dicts()
    n = len(rows)
    order = list(range(n))
    rng.shuffle(order)
    k = int(round(frac * n))
    rewired, dropped = set(order[:k]), set(order[k : 2 * k])
    true_ac = {(r["source_id"], r["target_id"]) for r in rows}
    ac_rows, wrong = [], set()
    for i, r in enumerate(rows):
        if i in dropped:
            continue
        if i in rewired:
            t = rng.choice([b for b in bases if (r["source_id"], b) not in true_ac])
            ac_rows.append({"source_id": r["source_id"], "target_id": t})
            wrong.add((r["source_id"], t))
        else:
            ac_rows.append(r)
    ac_e = pl.DataFrame(ac_rows)
    ab_rows = ab.to_dicts()
    for i in rng.sample(range(len(ab_rows)), int(round(0.05 * len(ab_rows)))):
        ab_rows[i] = {"source_id": ab_rows[i]["source_id"], "target_id": rng.choice(ids)}
    ab_e = pl.DataFrame(ab_rows)
    # target corpus for A->C: base controls (text of the base control)
    tgt_c = tgt.filter(pl.col("clause_id").is_in(bases))
    res = audit(src, tgt_c, ac_e, via=(ab_e, bc), checks=("cycles",), seed=seed)
    uns = {(f.source[0], f.target[0]) for f in res.findings if f.label == "unsupported_direct_link"}
    mis = {(f.source[0], f.target[0]) for f in res.findings if f.label == "missing_direct_link"}
    # every true direct link no longer in the mapping (dropped, or replaced by a rewire)
    dropped_pairs = true_ac - {(r["source_id"], r["target_id"]) for r in ac_rows}
    return {
        "direct_links": ac_e.height,
        "rewired": len(wrong),
        "true_links_absent": len(dropped_pairs),
        "unsupported_precision": len(uns & wrong) / max(len(uns), 1),
        "unsupported_recall": len(uns & wrong) / max(len(wrong), 1),
        "missing_precision": len(mis & dropped_pairs) / max(len(mis), 1),
        "missing_recall": len(mis & dropped_pairs) / max(len(dropped_pairs), 1),
    }


def summarize(rows: list[dict]) -> dict:
    df = pl.DataFrame(rows)
    out = {}
    for c in df.columns:
        v = df[c].drop_nulls().drop_nans() if df[c].dtype.is_float() else df[c].drop_nulls()
        if v.dtype.is_numeric() and v.len():
            out[c] = {"mean": round(float(v.mean()), 4), "sd": round(float(v.std() or 0.0), 4)}
    return out


def chart(results: dict, path: Path) -> None:
    try:
        import altair as alt
    except ImportError:
        return
    rows = []
    for name, key in [("E1 gap vs missing link (AUC)", ("e1", "auc_gap_vs_missing")),
                      ("E2 weak link, random (AUC)", ("e2_easy", "auc_weak_score")),
                      ("E2 weak link, same family (AUC)", ("e2_hard", "auc_weak_score")),
                      ("E2 similarity only, same family (AUC)", ("e2_hard", "auc_similarity_only")),
                      ("E3 triangle: rewired found (recall)", ("e3", "unsupported_recall")),
                      ("E3 triangle: absent true links found (recall)", ("e3", "missing_recall"))]:
        st = results[key[0]][key[1]]
        rows.append({"check": name, "value": st["mean"], "lo": max(0, st["mean"] - st["sd"]), "hi": min(1, st["mean"] + st["sd"])})
    data = alt.Data(values=rows)
    base = alt.Chart(data).encode(y=alt.Y("check:N", sort=None, title=None))
    bars = base.mark_bar(color="#2f6f5e").encode(x=alt.X("value:Q", scale=alt.Scale(domain=[0, 1]), title="mean over seeds"))
    err = base.mark_rule().encode(x="lo:Q", x2="hi:Q")
    (bars + err).properties(width=420, title="lblkit.gaps on NIST 800-171r3 -> 800-53r5").save(str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()
    src, tgt, m = load()
    t0 = time.time()
    results = {"dataset": {"source": src.height, "target": tgt.height, "links": m.height}, "seeds": args.seeds}
    results["e0"] = e0_clean(src, tgt, m)
    results["e1"] = summarize([e1_gaps(src, tgt, m, s) for s in range(args.seeds)])
    results["e2_easy"] = summarize([e2_weak(src, tgt, m, s, hard=False) for s in range(args.seeds)])
    results["e2_hard"] = summarize([e2_weak(src, tgt, m, s, hard=True) for s in range(args.seeds)])
    results["e3"] = summarize([e3_cycles(src, tgt, m, s) for s in range(args.seeds)])
    results["seconds"] = round(time.time() - t0, 1)
    (HERE / "results.json").write_text(json.dumps(results, indent=2))
    chart(results, HERE / "results_chart.html")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
