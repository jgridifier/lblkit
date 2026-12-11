"""Accuracy check for lblkit.recovery against hand labels.

    python eval/recovery/run_eval.py            # synthetic pair (+ real pair if its files are present)
    python eval/recovery/run_eval.py --json out.json

Two check sets:

* synthetic: tests/data/recovery/plan_v1.md -> plan_v2.md, an invented EU-style recovery plan
  with 10 planted changes. The tool was developed against it, so it is in-sample.
* real: Capital One's public resolution plan sections, October 2025 interim -> July 2026 full
  plan (eval/recovery/real/*.md, hand transcribed from the Federal Reserve's site, kept local).
  Labels were frozen before tuning on this pair, but it is the only real pair, so later
  numbers on it are also in-sample.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lblkit.recovery import align, compare, tables  # noqa: E402

TEXT_KINDS = {"text_added", "text_removed", "text_modified", "text_moved", "figure_changed", "responsibility_changed", "table_changed"}


def _blob(f) -> str:
    ev = " ".join(str(v) for v in f.evidence.values())
    return (f.reason + " " + ev).lower()


def _alignment_scores(a, b, pairs, only_b, either=()):
    df = align(a, b)
    got = {(r["a_title"], r["b_title"]) for r in df.filter(pl.col("status") == "matched").iter_rows(named=True)}
    got_b = set(df.filter(pl.col("status") == "only_in_b")["b_title"].to_list())
    want = {tuple(x) for x in pairs}
    tp = len(got & want)
    # a pair that only involves an 'either' section is not counted against precision
    fp = len([p for p in got - want if p[1] not in either])
    only_tp = len(got_b & set(only_b))
    only_fp = len([t for t in got_b - set(only_b) if t not in either])
    return {
        "pairs_correct": tp,
        "pairs_expected": len(want),
        "pairs_wrong": fp,
        "only_in_b_correct": only_tp,
        "only_in_b_expected": len(only_b),
        "only_in_b_wrong": only_fp,
    }


def _checklist_scores(res, gold: dict, plan_names=("Plan A", "Plan B"), keys=("plan_a", "plan_b")):
    cl = tables(res)["checklist"]
    out = {"strict": 0, "lenient": 0, "n": 0, "misses": []}
    for pname, key in zip(plan_names, keys):
        if key not in gold:
            continue
        sub = cl.filter(pl.col("plan") == pname)
        got = dict(zip(sub["requirement_id"].to_list(), sub["status"].to_list()))
        for rid, g in gold[key].items():
            if rid.startswith("_"):
                continue
            want = g["gold"] if isinstance(g, dict) else g
            ok = [want] + (g.get("ok", []) if isinstance(g, dict) else [])
            out["n"] += 1
            out["strict"] += got.get(rid) == want
            out["lenient"] += got.get(rid) in ok
            if got.get(rid) not in ok:
                out["misses"].append(f"{pname} {rid}: tool {got.get(rid)}, label {want}")
    return out


def eval_synthetic() -> dict:
    d = ROOT / "tests" / "data" / "recovery"
    labels = json.loads((d / "plan_v1_v2_labels.json").read_text())
    a, b = d / "plan_v1.md", d / "plan_v2.md"
    t = time.time()
    res = compare(str(a), str(b), requirements="brrd")
    secs = time.time() - t
    fs = res.findings

    def key(f):
        ev = f.evidence
        return ev.get("item") or ev.get("indicator") or ev.get("entity") or ""

    found = []
    for want in labels["changes"]:
        k, kk = want["kind"], want["key"]
        hits = [f for f in fs if f.kind == k]
        if k in ("figure_changed",):
            ok = any(kk in f.evidence.get("old_figures", []) for f in hits)
        elif k in ("responsibility_changed",):
            ok = any(kk in f.reason.lower() for f in hits)
        elif k == "section_added":
            ok = any(kk in f.reason for f in hits)
        else:
            ok = any(key(f) == kk for f in hits)
        found.append(ok)
    bad = 0
    for nb in labels["not_changes"]:
        kind, _, kk = nb.partition(":")
        bad += any(f.kind == kind and (not kk or kk in (key(f) + f.reason)) for f in fs)
    gold = {"plan_b": labels["checklist_brrd_plan_b"]}
    return {
        "pair": "synthetic plan_v1 -> plan_v2 (in-sample)",
        "seconds": round(secs, 2),
        "alignment": _alignment_scores(str(a), str(b), labels["alignment"], labels["only_in_b"]),
        "changes_found": sum(found),
        "changes_labelled": len(found),
        "non_changes_flagged": bad,
        "non_changes_labelled": len(labels["not_changes"]),
        "checklist": _checklist_scores(res, gold, ("Plan B",), ("plan_b",)),
        "findings_total": len(fs),
    }


def eval_real() -> dict | None:
    d = ROOT / "eval" / "recovery" / "real"
    lab_path = d / "capone_2025_2026_labels.json"
    if not lab_path.exists():
        return None
    labels = json.loads(lab_path.read_text())
    a, b = d / labels["plan_a"], d / labels["plan_b"]
    if not (a.exists() and b.exists()):
        return None
    t = time.time()
    res = compare(str(a), str(b), requirements="us-165d-public")
    secs = time.time() - t
    fs = res.findings
    al = labels["alignment"]

    per_change = []
    for c in labels["changes"]:
        hits = [f for f in fs if f.kind in c["kinds"] and any(w.lower() in _blob(f) for w in c["any"])]
        per_change.append({"id": c["id"], "weight": c["weight"], "found": bool(hits), "what": c["what"]})
    by_w = {}
    for r in per_change:
        w = by_w.setdefault(r["weight"], [0, 0])
        w[0] += r["found"]
        w[1] += 1

    violations = []
    for n in labels["not_changes"]:
        for f in fs:
            if f.kind in n["bad_kinds"] and (not n.get("any") or any(w.lower() in _blob(f) for w in n["any"])):
                violations.append(f"{n['id']}: {f.kind}: {f.reason[:120]}")

    ok_add = [x.lower() for x in labels["entity_ok"]["added"]]
    ok_rem = [x.lower() for x in labels["entity_ok"]["removed"]]

    def ent_ok(f):
        name = str(f.evidence.get("entity", "")).lower().rstrip(".")
        pool = ok_add if f.kind == "entity_added" else ok_rem
        return any(name == p or (len(name) > 6 and (name in p or p in name)) for p in pool)

    ents = [f for f in fs if f.kind in ("entity_added", "entity_removed")]
    ent_good = [f for f in ents if ent_ok(f)]

    item_kinds = {"option_added", "option_removed", "scenario_added", "scenario_removed", "strategy_added",
                  "strategy_removed", "indicator_added", "indicator_removed", "threshold_changed"}
    items = [f"{f.kind}:{f.evidence.get('item') or f.evidence.get('indicator')}" for f in fs if f.kind in item_kinds]

    text = [f for f in fs if f.kind in TEXT_KINDS]
    words_a = len(a.read_text().split())
    words_b = len(b.read_text().split())
    return {
        "pair": "Capital One public section, Oct 2025 interim -> Jul 2026 full plan",
        "seconds": round(secs, 2),
        "words": [words_a, words_b],
        "alignment": _alignment_scores(str(a), str(b), al["pairs"], al["only_in_b"], tuple(al.get("either", {}))),
        "changes_found": sum(r["found"] for r in per_change),
        "changes_labelled": len(per_change),
        "changes_by_weight": {k: f"{v[0]}/{v[1]}" for k, v in by_w.items()},
        "changes_missed": [f"{r['id']} ({r['weight']}): {r['what']}" for r in per_change if not r["found"]],
        "non_change_violations": violations,
        "entity_findings": len(ents),
        "entity_findings_correct": len(ent_good),
        "entity_findings_wrong": sorted({str(f.evidence.get("entity")) for f in ents if f not in ent_good}),
        "item_findings": items,
        "text_findings": len(text),
        "findings_total": len(fs),
        "by_kind": res.summary.get("by_kind", {}),
        "checklist": _checklist_scores(res, labels["checklist_us_165d_public"]),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", help="write results here")
    args = ap.parse_args(argv)
    out = {"synthetic": eval_synthetic(), "real": eval_real()}
    print(json.dumps(out, indent=1, default=str))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
