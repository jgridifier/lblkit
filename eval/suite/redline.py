"""Version comparison checks (lblkit.redline) on CFPB regulations.

  T0  planted edits with exact truth on Reg E (the benchmark's own edit set: shall->may,
      numbers, dates, scope, inserted/deleted obligations, moves, editorial) + the real
      Reg E amendments, scored against the paragraphs the CFPB's XML says changed.
  T1  the new version OCR-noised and hard-wrapped everywhere (only the planted edits are real)
  T2  30% of untouched paragraphs reworded without changing meaning ("shall" -> "must", ...)
  T3  untouched paragraphs split in two, merged with a neighbour, or moved
  T4  the planted edits said in other words ("is prohibited from", "permitted, but not
      required", 50 percent -> 50 basis points, an item dropped from a list) + traps that keep
      meaning ("10 days" -> "ten days", "shall" -> "must")
  T5  the base edit set on Regulation B (12 CFR 1002), never used for the synthetic tuning

Metrics: recall = material edits that get a material finding at the right paragraph;
kind_acc = edits whose finding names the right kind; spurious_per_100 = material findings
where nothing material was planted, per 100 paragraphs; overstated = meaning-keeping edits
reported as material.
"""

from __future__ import annotations

import difflib
import random
import re
from collections import Counter
from types import SimpleNamespace

import numpy as np

from . import perturb as P
from . import stats
from .data import BENCH, _module, cfpb_paragraphs, cfpb_root


def _synth():
    import sys

    sys.path.insert(0, str(BENCH / "redline"))
    return _module(BENCH / "redline" / "synthetic_eval.py", "lbl_eval_redline_synth")


def _shall_must(t):
    return P._once(r"\bshall\b", "must", t)


T4_EDITS = {
    "hidden_negation": (lambda t: P.negate(t, "hidden"), {"deontic_shift", "negation_change"}, True),
    "hidden_permission": (lambda t: P.modal_flip(t, "hidden"), {"deontic_shift"}, True),
    "unit_change": (lambda t: P.threshold_change(t, "hidden"), {"threshold_changed", "number_changed"}, True),
    "item_dropped": (lambda t: P.narrow(t, "hidden"), {"scope_changed"}, True),
    "trap_number_words": (P.numbers_to_words, {"editorial", "text_modified"}, False),
    "trap_shall_must": (_shall_must, {"editorial", "text_modified"}, False),
}


def build_case(rows, tier: str, seed: int, per_type: int):
    S = _synth()
    edits = S.EDITS
    if tier == "T4":
        S.EDITS = T4_EDITS
    try:
        new_rows, truth = S.build(rows, per_type, seed)
    finally:
        S.EDITS = edits
    rng = random.Random(seed * 3 + 1)
    planted = {t["new"] for t in truth if t["new"]} | {t["old"] for t in truth if t["old"]}
    if tier == "T1":
        remap = {}
        for r in new_rows:
            nt = P.wrap_lines(P.ocr_noise(r["text"], rng, rate=0.03))
            remap[r["text"]] = nt
            r["text"] = nt
        for t in truth:
            if t["new"]:
                t["new"] = remap.get(t["new"], t["new"])
    elif tier == "T2":
        for r in new_rows:
            if r["kind"] == "para" and r["text"] not in planted and rng.random() < 0.3:
                r["text"] = P.paraphrase(r["text"], rng, p=1.0)
    elif tier == "T3":
        out = []
        moved = []
        i = 0
        while i < len(new_rows):
            r = new_rows[i]
            free = r["kind"] == "para" and r["text"] not in planted
            u = rng.random()
            if free and u < 0.05 and (parts := P.split_clause(r["text"])):
                out += [dict(r, text=parts[0]), dict(r, text=parts[1])]
            elif free and u < 0.10 and i + 1 < len(new_rows) and new_rows[i + 1]["kind"] == "para" \
                    and new_rows[i + 1]["text"] not in planted:
                out.append(dict(r, text=r["text"] + " " + new_rows[i + 1]["text"]))
                i += 1
            elif free and u < 0.15:
                moved.append(r)
            else:
                out.append(r)
            i += 1
        for r in moved:
            out.insert(rng.randrange(len(out) + 1), r)
        new_rows = out
    return new_rows, truth


def difflib_compare(old_txt: str, new_txt: str):
    """Baseline: paragraph diff; every changed paragraph is a 'material' change of no kind."""
    a = [p.strip() for p in old_txt.split("\n\n") if p.strip()]
    b = [p.strip() for p in new_txt.split("\n\n") if p.strip()]
    fs = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        olds, news = a[i1:i2], b[j1:j2]
        for k in range(max(len(olds), len(news))):
            o = olds[k] if k < len(olds) else None
            n = news[k] if k < len(news) else None
            fs.append(SimpleNamespace(kind="changed", severity="high", evidence={"old_text": o, "new_text": n, "categories": []}))
    return SimpleNamespace(findings=fs)


def score(res, truth, norm_key):
    """Per planted edit: located with a material finding, right kind; plus spurious findings."""
    by_new, by_old = {}, {}
    for f in res.findings:
        ev = f.evidence
        if ev.get("new_text"):
            by_new.setdefault(norm_key(ev["new_text"]), []).append(f)
        if ev.get("old_text"):
            by_old.setdefault(norm_key(ev["old_text"]), []).append(f)
    rows, used = [], set()
    for t in truth:
        fs = (by_new.get(norm_key(t["new"]), []) if t["new"] else []) + (by_old.get(norm_key(t["old"]), []) if t["old"] else [])
        fs = list({id(f): f for f in fs}.values())
        used.update(id(f) for f in fs)
        kinds = {f.kind for f in fs} | {c for f in fs for c in f.evidence.get("categories", [])}
        material_found = any(f.severity in ("high", "medium") for f in fs)
        rows.append({"type": t["type"], "material": t["material"], "located": material_found,
                     "kind_ok": bool(kinds & set(t["expected"])),
                     "overstated": (not t["material"]) and any(f.severity in ("high", "medium") and f.kind not in t["expected"] for f in fs)})
    spurious = sum(1 for f in res.findings if id(f) not in used and f.severity in ("high", "medium"))
    return rows, spurious


def run(board, seeds: int, per_type: int = 8, real: bool = True):
    if cfpb_root() is None:
        return
    from lblkit.redline import compare
    from lblkit.redline.text import norm_key

    plan = [("1005", t) for t in ("T0", "T1", "T2", "T3", "T4")] + [("1002", "T5")]
    for reg, tier in plan:
        got = cfpb_paragraphs(reg)
        if not got:
            continue
        rows, fname = got
        cases: dict[str, list] = {}
        spur: dict[str, list] = {}
        for seed in range(seeds):
            new_rows, truth = build_case(rows, tier, seed + 7, per_type)
            old_txt = "\n\n".join(r["text"] for r in rows) + "\n"
            new_txt = "\n\n".join(r["text"] for r in new_rows) + "\n"
            for m, fn in (("lblkit_redline", lambda: compare(old_txt, new_txt, old_id="old", new_id="new")),
                          ("difflib_paragraphs", lambda: difflib_compare(old_txt, new_txt))):
                rr, sp = score(fn(), truth, norm_key)
                cases.setdefault(m, []).extend(rr)
                spur.setdefault(m, []).append((sp, len(new_rows) / 100))
        variant = {"T0": "planted edits (benchmark set)", "T1": "planted edits, new version OCR-noised",
                   "T2": "planted edits + 30% of other paragraphs reworded", "T3": "planted edits + split/merged/moved paragraphs",
                   "T4": "edits in other words + meaning-keeping traps", "T5": "planted edits on Reg B (held out)"}[tier]
        ds = f"cfpb_{reg} ({fname})"
        for m, rr in cases.items():
            mat = [r for r in rr if r["material"]]
            non = [r for r in rr if not r["material"]]
            board.add("redline", "find planted edits", ds, tier, m, "recall", stats.mean_ci([r["located"] for r in mat]),
                      n=len(mat), variant=variant)
            board.add("redline", "find planted edits", ds, tier, m, "kind_acc", stats.mean_ci([r["kind_ok"] for r in rr]),
                      n=len(rr), variant=variant)
            if non:
                board.add("redline", "find planted edits", ds, tier, m, "overstated", stats.mean_ci([r["overstated"] for r in non]),
                          n=len(non), variant=variant)
            sp = np.array(spur[m])
            board.add("redline", "find planted edits", ds, tier, m, "spurious_per_100",
                      stats.ratio_ci(sp[:, 0], sp[:, 1]), n=int(sp[:, 0].sum()), variant=variant)
    if real:
        real_amendments(board)


def real_amendments(board, reg: str = "1005", max_pairs: int = 12):
    import tempfile
    from pathlib import Path

    E = _module(BENCH / "redline" / "cfpb_eval.py", "lbl_eval_cfpb_eval")
    E.REPO = cfpb_root()
    tp, fp, fn = [], [], []
    with tempfile.TemporaryDirectory() as work:
        for old_doc, new_doc in E.notice_pairs(reg)[:max_pairs]:
            r = E.evaluate_pair(reg, old_doc, new_doc, "txt", Path(work))
            if (r["truth_changed"] or 0) / max(1, r["lines_old"] + r["lines_new"]) > 0.5:
                continue  # wholesale rewrite: paragraph truth is not meaningful
            tp.append(r["tp"]), fp.append(r["fp"]), fn.append(r["fn"])
    tp, fp, fn = map(np.array, (tp, fp, fn))
    v = f"{len(tp)} real Reg E amendments; truth = paragraphs whose text changed in the CFPB XML"
    board.add("redline", "real amendments", f"cfpb_{reg}", "T0", "lblkit_redline", "precision",
              stats.ratio_ci(tp, tp + fp), n=int(tp.sum() + fp.sum()), variant=v)
    board.add("redline", "real amendments", f"cfpb_{reg}", "T0", "lblkit_redline", "recall",
              stats.ratio_ci(tp, tp + fn), n=int(tp.sum() + fn.sum()), variant=v)
