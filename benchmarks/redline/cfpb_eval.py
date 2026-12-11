"""Score lblkit.redline against CFPB regulation versions and their amendment notices.

Truth comes from the RegML XML, which the redline never sees (it reads rendered
TXT / HTML / DOCX / PDF with no labels):

* content truth: a paragraph changed if its text (enumerator stripped) has no identical
  twin on the other side. Renumbered-but-identical paragraphs are *not* changes.
* label pairs: paragraphs whose label exists in both versions with different text;
  the redline should pair them with each other (alignment accuracy).
* notice truth: the labels the Federal Register notice says were added / revised /
  removed (the amendment instructions as encoded by CFPB).

    python cfpb_eval.py --reg 1002 --formats txt,docx,pdf --out results/
"""

from __future__ import annotations

import argparse
import os
import json
import sys
import time
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import polars as pl
from lxml import etree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from cfpb_render import render  # noqa: E402

from lblkit.redline import compare  # noqa: E402
from lblkit.redline.text import leading_markers, norm_key, words  # noqa: E402

REPO = Path(os.environ.get("CFPB_REGML", "regulations-xml"))  # git clone --depth 1 https://github.com/cfpb/regulations-xml


def body_key(text: str) -> str:
    _, rest = leading_markers(text)
    return norm_key(rest)


def map_clauses_to_lines(clauses: pl.DataFrame, lines: list[dict]) -> list[int | None]:
    """Clause index -> truth line index, by aligning the two word streams."""
    tw, tl = [], []
    for li, r in enumerate(lines):
        for w in words(r["text"]):
            tw.append(w)
            tl.append(li)
    cw, cc = [], []
    for ci, t in enumerate(clauses["text"].to_list()):
        for w in words(t):
            cw.append(w)
            cc.append(ci)
    votes: list[Counter] = [Counter() for _ in range(clauses.height)]
    sm = SequenceMatcher(None, cw, tw, autojunk=False)
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            votes[cc[a + k]][tl[b + k]] += 1
    return [v.most_common(1)[0][0] if v else None for v in votes]


def notice_ops(notice_path: Path) -> list[tuple[str, str]]:
    if not notice_path.exists():
        return []
    root = etree.parse(str(notice_path)).getroot()
    return [(c.get("operation"), c.get("label")) for c in root.iter("{eregs}change")]


def evaluate_pair(reg: str, old_doc: str, new_doc: str, fmt: str, work: Path) -> dict:
    old_xml = REPO / "regulation" / reg / f"{old_doc}.xml"
    new_xml = REPO / "regulation" / reg / f"{new_doc}.xml"
    fmts = ("txt", "html", "docx", "pdf") if fmt == "pdf" else (fmt,)
    fo = render(old_xml, work / reg / f"{old_doc}", fmts)
    fn = render(new_xml, work / reg / f"{new_doc}", fmts)
    lo = json.loads((work / reg / f"{old_doc}.truth.json").read_text())
    ln = json.loads((work / reg / f"{new_doc}.truth.json").read_text())

    t0 = time.time()
    res = compare(fo[fmt], fn[fmt], old_id="old", new_id="new")
    secs = time.time() - t0
    O, N, A = res.old_clauses, res.new_clauses, res.alignment

    # ---------------- content truth
    ko = [body_key(r["text"]) for r in lo]
    kn = [body_key(r["text"]) for r in ln]
    cn, co = Counter(kn), Counter(ko)
    tmp = Counter(cn)
    changed_old = []
    for k in ko:
        if tmp[k] > 0:
            tmp[k] -= 1
            changed_old.append(False)
        else:
            changed_old.append(True)
    tmp = Counter(co)
    changed_new = []
    for k in kn:
        if tmp[k] > 0:
            tmp[k] -= 1
            changed_new.append(False)
        else:
            changed_new.append(True)

    # ---------------- tool predictions mapped to lines
    m_old = map_clauses_to_lines(O, lo)
    m_new = map_clauses_to_lines(N, ln)
    flag_old = [False] * len(lo)
    flag_new = [False] * len(ln)
    pair_of_old: dict[int, int] = {}
    for r in A.iter_rows(named=True):
        if r["old_idx"] is not None and r["new_idx"] is not None:
            pair_of_old[r["old_idx"]] = r["new_idx"]
        if r["op"] in ("modified", "deleted", "reseg") and r["old_idx"] is not None and m_old[r["old_idx"]] is not None:
            flag_old[m_old[r["old_idx"]]] = True
        if (r["op"] in ("modified", "added") or r["relation"] == "resegmented") and r["new_idx"] is not None and m_new[r["new_idx"]] is not None:
            flag_new[m_new[r["new_idx"]]] = True

    fn_examples = []
    for side, flags, chg, rows_, m_ in (("old", flag_old, changed_old, lo, m_old), ("new", flag_new, changed_new, ln, m_new)):
        for li, (fl, ch) in enumerate(zip(flags, chg)):
            if ch and not fl:
                cl = [ci for ci, x in enumerate(m_) if x == li]
                ops = []
                for ci in cl:
                    col = "old_idx" if side == "old" else "new_idx"
                    sub = A.filter(pl.col(col) == ci)
                    if sub.height:
                        rr = sub.row(0, named=True)
                        ops.append((rr["op"], rr["method"], round(rr["score"] or 0, 3), rr["old_idx"], rr["new_idx"]))
                fn_examples.append({"side": side, "label": rows_[li]["label"], "text": rows_[li]["text"][:160], "clauses": cl, "ops": ops})
    fp_examples = []
    for side, flags, chg, rows_ in (("old", flag_old, changed_old, lo), ("new", flag_new, changed_new, ln)):
        for li, (fl, ch) in enumerate(zip(flags, chg)):
            if fl and not ch:
                fp_examples.append({"side": side, "label": rows_[li]["label"], "text": rows_[li]["text"][:160]})
    tp = sum(a and b for a, b in zip(flag_old, changed_old)) + sum(a and b for a, b in zip(flag_new, changed_new))
    fp = sum(a and not b for a, b in zip(flag_old, changed_old)) + sum(a and not b for a, b in zip(flag_new, changed_new))
    fn_ = sum(b and not a for a, b in zip(flag_old, changed_old)) + sum(b and not a for a, b in zip(flag_new, changed_new))

    # ---------------- label pairs (same label, different text)
    lab_new = {r["label"]: i for i, r in enumerate(ln)}
    clauses_of_old_line: dict[int, list[int]] = {}
    for ci, li in enumerate(m_old):
        if li is not None:
            clauses_of_old_line.setdefault(li, []).append(ci)
    pairs_total = pairs_ok = 0
    pair_fail = []
    for i, r in enumerate(lo):
        j = lab_new.get(r["label"])
        if j is None or ko[i] == kn[j] or not ko[i] or not kn[j]:
            continue
        if not changed_old[i] or not changed_new[j]:
            continue  # text identical to some other paragraph: a move, not an edit
        wa, wb = set(words(r["text"])), set(words(ln[j]["text"]))
        if len(wa & wb) / max(1, len(wa | wb)) < 0.5:
            continue  # label reused for different content after renumbering: not an edit pair
        pairs_total += 1
        ok = any(pair_of_old.get(ci) is not None and m_new[pair_of_old[ci]] == j for ci in clauses_of_old_line.get(i, []))
        pairs_ok += ok
        if not ok and len(pair_fail) < 25:
            info = []
            for ci in clauses_of_old_line.get(i, []):
                nj = pair_of_old.get(ci)
                info.append(None if nj is None else (ln[m_new[nj]]["label"] if m_new[nj] is not None else "?"))
            pair_fail.append({"label": r["label"], "old": r["text"][:140], "new": ln[j]["text"][:140], "tool_paired_to": info})

    # ---------------- notice truth
    ops = notice_ops(REPO / "notice" / reg / f"{new_doc}.xml")
    lab_old = {r["label"]: i for i, r in enumerate(lo)}
    n_total = n_hit = n_identical = 0
    missed = []
    for op, lab in ops:
        if op == "moved" or lab is None:
            continue
        sides = []
        if op in ("added", "modified") and lab in lab_new:
            sides.append(("new", lab_new[lab]))
        if op in ("deleted", "modified") and lab in lab_old:
            sides.append(("old", lab_old[lab]))
        if not sides:
            continue
        if op == "modified" and lab in lab_new and lab in lab_old and ko[lab_old[lab]] == kn[lab_new[lab]]:
            n_identical += 1  # notice restates the paragraph without changing its text
            continue
        n_total += 1
        hit = any((flag_new[i] if side == "new" else flag_old[i]) for side, i in sides)
        n_hit += hit
        if not hit:
            missed.append(lab)

    kinds = Counter(f.kind for f in res.findings)
    return {
        "reg": reg, "old": old_doc, "new": new_doc, "format": fmt, "seconds": round(secs, 2),
        "lines_old": len(lo), "lines_new": len(ln), "clauses_old": O.height, "clauses_new": N.height,
        "truth_changed": sum(changed_old) + sum(changed_new),
        "tp": tp, "fp": fp, "fn": fn_,
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "recall": tp / (tp + fn_) if tp + fn_ else 1.0,
        "pairs_total": pairs_total, "pairs_ok": pairs_ok,
        "pair_acc": pairs_ok / pairs_total if pairs_total else None,
        "notice_total": n_total, "notice_hit": n_hit, "notice_identical": n_identical,
        "notice_recall": n_hit / n_total if n_total else None,
        "notice_missed": missed[:20],
        "fn_examples": fn_examples[:30], "fp_examples": fp_examples[:30], "pair_fail": pair_fail,
        "findings": len(res.findings),
        "kinds": dict(kinds),
    }


def versions(reg: str) -> list[str]:
    """Regulation versions in effective order (file stems)."""
    out = []
    for p in (REPO / "regulation" / reg).glob("*.xml"):
        root = etree.parse(str(p)).getroot()
        eff = root.find("{eregs}preamble/{eregs}effectiveDate")
        out.append(((eff.text if eff is not None else "") or "", p.stem))
    return [s for _, s in sorted(out)]


def notice_pairs(reg: str) -> list[tuple[str, str]]:
    """(left, right) version pairs exactly as the amendment notices define them."""
    out = []
    for p in sorted((REPO / "notice" / reg).glob("*.xml")):
        root = etree.parse(str(p)).getroot()
        cs = root.find("{eregs}changeset")
        if cs is None:
            continue
        left, right = cs.get("leftDocumentNumber"), cs.get("rightDocumentNumber") or p.stem
        if right != p.stem:
            right = p.stem
        if (REPO / "regulation" / reg / f"{left}.xml").exists() and (REPO / "regulation" / reg / f"{right}.xml").exists():
            out.append((left, right))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reg", default="1002")
    ap.add_argument("--formats", default="txt")
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--work", default="/tmp/cfpb_work")
    ap.add_argument("--max-pairs", type=int, default=99)
    ap.add_argument("--only", default=None, help="only this new-version stem")
    ap.add_argument("--repo", default=None, help="path to a clone of github.com/cfpb/regulations-xml")
    a = ap.parse_args(argv)
    if a.repo:
        global REPO
        REPO = Path(a.repo)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for reg in a.reg.split(","):
        for old_doc, new_doc in notice_pairs(reg)[: a.max_pairs]:
            if a.only and new_doc != a.only:
                continue
            for fmt in a.formats.split(","):
                r = evaluate_pair(reg, old_doc, new_doc, fmt, Path(a.work))
                rows.append(r)
                print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                                  if k not in ("kinds", "notice_missed", "fn_examples", "fp_examples", "pair_fail")}), flush=True)
    (out / f"cfpb_{a.reg.replace(',', '_')}_{a.formats.replace(',', '_')}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
