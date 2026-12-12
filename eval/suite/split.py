"""Clause splitting checks (lblkit.io).

The CFPB's XML gives every paragraph of Regulation E its official address (1005-2-a-2-i), so
the splitter's ids can be checked against the truth, not only against themselves.

  id_correct    clean text: clause id equals the official address (§ 1005.2(a)(2)(i))
  id_stability  same clause keeps the same id after the disturbance
  text_match    same clause keeps its text (exact after whitespace/case folding; for OCR,
                similarity >= 0.9 to the clean text under the same id)
  spurious_per_100  clauses that match no clean clause (page headers kept as text, broken halves)

  T0  clean text, one paragraph per block, headings marked '## '
  T1  headings left unmarked / hard wraps / page headers / OCR noise / an HTML round trip
      (each its own row)
  T3  5% of paragraphs cut across a page break; lists glued with single newlines
  T5  Regulation B (12 CFR 1002), held out
Baseline: split on blank lines, ids by position (p1, p2, ...).
"""

from __future__ import annotations

import difflib
import random
import re
import tempfile
from pathlib import Path

import polars as pl

from . import perturb as P
from . import stats
from .data import cfpb_paragraphs


def official(label: str, reg: str) -> str | None:
    parts = label.split("-")
    if len(parts) < 3 or parts[0] != reg or not parts[1].isdigit():
        return None
    rest = parts[2:]
    if any(re.fullmatch(r"p\d+", x) or x == "Interp" for x in rest):
        return None
    return f"§ {reg}.{parts[1]}" + "".join(f"({x})" for x in rest)


def to_text(rows, md: bool = True) -> str:
    """Headings as markdown '## ' lines (the documented input); md=False leaves them plain."""
    return "\n\n".join(("## " if md and r["kind"] == "heading" else "") + r["text"] for r in rows) + "\n"


def _fold(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip().lower()


def lblkit_split(text: str, html: bool = False):
    from lblkit import io as lio

    if html:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "doc.html"
            p.write_text(text)
            df = lio.load_corpus(p, doc_id="d")
    else:
        df = lio.split_text(text, "d")
    return [(cid.split(":", 1)[1], t) for cid, t in zip(df["clause_id"], df["text"])]


def naive_split(text: str, html: bool = False):
    if html:
        text = re.sub(r"<[^>]+>", "\n\n", text)
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    return [(f"p{i + 1}", b) for i, b in enumerate(blocks)]


def to_html(rows) -> str:
    body = "".join(f"<h2>{r['text']}</h2>\n" if r["kind"] == "heading" else f"<p>{r['text']}</p>\n" for r in rows)
    return f"<html><head><title>Reg</title></head><body><header>Federal Register</header>{body}<footer>page</footer></body></html>"


def disturb(rows, kind: str, rng):
    text = to_text(rows)
    if kind == "plain headings":
        return to_text(rows, md=False), False
    if kind == "hard wraps":
        return "\n\n".join(P.wrap_lines(b, width=rng.choice([60, 72, 90])) for b in text.split("\n\n")), False
    if kind == "page headers":
        return P.page_furniture(text, rng, every=12, title="12 CFR Ch. X (1-1-24 Edition)"), False
    if kind == "OCR noise":
        return "\n\n".join(P.ocr_noise(b, rng, rate=0.03) if not b.startswith("§") else b for b in text.split("\n\n")), False
    if kind == "HTML round trip":
        return to_html(rows), True
    if kind == "page breaks + glued lists":
        out = []
        for r in rows:
            t = r["text"]
            if r["kind"] == "para" and len(t) > 200 and rng.random() < 0.05:
                cut = t.rfind(" ", 0, len(t) // 2)
                out.append(f"{t[:cut]}\n\n12 CFR Ch. X (1-1-24 Edition)    Page {rng.randrange(400, 900)}\n\n{t[cut + 1:]}")
            elif r["kind"] == "para" and out and re.match(r"\((?:[ivx]+|\d+)\)", t) and rng.random() < 0.5:
                out[-1] += "\n" + t
            else:
                out.append(t)
        return "\n\n".join(out) + "\n", False
    raise ValueError(kind)


def score(clean, got, fuzzy: bool):
    by_id = dict(got)
    folded = {_fold(t) for _, t in got}
    stable, kept = [], []
    clean_folds = {_fold(t) for _, t in clean}
    for cid, t in clean:
        g = by_id.get(cid)
        if fuzzy:
            same = g is not None and difflib.SequenceMatcher(None, _fold(t), _fold(g)).ratio() >= 0.9
            stable.append(same)
            kept.append(same)
        else:
            stable.append(g is not None and _fold(g) == _fold(t))
            kept.append(_fold(t) in folded)
    if fuzzy:
        spurious = sum(1 for cid, _ in got if cid not in dict(clean))
    else:
        spurious = sum(1 for _, t in got if _fold(t) not in clean_folds)
    return stable, kept, spurious


def run(board, seeds: int):
    plan = [("1005", "T0", None), *[("1005", "T1", k) for k in ("plain headings", "hard wraps", "page headers", "OCR noise", "HTML round trip")],
            ("1005", "T3", "page breaks + glued lists"), ("1002", "T5", None)]
    cache = {}
    for reg, tier, kind in plan:
        if reg not in cache:
            got = cfpb_paragraphs(reg)
            if not got:
                continue
            cache[reg] = got
        rows, fname = cache[reg]
        ds = f"cfpb_{reg} ({fname})"
        for mname, fn in (("lblkit_split", lblkit_split), ("blank_line_split", naive_split)):
            clean = fn(to_text(rows))
            if mname == "lblkit_split" and kind in (None, "plain headings"):
                got = clean if kind is None else fn(to_text(rows, md=False))
                ids = {}
                for cid, t in got:
                    ids.setdefault(_fold(t), cid)
                ok = [ids.get(_fold(r["text"])) == g for r in rows if r["kind"] == "para"
                      and (g := official(r["label"], reg)) is not None]
                board.add("split", "official address", ds, tier, mname, "id_correct", stats.mean_ci(ok), n=len(ok),
                          variant=("clean text" if kind is None else kind) + " vs the CFPB's own paragraph labels")
            if kind is None:
                continue
            stable, kept, spur = [], [], 0
            for s in range(seeds):
                text, html = disturb(rows, kind, random.Random(500 + s))
                st, kp, sp = score(clean, fn(text, html=html), fuzzy=kind == "OCR noise")
                stable += st
                kept += kp
                spur += sp
            board.add("split", "same clauses after disturbance", ds, tier, mname, "id_stability", stats.mean_ci(stable),
                      n=len(stable), variant=kind)
            board.add("split", "same clauses after disturbance", ds, tier, mname, "text_match", stats.mean_ci(kept),
                      n=len(kept), variant=kind)
            v = 100 * spur / max(1, seeds * len(clean))
            board.add("split", "same clauses after disturbance", ds, tier, mname, "spurious_per_100", (v, v, v),
                      n=spur, variant=kind)
