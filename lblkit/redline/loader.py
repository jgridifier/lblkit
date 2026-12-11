"""Document loading for redlines.

Uses lblkit.io readers, with two differences that matter when comparing versions:

* headings are kept as clauses (a retitled section is a change), and
* PDFs are read with line geometry (pdfplumber when available): paragraphs are rebuilt
  from vertical gaps, first-line indents and enumerators, paragraphs that run across a
  page break are joined, and repeated running headers / footers / page numbers dropped.
  Plain page-by-page text extraction splits paragraphs at different places in two
  versions of the same rule, which shows up as false changes.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from pathlib import Path

import polars as pl

from .. import io as lio
from .structure import match_unit
from .text import leading_markers

_TERMINAL = (".", ":", ";", "?", "!", '."', ".”", ")", "—")


_CMT_HEAD = re.compile(r"^\d+[a-z]?(?:\([a-zA-Z0-9]{1,4}\))+\s+\S")


def _starts_block(text: str) -> bool:
    t = text.lstrip()
    if not t:
        return False
    if match_unit(t) or _CMT_HEAD.match(t):
        return True
    m, _ = leading_markers(t, max_markers=1)
    return bool(m)


def pdf_blocks(path: Path) -> list[tuple[str, int | None, bool | None]]:
    """Paragraph blocks from a PDF using line positions."""
    try:
        import pdfplumber
    except ImportError:  # fall back to the shared reader
        return lio.read_pdf(path)

    pages = []
    with pdfplumber.open(str(path)) as pdf:
        for pno, page in enumerate(pdf.pages, start=1):
            lines = []
            for ln in page.extract_text_lines(layout=False, strip=True, return_chars=True):
                txt = ln["text"].strip()
                if not txt:
                    continue
                sizes = [c.get("size", 0) for c in ln.get("chars", [])] or [0]
                lines.append({"text": txt, "x0": ln["x0"], "x1": ln["x1"], "top": ln["top"], "bottom": ln["bottom"],
                              "size": statistics.median(sizes)})
            pages.append((pno, float(page.width), float(page.height), lines))

    # running headers / footers: lines near the page edge whose text (digits removed) repeats
    edge_keys: Counter = Counter()
    for _, w, h, lines in pages:
        for ln in lines:
            if ln["top"] < 0.08 * h or ln["bottom"] > 0.92 * h:
                edge_keys[re.sub(r"\d+", "#", ln["text"])] += 1
    n_pages = max(1, len(pages))
    drop = {k for k, c in edge_keys.items() if c >= max(3, 0.3 * n_pages)}
    page_num = re.compile(r"^(?:page\s*)?#(?:\s*(?:of|/)\s*#)?$", re.I)

    all_lines = []
    for pno, w, h, lines in pages:
        kept = []
        for ln in lines:
            key = re.sub(r"\d+", "#", ln["text"])
            edge = ln["top"] < 0.08 * h or ln["bottom"] > 0.92 * h
            if edge and (key in drop or page_num.match(key)):
                continue
            kept.append(ln)
        for ln in kept:
            ln["page"] = pno
            ln["pw"] = w
        all_lines.append(kept)

    flat = [ln for lines in all_lines for ln in lines]
    if not flat:
        return []
    left = Counter(round(ln["x0"]) for ln in flat).most_common(1)[0][0]
    right = statistics.quantiles([ln["x1"] for ln in flat], n=10)[-1] if len(flat) > 10 else max(ln["x1"] for ln in flat)
    body_size = Counter(round(ln["size"], 1) for ln in flat).most_common(1)[0][0]
    heights = [ln["bottom"] - ln["top"] for ln in flat]
    lh = statistics.median(heights) if heights else 10.0
    gaps = []
    for lines in all_lines:
        for a, b in zip(lines, lines[1:]):
            g = b["top"] - a["bottom"]
            if 0 <= g < 3 * lh:
                gaps.append(g)
    tight = statistics.quantiles(gaps, n=10)[1] if len(gaps) >= 10 else (min(gaps) if gaps else 0.2 * lh)
    gap_break = tight + max(0.35 * lh, 2.0)

    blocks: list[tuple[str, int | None, bool | None]] = []
    cur: list[str] = []
    cur_page: int | None = None
    prev = None

    def flush():
        nonlocal cur
        if cur:
            text = ""
            for piece in cur:
                if text.endswith("-") and piece[:1].islower():
                    text = text[:-1] + piece  # re-join a hyphenated line break
                elif text:
                    text += " " + piece
                else:
                    text = piece
            blocks.append((text, cur_page, None))
        cur = []

    for lines in all_lines:
        for k, ln in enumerate(lines):
            new_block = False
            if prev is None:
                new_block = True
            elif k == 0:  # first line on a page: continue unless the last line was short
                prev_short = prev["x1"] < right - 0.12 * (right - left)
                new_block = (prev_short and prev["text"].endswith(_TERMINAL)) or _starts_block(ln["text"])
            else:
                g = ln["top"] - prev["bottom"]
                indent = ln["x0"] > left + 8 and prev["x0"] <= left + 2 and prev["x1"] >= right - 0.12 * (right - left)
                size_jump = abs(ln["size"] - prev["size"]) > 0.15 * body_size
                prev_short = prev["x1"] < right - 0.25 * (right - left) and prev["text"].endswith(_TERMINAL)
                new_block = g > gap_break or indent or size_jump or _starts_block(ln["text"]) or (
                    prev_short and ln["text"][:1].isupper()
                )
            if new_block:
                flush()
                cur_page = ln["page"]
            cur.append(ln["text"])
            prev = ln
    flush()
    return blocks


def load_document(src, doc_id: str) -> pl.DataFrame:
    """Load a file into the shared clause schema, keeping headings as clauses."""
    path = Path(src)
    suf = path.suffix.lower()
    if suf in lio._TABLE_SUFFIXES:
        return lio.load_corpus(path, doc_id=doc_id)
    if suf in (".html", ".htm", ".xhtml"):
        blocks = lio.read_html(path)
    elif suf == ".pdf":
        blocks = pdf_blocks(path)
    elif suf == ".docx":
        blocks = lio.read_docx(path)
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
        return text_document(text, doc_id)
    return lio.split_blocks([(t, p, False) for t, p, _ in blocks], doc_id)


def text_document(text: str, doc_id: str) -> pl.DataFrame:
    return lio.split_blocks([(b, None, False) for b in lio._blocks_from_text(text)], doc_id)
