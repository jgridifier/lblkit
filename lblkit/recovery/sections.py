"""Turn a plan into sections.

Plans are loaded with the shared `lblkit.io.load_corpus` (clause rows with a `heading`).
Plan documents mostly use Title Case headings that the generic splitter reads as short
clauses, so this module re-detects headings before grouping clauses into sections.
"""

from __future__ import annotations

import re
from pathlib import Path

import polars as pl

from .. import io as lio

SECTION_SCHEMA = {
    "section_id": pl.String,
    "doc_id": pl.String,
    "ordinal": pl.Int64,
    "title": pl.String,
    "level": pl.Int64,
    "path": pl.String,
    "page": pl.Int64,
    "clause_ids": pl.List(pl.String),
    "text": pl.String,
}

_SMALL = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or", "the", "to", "with", "its", "our", "vs", "via"}
_NUMBERED = re.compile(
    r"^(?:(?:Section|Part|Chapter|Annex|Appendix)\s+)?((?:[IVXLC]+|\d+|[A-Z])(?:\.(?:\d+|[A-Z])(?![a-z])){0,4})[.)]?\s+[A-Z]"
)
_COMMENT = re.compile(r"^\s*<!--.*?-->\s*$", re.S)
_MD = re.compile(r"^(#{1,6})\s+")


def _title_case_ratio(words: list[str]) -> float:
    cap = sum(1 for w in words if w[:1].isupper() or w[:1].isdigit() or w.lower() in _SMALL)
    return cap / max(1, len(words))


def looks_like_heading(text: str, next_text: str | None = None) -> tuple[bool, int]:
    """Heading test for one block. Returns (is_heading, level)."""
    t = text.strip()
    if not t:
        return False, 0
    m = _MD.match(t)
    if m:
        return True, len(m.group(1))
    if len(t) > 110 or t.endswith((".", ";", ",", ":")) and not t.endswith("..."):
        return False, 0
    words = re.findall(r"[A-Za-z0-9][\w'’&/\-]*", t)
    if not words or len(words) > 14:
        return False, 0
    if t[:1].islower():
        return False, 0
    letters = [c for c in t if c.isalpha()]
    upper = sum(c.isupper() for c in letters) / max(1, len(letters))
    num = _NUMBERED.match(t)
    level = 1
    if num:
        level = 1 + num.group(1).count(".")
    if upper > 0.8 and len(letters) >= 3:
        return True, level
    if _title_case_ratio(words) >= 0.85 and (num or len(words) >= 2 or (next_text and len(next_text) > len(t) * 2)):
        # a short Title Case line followed by longer prose
        if next_text is None or len(next_text) >= 40 or looks_like_heading(next_text)[0]:
            return True, level + (1 if not num and upper < 0.8 and len(words) > 6 else 0)
    if num and len(words) <= 10:
        return True, level
    return False, 0


def _is_file(s: str) -> bool:
    try:
        return Path(s).exists()
    except OSError:
        return False


def load_plan(source, doc_id: str | None = None) -> pl.DataFrame:
    """Path / folder / clause table / DataFrame / raw text -> clause table (lblkit.io schema)."""
    if isinstance(source, pl.DataFrame):
        return lio.load_corpus(source, doc_id=doc_id or "plan")
    if isinstance(source, str) and (
        "\n" in source or len(source) > 260  # raw text; checked first, since a long string
        # makes Path.exists() raise "File name too long" on some file systems
        or (" " in source.strip() and not _is_file(source)
            and not re.search(r"\.(pdf|docx|html?|md|markdown|txt|csv|parquet|jsonl?)$", source.strip(), re.I))
    ):
        return lio.split_text(source, doc_id or "plan")
    return lio.load_corpus(source, doc_id=doc_id)


def to_sections(clauses: pl.DataFrame, min_chars: int = 1) -> pl.DataFrame:
    """Group clause rows into sections.

    A new section starts at every heading: the io-level `heading` value changing, or a
    clause that itself looks like a heading (it then becomes the section title).
    """
    if clauses.height == 0:
        return pl.DataFrame([], schema=SECTION_SCHEMA)
    doc_ids = clauses["doc_id"].unique().to_list()
    doc_id = doc_ids[0] if len(doc_ids) == 1 else "plan"
    rows = clauses.sort("ordinal").to_dicts()
    sections: list[dict] = []
    cur: dict | None = None
    last_io_heading = object()
    stack: list[tuple[int, str]] = []

    def start(title: str, level: int, page):
        nonlocal cur
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        cur = {"title": title, "level": level, "path": " > ".join(s[1] for s in stack), "page": page, "clause_ids": [], "texts": []}
        sections.append(cur)

    for i, r in enumerate(rows):
        text = r["text"] or ""
        nxt = rows[i + 1]["text"] if i + 1 < len(rows) else None
        if r["heading"] != last_io_heading:
            last_io_heading = r["heading"]
            if r["heading"]:
                ok, lvl = looks_like_heading(r["heading"])
                start(r["heading"].lstrip("# ").strip(), lvl or 1, r["page"])
        if _COMMENT.match(text):
            continue  # markdown / html comment, not plan text
        is_head, lvl = looks_like_heading(text, nxt)
        if is_head:
            start(text.lstrip("# ").strip(), lvl, r["page"])
            continue
        if cur is None:
            start("(front matter)", 1, r["page"])
        cur["clause_ids"].append(r["clause_id"])
        cur["texts"].append(text)
    out = []
    k = 0
    for s in sections:
        body = " ".join(s["texts"]).strip()
        if len(body) < min_chars and not s["clause_ids"]:
            # empty heading: fold its title into the next section's path only
            continue
        out.append(
            {
                "section_id": f"{doc_id}:s{k:03d}",
                "doc_id": doc_id,
                "ordinal": k,
                "title": s["title"],
                "level": s["level"],
                "path": s["path"],
                "page": s["page"],
                "clause_ids": s["clause_ids"],
                "text": body,
            }
        )
        k += 1
    return pl.DataFrame(out, schema=SECTION_SCHEMA)
