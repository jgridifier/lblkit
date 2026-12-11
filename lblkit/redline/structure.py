"""Recover the citation path of every clause: "§ 1002.14(b)(3)(i)", "Art. 5(1)(a)".

Input is the shared clause table (lblkit.io.CLAUSE_SCHEMA). Output adds:

    idx       i64   0-based position (after dropping empty rows)
    unit      str   section / article / annex the clause sits in, "" if none found
    markers   str   enumerator chain inside the unit, e.g. "(b)(3)(i)"
    path      str   unit + markers, the human citation used in reports
    level     i64   depth: 0 = unit heading, 1 = (a), 2 = (1) ...
    is_head   bool  clause is a unit heading line ("§ 1002.14 Rules on ...", "Article 5")
    body      str   clause text with leading enumerators removed
"""

from __future__ import annotations

import re

import polars as pl

from .text import clean, leading_markers, marker_kinds

# Unit headings, most specific first. Group "unit" is the canonical short id.
_UNIT_PATTERNS = [
    (re.compile(r"^§+\s*(?P<num>\d+[A-Za-z]?\.\d+[a-z]?(?:-\d+)?)\b\s*(?P<rest>.*)$"), "§ {num}"),
    (re.compile(r"^(?:Article|Art\.)\s+(?P<num>\d+[a-z]{0,2})\b\.?\s*(?P<rest>.*)$", re.I), "Art. {num}"),
    (re.compile(r"^(?:Annex|ANNEX)\s+(?P<num>[IVXLC]+|[A-Z]|\d+)\b\.?\s*(?P<rest>.*)$"), "Annex {num}"),
    (re.compile(r"^Appendix\s+(?P<num>[A-Z]{1,2}(?:-\d+)?|\d+)\b\s*(?:to\s+Part\s+\d+)?\s*(?P<rest>.*)$", re.I), "App. {num}"),
    (re.compile(r"^Supplement\s+(?P<num>[IVX]+)\b\s*(?:to\s+Part\s+\d+)?\s*(?P<rest>.*)$", re.I), "Supp. {num}"),
    (re.compile(r"^(?:Section|Sec\.)\s+(?P<num>\d+(?:\.\d+)*[a-z]?)\b\.?\s*(?P<rest>.*)$", re.I), "Sec. {num}"),
    (re.compile(r"^(?:Recital)\s+\(?(?P<num>\d+)\)?\s*(?P<rest>.*)$", re.I), "Recital {num}"),
    (re.compile(r"^(?:Chapter|CHAPTER)\s+(?P<num>[IVXLC]+|\d+)\b\.?\s*(?P<rest>.*)$"), "Ch. {num}"),
    (re.compile(r"^(?:Title|TITLE)\s+(?P<num>[IVXLC]+|\d+)\b\.?\s*(?P<rest>.*)$"), "Title {num}"),
    (re.compile(r"^(?:Subpart)\s+(?P<num>[A-Z]{1,2})\b\s*(?P<rest>.*)$"), "Subpart {num}"),
    (re.compile(r"^(?:Part|PART)\s+(?P<num>\d+[A-Z]?|[IVXLC]+)\b\.?\s*(?P<rest>.*)$"), "Part {num}"),
]

# Interpretive / commentary headings inside CFR supplements: "Paragraph 14(b)(3)." or "Section 1002.14".
_INTERP = re.compile(r"^(?:Paragraph|Paragraphs)\s+(?P<num>\d+[a-z]?(?:\([a-zA-Z0-9]+\))+)", re.I)


def match_unit(text: str) -> tuple[str, str] | None:
    """Return (unit id, remainder) when text starts with a unit heading."""
    t = clean(text)
    m = _INTERP.match(t)
    if m:
        return f"cmt. {m.group('num')}", t[m.end():].strip(" .")
    for rx, fmt in _UNIT_PATTERNS:
        m = rx.match(t)
        if m:
            return fmt.format(num=m.group("num")), m.group("rest").strip()
    return None


def _looks_like_heading_rest(rest: str) -> bool:
    """Short title-ish remainder after a unit number (not a sentence of rule text)."""
    if not rest:
        return True
    if rest.startswith("("):
        return False
    if len(rest) > 160:
        return False
    return len(rest.split()) <= 22


class _Stack:
    """Enumerator stack with CFR / EU-style ambiguity resolution ("(i)" alpha vs roman)."""

    FIRST = 1

    def __init__(self) -> None:
        self.levels: list[tuple[str, int, str]] = []  # (kind, value, display)

    def reset(self) -> None:
        self.levels = []

    def push_marker(self, style: str, tok: str) -> None:
        readings = marker_kinds(style, tok)
        if not readings:
            return
        disp = f"({tok})" if style == "paren" else f"{tok}."
        # 1) continue an existing level (value = previous + 1), deepest first
        for depth in range(len(self.levels) - 1, -1, -1):
            kind, val, _ = self.levels[depth]
            for rk, rv in readings:
                if rk == kind and rv == val + 1:
                    del self.levels[depth:]
                    self.levels.append((rk, rv, disp))
                    return
        # 2) a first item opens a new child level. For "i"/"I" prefer roman unless the
        #    alpha reading continues something (already handled above).
        for rk, rv in readings:
            if rv == self.FIRST and not any(k == rk for k, _, _ in self.levels):
                self.levels.append((rk, rv, disp))
                return
        # 3) a gap (renumbering, missing paragraph): replace the deepest level of same kind
        for depth in range(len(self.levels) - 1, -1, -1):
            kind = self.levels[depth][0]
            for rk, rv in readings:
                if rk == kind:
                    del self.levels[depth:]
                    self.levels.append((rk, rv, disp))
                    return
        rk, rv = readings[-1] if len(readings) > 1 and readings[0][1] != self.FIRST else readings[0]
        self.levels.append((rk, rv, disp))

    def chain(self) -> str:
        return "".join(d for _, _, d in self.levels)


def add_structure(clauses: pl.DataFrame) -> pl.DataFrame:
    """Annotate a clause table with unit / markers / path / level / body."""
    rows = []
    stack = _Stack()
    unit = ""
    last_heading: str | None = None
    for r in clauses.iter_rows(named=True):
        text = clean(r.get("text") or "")
        if not text:
            continue
        heading = r.get("heading")
        if heading != last_heading:
            last_heading = heading
            hu = match_unit(heading) if heading else None
            if hu:
                unit = hu[0]
            stack.reset()
        is_head = False
        mu = match_unit(text)
        body = text
        if mu:
            u, rest = mu
            markers, rest2 = leading_markers(rest)
            if markers:  # "§ 1002.14(b)(3) Text" inline citation style
                unit = u
                stack.reset()
                for style, tok in markers:
                    stack.push_marker(style, tok)
                body = rest2
            elif _looks_like_heading_rest(rest):
                unit = u
                stack.reset()
                is_head = True
                body = rest
        if not is_head and not mu:
            markers, rest = leading_markers(text)
            for style, tok in markers:
                stack.push_marker(style, tok)
            if markers:
                body = rest
        chain = "" if is_head else stack.chain()
        sep = " " if (unit and chain and not chain.startswith("(")) else ""
        path = (unit + sep + chain) if unit else (chain or "")
        rows.append(
            {
                **r,
                "text": text,
                "unit": unit,
                "markers": chain,
                "path": path,
                "level": 0 if is_head else len(stack.levels),
                "is_head": is_head,
                "body": body.strip(),
            }
        )
    schema = dict(clauses.schema)
    schema.update(
        {"unit": pl.String, "markers": pl.String, "path": pl.String, "level": pl.Int64, "is_head": pl.Boolean, "body": pl.String}
    )
    df = pl.DataFrame(rows, schema=schema)
    return df.with_row_index("idx").with_columns(pl.col("idx").cast(pl.Int64))
