"""Word redline: the new version written as tracked changes against the old one.

Open it in Word (Review > Track Changes) and every insertion and deletion shows as a
real revision that can be accepted or rejected. Material changes also get a margin
comment with their kind, severity and summary, and a summary table opens the file.
Needs python-docx (``pip install lblkit[docx]``).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from .._optional import MissingExtra
from .classify import inline_diff

if TYPE_CHECKING:  # pragma: no cover
    from .compare import RedlineResult

_SEV_ORDER = {"high": 0, "medium": 1, "low": 2, "info": 3}


def _require_docx():
    try:
        import docx  # noqa: F401
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
    except ImportError as e:  # pragma: no cover
        raise MissingExtra("Word output needs python-docx: pip install 'lblkit[docx]'") from e
    import docx

    return docx, OxmlElement, qn


class _Revisions:
    """Wraps python-docx runs in w:ins / w:del revision marks."""

    def __init__(self, author: str, OxmlElement, qn):
        self.author = author
        self.date = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.next_id = 100000  # clear of comment ids
        self.E = OxmlElement
        self.qn = qn

    def _mark(self, tag: str):
        el = self.E(tag)
        el.set(self.qn("w:id"), str(self.next_id))
        el.set(self.qn("w:author"), self.author)
        el.set(self.qn("w:date"), self.date)
        self.next_id += 1
        return el

    def wrap(self, run, kind: str) -> None:
        """kind 'ins' or 'del'. Deleted text must live in w:delText."""
        r = run._r
        parent = r.getparent()
        wrapper = self._mark("w:ins" if kind == "ins" else "w:del")
        parent.replace(r, wrapper)
        wrapper.append(r)
        if kind == "del":
            for t in r.findall(self.qn("w:t")):
                t.tag = self.qn("w:delText")

    def mark_paragraph(self, paragraph, kind: str) -> None:
        """Mark the paragraph mark itself inserted or deleted, so a whole added or
        removed clause is accepted or rejected as one unit."""
        pPr = paragraph._p.get_or_add_pPr()
        rPr = pPr.find(self.qn("w:rPr"))
        if rPr is None:
            rPr = self.E("w:rPr")
            pPr.append(rPr)
        rPr.append(self._mark("w:ins" if kind == "ins" else "w:del"))


def _add(paragraph, text: str, *, bold=False, italic=False, size=None, color=None):
    from docx.shared import Pt, RGBColor

    run = paragraph.add_run(text)
    run.bold = bold or None
    run.italic = italic or None
    if size:
        run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    return run


def render_docx(res: "RedlineResult", path: str | Path, *, author: str = "lblkit redline",
                comments: bool = True, min_comment_score: float = 0.2,
                summary_table: bool = True, title: str | None = None) -> Path:
    """Write ``path`` (.docx). The body is the new text with tracked changes against
    the old text; unchanged clauses are plain. Returns the path."""
    docx, OxmlElement, qn = _require_docx()
    from docx.enum.text import WD_BREAK  # noqa: F401
    from docx.shared import Pt

    path = Path(path)
    doc = docx.Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)
    rev = _Revisions(author, OxmlElement, qn)

    old_name = res.inputs.get("old", {}).get("file") or res.inputs.get("old", {}).get("doc_id", "old")
    new_name = res.inputs.get("new", {}).get("file") or res.inputs.get("new", {}).get("doc_id", "new")
    doc.add_heading(title or f"Redline: {old_name} to {new_name}", level=1)
    cl = res.summary.get("clauses", {})
    p = doc.add_paragraph()
    _add(p, (f"{cl.get('modified', 0)} modified, {cl.get('added', 0)} added, {cl.get('deleted', 0)} deleted, "
             f"{cl.get('moved', 0)} moved, {cl.get('renumbered', 0)} renumbered only. "
             "Clauses are aligned by content, so renumbered and moved clauses are compared with their "
             "real counterpart. Severity is a rule-based materiality score, not a legal opinion."),
         italic=True, size=9, color="555555")

    findings = sorted(res.findings, key=lambda f: (_SEV_ORDER.get(f.severity, 9), -f.score))
    material = [f for f in findings if f.severity in ("high", "medium", "low")]
    if summary_table and material:
        doc.add_heading(f"Material changes ({len(material)})", level=2)
        t = doc.add_table(rows=1, cols=4)
        t.style = "Light Grid Accent 1"
        for cell, h in zip(t.rows[0].cells, ("Severity", "Kind", "Where", "What changed")):
            cell.text = h
        for f in material:
            ev = f.evidence
            loc = ev.get("new_path") or ev.get("old_path") or ""
            if ev.get("old_path") and ev.get("new_path") and ev["old_path"] != ev["new_path"]:
                loc = f"{ev['old_path']} → {ev['new_path']}"
            row = t.add_row().cells
            row[0].text = f.severity
            row[1].text = f.kind
            row[2].text = loc
            row[3].text = ev.get("summary") or f.reason
        doc.add_heading("Redline", level=2)

    # findings per clause, for margin comments
    by_new: dict[str, list] = {}
    by_old: dict[str, list] = {}
    for f in findings:
        if f.score < min_comment_score:
            continue
        if f.target:
            by_new.setdefault(f.target[0], []).append(f)
        elif f.source:
            by_old.setdefault(f.source[0], []).append(f)

    O = res.old_clauses.to_dicts()
    N = res.new_clauses.to_dicts()
    last_heading = None
    for r in res.alignment.to_dicts():
        op = r["op"]
        if op == "reseg":
            continue  # old pieces of re-split text: the new pieces carry it
        oc = O[r["old_idx"]] if r["old_idx"] is not None else None
        nc = N[r["new_idx"]] if r["new_idx"] is not None else None
        c = nc or oc
        head = c.get("heading")
        if head and head != last_heading:
            doc.add_heading(head, level=3)
            last_heading = head
        para = doc.add_paragraph()
        bold = bool(c.get("is_head"))
        runs = []
        wraps: list = []  # (run, kind) applied after the comment is anchored
        if op == "added":
            run = _add(para, nc["text"], bold=bold)
            wraps.append((run, "ins"))
            rev.mark_paragraph(para, "ins")
            runs.append(run)
        elif op == "deleted":
            run = _add(para, oc["text"], bold=bold)
            wraps.append((run, "del"))
            rev.mark_paragraph(para, "del")
            runs.append(run)
        elif op == "modified" or (op == "equal" and oc and nc and oc["text"] != nc["text"]):
            o_pre = oc["text"][: len(oc["text"]) - len(oc["body"])] if oc["text"].endswith(oc["body"]) else ""
            n_pre = nc["text"][: len(nc["text"]) - len(nc["body"])] if nc["text"].endswith(nc["body"]) else ""
            if o_pre != n_pre:
                if o_pre:
                    run = _add(para, o_pre, bold=bold)
                    wraps.append((run, "del"))
                    runs.append(run)
                if n_pre:
                    run = _add(para, n_pre, bold=bold)
                    wraps.append((run, "ins"))
                    runs.append(run)
            elif n_pre:
                runs.append(_add(para, n_pre, bold=bold))
            ops, _, _ = inline_diff(oc["body"], nc["body"])
            for kind, txt in ops:
                if not txt:
                    continue
                run = _add(para, txt, bold=bold)
                if kind == "insert":
                    wraps.append((run, "ins"))
                elif kind == "delete":
                    wraps.append((run, "del"))
                runs.append(run)
        else:
            runs.append(_add(para, c["text"], bold=bold))

        notes = []
        if nc is not None:
            notes += by_new.get(nc["clause_id"], [])
        elif oc is not None:
            notes += by_old.get(oc["clause_id"], [])
        if r["moved"] and oc is not None and not any(f.kind == "clause_moved" for f in notes):
            notes = notes + [None]
        if comments and notes and runs:
            lines = []
            for f in notes:
                if f is None:
                    lines.append(f"Moved from {oc['path'] or 'elsewhere'}.")
                    continue
                lines.append(f"[{f.severity}] {f.kind}: {f.evidence.get('summary') or f.reason}")
            try:
                doc.add_comment(runs, text="\n".join(lines), author=author, initials="LBL")
            except Exception:  # older python-docx without comments: keep the redline
                comments = False
        for run, kind in wraps:
            rev.wrap(run, kind)

    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))
    return path
