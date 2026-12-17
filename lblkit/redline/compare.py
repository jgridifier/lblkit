"""`compare(old, new)`: clause-aligned redline and material-change extraction."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from ..io import load_corpus
from ..schema import Finding, Result
from .align import AlignParams, align
from .loader import load_document, text_document
from .classify import SCORES, ChangeFacts, classify_modified, classify_whole, inline_diff, top_category
from .structure import add_structure

METHOD = "redline/clause-align+rules"

CHANGES_SCHEMA = {
    "id": pl.String,
    "kind": pl.String,
    "severity": pl.String,
    "score": pl.Float64,
    "confidence": pl.Float64,
    "change": pl.String,
    "old_path": pl.String,
    "new_path": pl.String,
    "summary": pl.String,
    "categories": pl.String,
    "old_text": pl.String,
    "new_text": pl.String,
    "old_page": pl.Int64,
    "new_page": pl.Int64,
}


@dataclass
class RedlineResult(Result):
    """A `lblkit.schema.Result` plus the clause tables and alignment behind it."""

    old_clauses: Any = None
    new_clauses: Any = None
    alignment: Any = None

    # ------------------------------------------------------------------ tables
    def changes(self, min_score: float = 0.0) -> pl.DataFrame:
        """One row per finding, with paths, summary and texts (Polars)."""
        rows = []
        for f in self.findings:
            if f.score < min_score:
                continue
            ev = f.evidence
            rows.append(
                {
                    "id": f.id,
                    "kind": f.kind,
                    "severity": f.severity,
                    "score": f.score,
                    "confidence": ev.get("confidence"),
                    "change": ev.get("change"),
                    "old_path": ev.get("old_path"),
                    "new_path": ev.get("new_path"),
                    "summary": ev.get("summary"),
                    "categories": ", ".join(ev.get("categories", [])),
                    "old_text": ev.get("old_text"),
                    "new_text": ev.get("new_text"),
                    "old_page": ev.get("old_page"),
                    "new_page": ev.get("new_page"),
                }
            )
        return pl.DataFrame(rows, schema=CHANGES_SCHEMA)

    # ------------------------------------------------------------------ renderers
    def to_html(self, **kw) -> str:
        from .render_html import render_html

        return render_html(self, **kw)

    def write_html(self, path: str | Path, **kw) -> Path:
        p = Path(path)
        p.write_text(self.to_html(**kw), encoding="utf-8")
        return p

    def write_docx(self, path: str | Path, **kw) -> Path:
        from .render_docx import render_docx

        return render_docx(self, path, **kw)

    def write_csv(self, path: str | Path, min_score: float = 0.0) -> Path:
        p = Path(path)
        self.changes(min_score).write_csv(p)
        return p


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _is_text(s: str) -> bool:
    """A string is document text (not a path) if it has a newline or is too long for a path."""
    if "\n" in s or len(s) > 1024:
        return True
    try:
        return not Path(s).exists() and not Path(s).suffix
    except OSError:
        return True


def _clause_list(src, did: str) -> pl.DataFrame:
    """A list of clause strings, or a dict {clause id: text}, as a clause table."""
    if isinstance(src, dict):
        ids, texts = [str(k) for k in src], [str(v) for v in src.values()]
    else:
        texts = [str(t) for t in src]
        ids = [f"{did}:{i + 1}" for i in range(len(texts))]
    return pl.DataFrame({"clause_id": ids, "text": texts})


def _load(src, doc_id: str | None, default_id: str) -> tuple[pl.DataFrame, dict]:
    if isinstance(src, (list, tuple, dict)):
        did = doc_id or default_id
        df = load_corpus(_clause_list(src, did), doc_id=did)
        return df, {"doc_id": did, "kind": "clauses", "rows": df.height}
    if isinstance(src, pl.DataFrame):
        df = load_corpus(src, doc_id=doc_id or default_id)
        return df, {"doc_id": doc_id or default_id, "kind": "table", "rows": src.height}
    if isinstance(src, str) and _is_text(src):
        df = text_document(src, doc_id or default_id)
        return df, {"doc_id": doc_id or default_id, "kind": "text", "chars": len(src)}
    path = Path(src)
    if not path.exists():
        raise FileNotFoundError(path)
    did = doc_id or default_id
    df = load_document(path, did)
    return df, {"doc_id": did, "file": path.name, "sha256_16": _sha(path), "format": path.suffix.lower().lstrip(".")}


def _confidence(align_score: float | None, rule_conf: float) -> float:
    a = 1.0 if align_score is None else max(0.0, min(1.0, align_score))
    return round(a * rule_conf, 4)


def compare(
    old,
    new,
    *,
    old_id: str | None = None,
    new_id: str | None = None,
    threshold: float = 0.42,
    include_editorial: bool = True,
    include_renumbering: bool = True,
    min_score: float = 0.0,
    max_diff_chars: int = 4000,
) -> RedlineResult:
    """Compare two versions of a document clause by clause.

    old, new: a path (PDF, DOCX, HTML, Markdown/text), a clause table (Polars DataFrame
        with id + text columns), the document text itself as a string, or a list of clause
        strings (a dict {clause id: text} keeps your ids). Lists need no splitting, so one
        clause per side is a cheap pair-at-a-time call:
            compare(["Each firm must report within 10 days."], ["Each firm may report within 15 days."])
    threshold: minimum similarity for two non-identical clauses to count as the same
        clause (lower pairs more aggressively; added/deleted otherwise).
    Returns a RedlineResult (a lblkit Result): `.findings` are the material changes,
        `.changes()` is a Polars table, `.write_html()` / `.write_docx()` give redlines.
    """
    old_raw, old_info = _load(old, old_id, "old")
    new_raw, new_info = _load(new, new_id, "new")
    o = add_structure(old_raw)
    n = add_structure(new_raw)
    params = AlignParams(threshold=threshold)
    al = align(o, n, params)

    O = o.to_dicts()
    N = n.to_dicts()
    findings: list[Finding] = []
    renum_groups: dict[tuple[str, str], list[tuple[dict, dict]]] = {}
    reseg_old: list[dict] = []
    reseg_new: list[dict] = []
    counts = {"equal": 0, "modified": 0, "added": 0, "deleted": 0, "moved": 0, "renumbered": 0,
              "split": 0, "merged": 0, "resegmented": 0}

    def ev_base(oc: dict | None, nc: dict | None, change: str, a: dict) -> dict:
        return {
            "change": change,
            "old_path": oc["path"] if oc else None,
            "new_path": nc["path"] if nc else None,
            "old_text": oc["text"] if oc else None,
            "new_text": nc["text"] if nc else None,
            "old_page": oc.get("page") if oc else None,
            "new_page": nc.get("page") if nc else None,
            "alignment_score": round(float(a["score"]), 4) if a.get("score") is not None else None,
            "alignment_certainty": round(float(a["certainty"]), 4) if a.get("certainty") is not None else None,
            "alignment_method": a.get("method"),
            "moved": bool(a.get("moved")),
            "renumbered": bool(a.get("renumbered")),
        }

    for a in al.iter_rows(named=True):
        oc = O[a["old_idx"]] if a["old_idx"] is not None else None
        nc = N[a["new_idx"]] if a["new_idx"] is not None else None
        op = a["op"]
        if op == "reseg":
            counts["resegmented"] += 1
            reseg_old.append(oc)
            continue
        if a.get("relation") == "resegmented" and nc is not None:
            reseg_new.append(nc)
        counts[op] += 1
        if a["moved"]:
            counts["moved"] += 1
        if op == "equal":
            if a["moved"]:
                ev = ev_base(oc, nc, "moved", a)
                ev.update(categories=["clause_moved"], summary=f"moved from {oc['path'] or 'position ' + str(oc['idx'])}",
                          confidence=_confidence(a.get("certainty", a["score"]), 0.95), diff=[["equal", nc["body"]]])
                findings.append(Finding(
                    kind="clause_moved", score=SCORES["clause_moved"], method=METHOD,
                    reason=f"{nc['path'] or 'Clause'} has the same text but moved (was {oc['path'] or 'elsewhere'}).",
                    source=[oc["clause_id"]], target=[nc["clause_id"]], evidence=ev))
            elif a["renumbered"]:
                counts["renumbered"] += 1
                key = (oc["unit"] or "", nc["unit"] or "")
                renum_groups.setdefault(key, []).append((oc, nc))
            continue

        if op == "modified":
            if oc["is_head"] or nc["is_head"]:
                facts = ChangeFacts()
                ops, segs, frac = inline_diff(oc["body"], nc["body"])
                facts.segments, facts.changed_fraction = segs, frac
                facts.add("heading_changed")
                facts.score, facts.rule_conf = SCORES["heading_changed"], 0.9
                facts.summary = f'heading "{oc["body"][:60]}" → "{nc["body"][:60]}"'
            else:
                facts = classify_modified(oc["body"], nc["body"])
            if a["moved"]:
                facts.add("clause_moved")
            if a["renumbered"]:
                facts.add("renumbered")
            kind = top_category(facts.categories, facts.changed_fraction)
            if not include_editorial and kind == "editorial":
                continue
            ops, _, _ = inline_diff(oc["body"], nc["body"])
            ev = ev_base(oc, nc, "modified", a)
            ev.update(
                categories=facts.categories, triggers=facts.triggers, summary=facts.summary,
                changed_fraction=round(facts.changed_fraction, 4),
                confidence=_confidence(a.get("certainty", a["score"]), facts.rule_conf),
                diff=[[t, x] for t, x in ops] if sum(len(x) for _, x in ops) <= max_diff_chars else None,
            )
            where = nc["path"] or oc["path"] or nc['clause_id']
            moved_note = f" (was {oc['path']})" if (oc["path"] and oc["path"] != nc["path"]) else ""
            findings.append(Finding(
                kind=kind, score=facts.score, method=METHOD,
                reason=f"{where}{moved_note}: {facts.summary}.",
                source=[oc["clause_id"]], target=[nc["clause_id"]], evidence=ev))
            continue

        added = op == "added"
        c = nc if added else oc
        facts = classify_whole(c["body"], added=added)
        ev = ev_base(oc, nc, op, a)
        rel = a.get("relation")
        if rel:
            other = O[a["related_idx"]] if added else N[a["related_idx"]]
            facts.add("content_split" if added else "content_merged")
            ev["related_path"] = other["path"]
            ev["related_clause_id"] = other["clause_id"]
            counts["split" if added else "merged"] += 1
            kind = "content_split" if added else "content_merged"
            score = SCORES[kind]
            summary = (f"split out of {other['path'] or 'an existing clause'} (text already there)" if added
                       else f"folded into {other['path'] or 'another clause'} (text still there)")
        else:
            kind = top_category(facts.categories)
            score = facts.score
            first = " ".join(c["body"].split()[:14])
            summary = ("new clause: " if added else "removed clause: ") + f'"{first}…"'
            if c.get("is_head") and kind in ("clause_added", "clause_deleted"):
                # a bare heading line: its body clauses carry the substance
                score = SCORES["heading_changed"]
                summary = ("new heading: " if added else "removed heading: ") + f'"{first}"'
        conf = _confidence(1.0 - 0.5 * float(a["score"] or 0.0), facts.rule_conf)
        ev.update(categories=facts.categories, triggers=facts.triggers, summary=summary, confidence=conf,
                  changed_fraction=1.0, diff=[["insert" if added else "delete", c["body"]]])
        where = c["path"] or c['clause_id']
        findings.append(Finding(
            kind=kind, score=score, method=METHOD,
            reason=f"{where}: {summary}.",
            source=[] if added else [oc["clause_id"]], target=[nc["clause_id"]] if added else [],
            evidence=ev))

    if include_renumbering:
        for (ou, nu), pairs in renum_groups.items():
            examples = [f"{a['path'] or '?'} → {b['path'] or '?'}" for a, b in pairs[:6]]
            unit = nu or ou or "document"
            more = f" (+{len(pairs) - 6} more)" if len(pairs) > 6 else ""
            findings.append(Finding(
                kind="renumbered", score=SCORES["renumbered"], method=METHOD,
                reason=f"{unit}: {len(pairs)} clause(s) renumbered with unchanged text: {'; '.join(examples)}{more}.",
                source=[a["clause_id"] for a, _ in pairs], target=[b["clause_id"] for _, b in pairs],
                evidence={"change": "renumbered", "categories": ["renumbered"], "old_path": ou, "new_path": nu,
                          "summary": f"{len(pairs)} renumbered", "pairs": [[a["path"], b["path"]] for a, b in pairs],
                          "confidence": 0.95}))

    if reseg_old and include_editorial:
        units = sorted({c["unit"] or "document" for c in reseg_new + reseg_old})
        findings.append(Finding(
            kind="resegmented", score=SCORES["resegmented"], method=METHOD,
            reason=(f"{len(reseg_old)} old paragraph(s) re-split into {len(reseg_new)} with the same wording "
                    f"(in {', '.join(units[:5])}{'…' if len(units) > 5 else ''}); usually layout or page breaks."),
            source=[c["clause_id"] for c in reseg_old], target=[c["clause_id"] for c in reseg_new],
            evidence={"change": "resegmented", "categories": ["resegmented"], "old_path": None, "new_path": None,
                      "summary": f"{len(reseg_old)} → {len(reseg_new)} paragraphs, same words",
                      "old_paths": [c["path"] for c in reseg_old], "new_paths": [c["path"] for c in reseg_new],
                      "confidence": 0.99}))

    if min_score > 0:
        findings = [f for f in findings if f.score >= min_score]

    res = RedlineResult(
        tool="redline",
        findings=findings,
        inputs={"old": {**old_info, "clauses": o.height}, "new": {**new_info, "clauses": n.height}},
        params={"threshold": threshold, "include_editorial": include_editorial,
                "include_renumbering": include_renumbering, "min_score": min_score,
                "align": {k: v for k, v in asdict(params).items() if k != "extra"}},
        summary={"clauses": counts},
        old_clauses=o, new_clauses=n, alignment=al,
    )
    if o.height == 0 or n.height == 0:
        res.warnings.append("one document produced no clauses; check the input format")
    res.finalize()
    return res
