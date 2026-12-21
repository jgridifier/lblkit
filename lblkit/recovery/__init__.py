"""lblkit.recovery: compare bank recovery and resolution plans.

    from lblkit.recovery import compare, check

    res = compare("plan_2025.pdf", "plan_2026.pdf", requirements="us-165d-public")
    res.write("diff.json")              # lblkit Result JSON
    res.to_frame()                      # findings as a Polars table

    res = check("plan_2026.pdf", requirements="eu-brrd-annex-a+eu-eba-gl-2021-11")

Inputs are anything `lblkit.io.load_corpus` reads (PDF, DOCX, HTML, Markdown, text, a
Polars clause table) or a raw text string. Requirement catalogs: see `list_catalogs()`.

Finding kinds (tool "recovery"):
  section_matched, section_added, section_removed, section_split, section_merged,
  text_added, text_removed, text_modified, text_moved, figure_changed,
  option_added/removed, indicator_added/removed, scenario_added/removed,
  strategy_added/removed, threshold_changed, entity_added/removed,
  requirement_covered/partial/missing, requirement_coverage_changed
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl

from ..schema import Result
from .align import Alignment, align_sections
from .catalogs import list_catalogs, load_catalog
from .checklist import change_findings, check_sections, checklist_frame, coverage_findings
from .diff import item_differences, section_findings, text_differences
from .sections import load_plan, to_sections

__all__ = ["compare", "check", "align", "sections", "list_catalogs", "load_catalog", "Alignment", "KINDS"]

KINDS = {
    "section_matched", "section_added", "section_removed", "section_split", "section_merged",
    "text_added", "text_removed", "text_modified", "text_restated", "text_reworded", "text_moved", "figure_changed", "responsibility_changed", "table_changed",
    "option_added", "option_removed", "indicator_added", "indicator_removed",
    "scenario_added", "scenario_removed", "strategy_added", "strategy_removed",
    "threshold_changed", "entity_added", "entity_removed",
    "requirement_covered", "requirement_partial", "requirement_missing", "requirement_coverage_changed",
}


def _doc_id(source, default: str) -> str:
    if isinstance(source, (str, Path)) and Path(str(source)).suffix and len(str(source)) < 400 and "\n" not in str(source):
        return Path(str(source)).stem
    if isinstance(source, pl.DataFrame) and "doc_id" in source.columns and source.height:
        return str(source["doc_id"][0])
    return default


def _describe(source) -> str:
    if isinstance(source, pl.DataFrame):
        return f"<clause table, {source.height} rows>"
    s = str(source)
    return s if len(s) < 200 and "\n" not in s else f"<text, {len(s)} chars>"


def sections(plan, doc_id: str | None = None) -> pl.DataFrame:
    """Load a plan and return its section table."""
    return to_sections(load_plan(plan, doc_id or _doc_id(plan, "plan")))


def align(plan_a, plan_b, threshold: float = 0.22) -> pl.DataFrame:
    """Section-by-section alignment of two plans as a Polars table."""
    a = sections(plan_a, _doc_id(plan_a, "A"))
    b = sections(plan_b, _doc_id(plan_b, "B"))
    if a["doc_id"][0] == b["doc_id"][0] if a.height and b.height else False:
        b = sections(plan_b, b["doc_id"][0] + "_b")
    return align_sections(a, b, threshold=threshold).to_frame(a, b)


def compare(
    plan_a,
    plan_b=None,
    requirements: str | Path | dict | None = None,
    *,
    doc_ids: tuple[str, str] | None = None,
    align_threshold: float = 0.22,
    sentence_threshold: float = 0.5,
    include_text: bool = True,
    include_matched: bool = True,
    min_score: float = 0.0,
) -> Result:
    """Compare two plans (or versions of one plan), optionally against a requirement catalog.

    With plan_b=None this is the same as check(plan_a, requirements).
    Returns an lblkit Result (tool="recovery"); tables are in res.metrics["tables"] only as
    counts. Use `tables(res)` for the alignment and checklist as Polars frames.
    """
    if plan_b is None:
        if requirements is None:
            raise ValueError("give a second plan, a requirements catalog, or both")
        return check(plan_a, requirements, doc_id=doc_ids[0] if doc_ids else None)
    ida, idb = doc_ids or (_doc_id(plan_a, "A"), _doc_id(plan_b, "B"))
    if ida == idb:
        ida, idb = ida + "_a", idb + "_b"
    cl_a, cl_b = load_plan(plan_a, ida), load_plan(plan_b, idb)
    sec_a, sec_b = to_sections(cl_a), to_sections(cl_b)
    warnings: list[str] = []
    for name, s, c in (("A", sec_a, cl_a), ("B", sec_b, cl_b)):
        if c.height == 0:
            warnings.append(f"plan {name} has no text")
        elif s.height <= 1:
            warnings.append(f"plan {name}: no headings found, so the whole plan is one section; alignment is sentence-level only")
    al = align_sections(sec_a, sec_b, threshold=align_threshold)
    findings = section_findings(sec_a, sec_b, al)
    if not include_matched:
        findings = [f for f in findings if f.kind != "section_matched"]
    if include_text:
        findings += text_differences(sec_a, sec_b, cl_a, cl_b, al, match_threshold=sentence_threshold)
    findings += item_differences(cl_a, cl_b)
    summary: dict[str, Any] = {
        "plan_a": {"doc_id": ida, "clauses": cl_a.height, "sections": sec_a.height},
        "plan_b": {"doc_id": idb, "clauses": cl_b.height, "sections": sec_b.height},
        "alignment": {"matched": len(al.pairs), "only_in_a": len(al.only_a), "only_in_b": len(al.only_b),
                      "splits": len(al.splits), "merges": len(al.merges)},
    }
    params: dict[str, Any] = {"align_threshold": align_threshold, "sentence_threshold": sentence_threshold,
                              "include_text": include_text, "min_score": min_score}
    if requirements is not None:
        cat = load_catalog(requirements)
        cov_a, cov_b = check_sections(sec_a, cat), check_sections(sec_b, cat)
        findings += coverage_findings(cov_a, cat, "Plan A") + coverage_findings(cov_b, cat, "Plan B")
        findings += change_findings(cov_a, cov_b)
        summary["requirements"] = {"catalog": cat["id"], "plan_a": _status_counts(cov_a), "plan_b": _status_counts(cov_b)}
        params["requirements"] = cat["id"]
        warnings += _plan_type_warning(cl_b, cat, "plan B") or _plan_type_warning(cl_a, cat, "plan A")
    findings = [f for f in findings if f.score >= min_score or f.kind.startswith("requirement_")]
    res = Result(tool="recovery", findings=findings,
                 inputs={"plan_a": _describe(plan_a), "plan_b": _describe(plan_b)},
                 params=params, summary=summary, warnings=warnings)
    res.summary["by_category"] = _by_category(findings)
    return res.finalize()


def _plan_type_warning(cl: pl.DataFrame, cat: dict[str, Any], name: str = "the plan") -> list[str]:
    """A recovery plan checked against a resolution catalog (or the reverse) misses most requirements
    by design. Plans name themselves, so count what this one calls itself."""
    if cl.height == 0 or "text" not in cl.columns:
        return []
    t = " ".join(cl["text"].to_list()).lower()
    rec, res = t.count("recovery plan"), t.count("resolution plan")
    want = cat.get("plan_type")
    says = "recovery" if rec >= 2 and rec > 3 * res else "resolution" if res >= 2 and res > 3 * rec else None
    if says and want and says != want:
        return [f"{name} calls itself a {says} plan ('{says} plan' {max(rec, res)} times), but {cat['id']} lists "
                f"what a {want} plan must contain, so many requirements will read as missing by design. "
                "describe topic=catalogs lists the catalogs with their plan type."]
    return []


def check(plan, requirements, doc_id: str | None = None) -> Result:
    """Requirements checklist for one plan: covered / partial / missing per requirement."""
    did = doc_id or _doc_id(plan, "plan")
    cl = load_plan(plan, did)
    sec = to_sections(cl)
    cat = load_catalog(requirements)
    cov = check_sections(sec, cat)
    res = Result(tool="recovery", findings=coverage_findings(cov, cat, "The plan"),
                 inputs={"plan": _describe(plan)}, params={"requirements": cat["id"]},
                 summary={"plan": {"doc_id": did, "clauses": cl.height, "sections": sec.height},
                          "requirements": {"catalog": cat["id"], "plan": _status_counts(cov)}})
    if sec.height <= 1:
        res.warnings.append("no headings found, so evidence is located at whole-document level")
    res.warnings += _plan_type_warning(cl, cat)
    return res.finalize()


def tables(res: Result) -> dict[str, pl.DataFrame]:
    """Polars views of a recovery Result: findings, checklist (one row per plan x requirement)."""
    out = {"findings": res.to_frame()}
    rows = [{"plan": f.evidence.get("plan"), "requirement_id": f.evidence.get("requirement_id"), "facet": f.label,
             "status": f.evidence.get("status"), "confidence": f.evidence.get("confidence"),
             "section": "; ".join(f.evidence.get("section_titles", [])), "snippet": f.evidence.get("snippet", "")}
            for f in res.findings if f.kind in ("requirement_covered", "requirement_partial", "requirement_missing")]
    if rows:
        out["checklist"] = pl.DataFrame(rows).sort(["requirement_id", "plan"])
    return out


def _status_counts(cov) -> dict[str, int]:
    d = {"covered": 0, "partial": 0, "missing": 0}
    for c in cov:
        d[c.status] += 1
    return d


def _by_category(findings) -> dict[str, int]:
    d: dict[str, int] = {}
    for f in findings:
        if f.kind in ("section_matched", "text_moved") or f.kind.startswith("requirement_"):
            continue
        k = f.label or "other"
        d[k] = d.get(k, 0) + 1
    return dict(sorted(d.items(), key=lambda kv: -kv[1]))
