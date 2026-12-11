"""A one-file HTML report for a recovery Result: summary, changes by category, checklist.

The coverage chart uses Altair when it is installed (extra `charts`) and is skipped
otherwise. The page loads vega-embed from a CDN to draw the chart; everything else is
plain HTML.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import polars as pl

from ..schema import Result

_CSS = """
body{font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;color:#1d1d1f}
h1{font-size:22px}h2{font-size:17px;margin-top:2em;border-bottom:1px solid #ddd;padding-bottom:.2em}
table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid #eee;padding:4px 6px;text-align:left;vertical-align:top}
th{background:#f6f6f6}.high{color:#b00020;font-weight:600}.medium{color:#a15c00}.low{color:#555}.info{color:#999}
.covered{color:#1b7f3b}.partial{color:#a15c00}.missing{color:#b00020;font-weight:600}.muted{color:#777}
"""

_ORDER = {"high": 0, "medium": 1, "low": 2, "info": 3}


def _e(x) -> str:
    return html.escape("" if x is None else str(x))


def coverage_chart(res: Result):
    """Altair heatmap: requirement x plan coloured by status (None if altair is missing)."""
    try:
        import altair as alt
    except ImportError:
        return None
    rows = [{"plan": f.evidence.get("plan"), "requirement": f.evidence.get("requirement_id"), "status": f.evidence.get("status"),
             "confidence": f.evidence.get("confidence")}
            for f in res.findings if f.kind in ("requirement_covered", "requirement_partial", "requirement_missing")]
    if not rows:
        return None
    df = pl.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_rect()
        .encode(
            x=alt.X("plan:N", title=None),
            y=alt.Y("requirement:N", title=None, sort=None),
            color=alt.Color("status:N", scale=alt.Scale(domain=["covered", "partial", "missing"], range=["#2e9e5b", "#e3a33b", "#d0453a"])),
            tooltip=["requirement", "plan", "status", "confidence"],
        )
        .properties(width=160 * df["plan"].n_unique(), height=max(120, 16 * df["requirement"].n_unique()))
    )


def html_report(res: Result, path: str | Path | None = None, max_rows: int = 300) -> str:
    s = res.summary
    parts = [f"<!doctype html><meta charset='utf-8'><title>Plan comparison</title><style>{_CSS}</style>", "<h1>Recovery / resolution plan comparison</h1>"]
    inputs = " vs ".join(_e(v) for v in res.inputs.values())
    parts.append(f"<p class='muted'>{inputs} · lblkit recovery · {_e(res.created)}</p>")
    if "alignment" in s:
        a = s["alignment"]
        parts.append(f"<p>{a['matched']} sections line up; {a['only_in_a']} only in plan A, {a['only_in_b']} only in plan B; "
                     f"{a['splits']} split, {a['merges']} merged.</p>")
    if s.get("by_category"):
        parts.append("<h2>Changes by topic</h2><table><tr><th>Topic</th><th>Findings</th></tr>" +
                     "".join(f"<tr><td>{_e(k.replace('_', ' '))}</td><td>{v}</td></tr>" for k, v in s["by_category"].items()) + "</table>")
    if res.warnings:
        parts.append("<p class='medium'>" + "<br>".join(_e(w) for w in res.warnings) + "</p>")
    diffs = [f for f in res.findings if not f.kind.startswith("requirement_") and f.kind not in ("section_matched", "text_moved")]
    diffs.sort(key=lambda f: (_ORDER[f.severity], -f.score))
    if diffs:
        parts.append(f"<h2>Differences ({len(diffs)})</h2><table><tr><th>Severity</th><th>Kind</th><th>Topic</th><th>What</th></tr>")
        for f in diffs[:max_rows]:
            parts.append(f"<tr><td class='{f.severity}'>{f.severity}</td><td>{_e(f.kind)}</td><td>{_e((f.label or '').replace('_', ' '))}</td><td>{_e(f.reason)}</td></tr>")
        parts.append("</table>")
        if len(diffs) > max_rows:
            parts.append(f"<p class='muted'>{len(diffs) - max_rows} more in the JSON.</p>")
    req = [f for f in res.findings if f.kind in ("requirement_covered", "requirement_partial", "requirement_missing")]
    if req:
        rs = s.get("requirements", {})
        parts.append(f"<h2>Requirements checklist: {_e(rs.get('catalog'))}</h2>")
        chart = coverage_chart(res)
        if chart is not None:
            spec = json.dumps(chart.to_dict())
            parts.append("<div id='cov'></div><script src='https://cdn.jsdelivr.net/npm/vega@5'></script>"
                         "<script src='https://cdn.jsdelivr.net/npm/vega-lite@5'></script>"
                         "<script src='https://cdn.jsdelivr.net/npm/vega-embed@6'></script>"
                         f"<script>vegaEmbed('#cov', {spec}, {{actions:false}});</script>")
        parts.append("<table><tr><th>Requirement</th><th>Plan</th><th>Status</th><th>Confidence</th><th>Where</th><th>Evidence</th></tr>")
        req.sort(key=lambda f: (f.evidence.get("requirement_id", ""), f.evidence.get("plan", "")))
        for f in req:
            ev = f.evidence
            parts.append(f"<tr><td>{_e(ev.get('requirement_id'))}</td><td>{_e(ev.get('plan'))}</td><td class='{ev.get('status')}'>{_e(ev.get('status'))}</td>"
                         f"<td>{ev.get('confidence', 0):.2f}</td><td>{_e('; '.join(ev.get('section_titles', [])))}</td><td>{_e(ev.get('snippet'))}</td></tr>")
        parts.append("</table>")
    out = "\n".join(parts)
    if path:
        Path(path).write_text(out, encoding="utf-8")
    return out
