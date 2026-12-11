"""Self-contained HTML redline: a table of material changes, then the clause-aligned redline."""

from __future__ import annotations

import html
from typing import TYPE_CHECKING

from .classify import inline_diff

if TYPE_CHECKING:  # pragma: no cover
    from .compare import RedlineResult

_CSS = """
:root{--ink:#1d1d1f;--muted:#6b6b70;--line:#e4e4e7;--ins:#d9f2e0;--ins-ink:#0f5b2a;--del:#fbe0e0;--del-ink:#8a1c1c;
--hi:#b42318;--med:#b54708;--low:#475467;--info:#98a2b3;--move:#e8e2fb}
*{box-sizing:border-box}body{font:15px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:var(--ink);margin:0;background:#fafafa}
header{padding:24px 32px;background:#fff;border-bottom:1px solid var(--line)}h1{font-size:22px;margin:0 0 6px}
.meta{color:var(--muted);font-size:13px}.chips{margin-top:10px;display:flex;gap:8px;flex-wrap:wrap}
.chip{border-radius:999px;padding:2px 10px;font-size:12px;font-weight:600;color:#fff}
.chip.high{background:var(--hi)}.chip.medium{background:var(--med)}.chip.low{background:var(--low)}.chip.info{background:var(--info)}
main{padding:20px 32px;max-width:1280px}h2{font-size:17px;margin:28px 0 10px}
table{border-collapse:collapse;width:100%;background:#fff;border:1px solid var(--line)}
th,td{text-align:left;vertical-align:top;padding:7px 10px;border-bottom:1px solid var(--line);font-size:13.5px}
th{background:#f4f4f5;font-weight:600;position:sticky;top:0}td.loc{white-space:nowrap;font-family:ui-monospace,Menlo,monospace;font-size:12.5px}
.sev{font-weight:700;text-transform:uppercase;font-size:11px}.sev.high{color:var(--hi)}.sev.medium{color:var(--med)}.sev.low{color:var(--low)}.sev.info{color:var(--info)}
.kind{font-family:ui-monospace,Menlo,monospace;font-size:12px}.conf{color:var(--muted);font-size:12px}
.red .row{display:grid;grid-template-columns:150px 1fr;gap:12px;padding:6px 10px;border-bottom:1px solid var(--line);background:#fff}
.red .row .p{font-family:ui-monospace,Menlo,monospace;font-size:12px;color:var(--muted);padding-top:2px}
.red .row.added{background:var(--ins)}.red .row.deleted{background:var(--del)}.red .row.deleted .t{text-decoration:line-through;color:var(--del-ink)}
.red .row.moved{background:var(--move)}.red .row.head .t{font-weight:700}
.red .gap{padding:4px 10px;color:var(--muted);font-size:12px;background:#f4f4f5;border-bottom:1px solid var(--line)}
ins{background:var(--ins);color:var(--ins-ink);text-decoration:underline}del{background:var(--del);color:var(--del-ink)}
.badge{display:inline-block;font-size:11px;border-radius:4px;padding:0 6px;margin-left:6px;background:#eee;color:#333;font-weight:600}
.badge.high{background:var(--hi);color:#fff}.badge.medium{background:var(--med);color:#fff}
a{color:#1d4ed8;text-decoration:none}a:hover{text-decoration:underline}
.note{color:var(--muted);font-size:12.5px;margin-top:6px}
"""


def _e(s) -> str:
    return html.escape("" if s is None else str(s))


def _chart(res: "RedlineResult") -> str:
    try:
        import altair as alt
        import polars as pl
    except ImportError:
        return ""
    df = res.changes()
    if df.height == 0:
        return ""
    agg = df.group_by(["kind", "severity"]).len().rename({"len": "changes"})
    order = ["high", "medium", "low", "info"]
    chart = (
        alt.Chart(agg)
        .mark_bar()
        .encode(
            y=alt.Y("kind:N", sort="-x", title=None),
            x=alt.X("changes:Q", title="changes"),
            color=alt.Color("severity:N", sort=order,
                            scale=alt.Scale(domain=order, range=["#b42318", "#b54708", "#475467", "#98a2b3"])),
            tooltip=["kind", "severity", "changes"],
        )
        .properties(width=560, height=alt.Step(18), title="Changes by kind")
    )
    spec = chart.to_json(indent=None)
    return (
        '<div id="chart"></div><script src="https://cdn.jsdelivr.net/npm/vega@5"></script>'
        '<script src="https://cdn.jsdelivr.net/npm/vega-lite@5"></script>'
        '<script src="https://cdn.jsdelivr.net/npm/vega-embed@6"></script>'
        f"<script>vegaEmbed('#chart', {spec}, {{actions:false}}).catch(()=>{{}});</script>"
    )


def _diff_html(old: str, new: str) -> str:
    ops, _, _ = inline_diff(old, new)
    out = []
    for tag, txt in ops:
        if tag == "equal":
            out.append(_e(txt))
        elif tag == "delete":
            out.append(f"<del>{_e(txt)}</del>")
        else:
            out.append(f"<ins>{_e(txt)}</ins>")
    return "".join(out)


def render_html(res: "RedlineResult", title: str | None = None, context: int | None = None,
                min_score: float = 0.0, chart: bool = True) -> str:
    """HTML page. context=None shows every clause; an int shows only changed clauses plus
    that many unchanged neighbours (default: all if fewer than 1500 rows, else 2)."""
    old_name = res.inputs.get("old", {}).get("file") or res.inputs.get("old", {}).get("doc_id", "old")
    new_name = res.inputs.get("new", {}).get("file") or res.inputs.get("new", {}).get("doc_id", "new")
    title = title or f"Redline: {old_name} → {new_name}"
    O = res.old_clauses.to_dicts()
    N = res.new_clauses.to_dicts()

    # anchor per alignment row; findings link to their target (or source) clause
    anchor_new = {c["clause_id"]: f"n{c['idx']}" for c in N}
    anchor_old = {c["clause_id"]: f"o{c['idx']}" for c in O}
    sev_of_new: dict[int, tuple[str, str]] = {}
    sev_of_old: dict[int, tuple[str, str]] = {}
    for f in res.findings:
        for cid in f.target:
            k = int(anchor_new[cid][1:]) if cid in anchor_new else None
            if k is not None and k not in sev_of_new:
                sev_of_new[k] = (f.severity, f.kind)
        if not f.target:
            for cid in f.source:
                k = int(anchor_old[cid][1:]) if cid in anchor_old else None
                if k is not None and k not in sev_of_old:
                    sev_of_old[k] = (f.severity, f.kind)

    s = res.summary
    sev = s.get("by_severity", {})
    chips = "".join(f'<span class="chip {k}">{_e(v)} {k}</span>' for k, v in sev.items() if v)
    cl = s.get("clauses", {})
    meta = (f"{res.inputs.get('old', {}).get('clauses', 0)} → {res.inputs.get('new', {}).get('clauses', 0)} clauses · "
            f"{cl.get('modified', 0)} modified · {cl.get('added', 0)} added · {cl.get('deleted', 0)} deleted · "
            f"{cl.get('moved', 0)} moved · {cl.get('renumbered', 0)} renumbered only")

    # ---------------- change table
    rows = []
    for f in res.findings:
        if f.score < min_score:
            continue
        ev = f.evidence
        anc = anchor_new.get(f.target[0]) if f.target else (anchor_old.get(f.source[0]) if f.source else None)
        loc = ev.get("new_path") or ev.get("old_path") or ""
        if ev.get("old_path") and ev.get("new_path") and ev["old_path"] != ev["new_path"] and ev.get("change") != "renumbered":
            loc = f"{ev['old_path']} → {ev['new_path']}"
        loc_html = f'<a href="#{anc}">{_e(loc) or "clause"}</a>' if anc else _e(loc)
        cats = ", ".join(c for c in ev.get("categories", []) if c not in (f.kind, "text_modified"))
        rows.append(
            f'<tr><td><span class="sev {f.severity}">{f.severity}</span></td><td class="kind">{_e(f.kind)}</td>'
            f'<td class="loc">{loc_html}</td><td>{_e(ev.get("summary"))}'
            + (f'<div class="note">also: {_e(cats)}</div>' if cats else "")
            + f'</td><td class="conf">{(ev.get("confidence") or 0):.2f}</td></tr>'
        )
    table = (
        "<table><thead><tr><th>Severity</th><th>Kind</th><th>Where</th><th>What changed</th><th>Conf.</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
        if rows else "<p>No material changes found.</p>"
    )

    # ---------------- redline body
    al = res.alignment.to_dicts()
    if context is None and len(al) >= 1500:
        context = 2
    keep = [True] * len(al)
    if context is not None:
        changed = [r["op"] not in ("equal", "reseg") or r["moved"] for r in al]
        keep = [False] * len(al)
        for k, ch in enumerate(changed):
            if ch:
                for d in range(-context, context + 1):
                    if 0 <= k + d < len(al):
                        keep[k + d] = True
    body = []
    hidden = 0
    for k, r in enumerate(al):
        if r["op"] == "reseg":
            continue
        if not keep[k]:
            hidden += 1
            continue
        if hidden:
            body.append(f'<div class="gap">… {hidden} unchanged clause{"s" if hidden > 1 else ""} …</div>')
            hidden = 0
        oc = O[r["old_idx"]] if r["old_idx"] is not None else None
        nc = N[r["new_idx"]] if r["new_idx"] is not None else None
        op = r["op"]
        c = nc or oc
        cls = [op]
        if r["moved"]:
            cls.append("moved")
        if c["is_head"]:
            cls.append("head")
        anc = f"n{nc['idx']}" if nc else f"o{oc['idx']}"
        path = nc["path"] if nc else oc["path"]
        badges = ""
        sv = sev_of_new.get(nc["idx"]) if nc else sev_of_old.get(oc["idx"])
        if sv and op != "equal":
            badges += f'<span class="badge {sv[0]}">{_e(sv[1])}</span>'
        if r["moved"]:
            badges += f'<span class="badge">moved from {_e(oc["path"] or "elsewhere")}</span>'
        elif r["renumbered"] and oc and nc:
            badges += f'<span class="badge">was {_e(oc["path"])}</span>'
        if r.get("relation") == "split_from":
            badges += '<span class="badge">split from existing text</span>'
        if r.get("relation") == "merged_into":
            badges += '<span class="badge">merged into another clause</span>'
        if op == "modified":
            # show the new enumerator, diff only the body
            prefix = _e(nc["text"][: len(nc["text"]) - len(nc["body"])]) if nc["text"].endswith(nc["body"]) else ""
            txt = prefix + _diff_html(oc["body"], nc["body"])
        else:
            txt = _e(c["text"])
        body.append(f'<div class="row {" ".join(cls)}" id="{anc}"><div class="p">{_e(path)}</div><div class="t">{txt}{badges}</div></div>')
    if hidden:
        body.append(f'<div class="gap">… {hidden} unchanged clause{"s" if hidden > 1 else ""} …</div>')

    warn = "".join(f'<p class="note">⚠ {_e(w)}</p>' for w in res.warnings)
    return (
        f"<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
        f"<title>{_e(title)}</title><style>{_CSS}</style></head><body>"
        f"<header><h1>{_e(title)}</h1><div class=meta>{_e(meta)}</div><div class=chips>{chips}</div>{warn}</header><main>"
        f"<h2>Material changes ({len(rows)})</h2>{table}"
        + (_chart(res) if chart else "")
        + f"<h2>Redline</h2><p class=note>Clauses are aligned by content, so renumbered and moved clauses are compared "
        f"with their real counterpart. <ins>inserted</ins> <del>deleted</del>.</p><div class=red>{''.join(body)}</div>"
        f"<p class=note>Generated by lblkit.redline. Severity is a rule-based materiality score, not a legal opinion.</p>"
        f"</main></body></html>"
    )
