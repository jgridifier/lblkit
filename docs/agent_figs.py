"""Pictures for the "For agents" page. The size chart is live: it runs the audit on the EU–US
margin pair when the site is built and measures each output mode."""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import polars as pl

from figures import multiline
from visuals import box, fig, legend, ln, svg, tx

ROOT = Path(__file__).resolve().parent.parent


def agent_loop():
    W, BW, BH = 780, 170, 96
    xs = [12, 210, 408, 606]
    cols = [
        ("1  Look", ["list_files", "get_clauses: the ids", "lblkit gives each clause"], "cb"),
        ("2  Audit", ["audit_mapping (with links)", "compare_corpora (without)", "compact, by severity"], "cb"),
        ("3  Check", ["each finding's `next`:", "explain_link, explain_gap,", "suggest_targets, get_links"], "cb"),
        ("4  Report", ["quote both clause texts,", "say what to change;", "output='reasons' to pass on"], "ca"),
    ]
    b = ""
    for x, (title, lines, cls) in zip(xs, cols):
        b += box(x, 34, BW, BH, cls) + tx(x + 10, 56, title, "tl") + multiline(x + 10, 78, lines)
    for i in range(3):
        b += ln(xs[i] + BW, 82, xs[i + 1], 82, "ln", True)
    b += f'<path d="M{xs[2] + BW / 2},{34 + BH} v26 h{-(xs[2] - xs[1])} V{34 + BH + 2}" class="lb" marker-end="url(#ah)"/>'
    b += tx((xs[1] + xs[2]) / 2 + BW / 2, 34 + BH + 42, "a check can raise new findings: loop", "sm mut", "middle")
    b += tx(12, 20, "One MCP server or function-calling tool set; every call read-only, every answer JSON", "sm mut")
    return fig(svg(W, 200, b, "an agent's loop with lblkit's tools: look, audit, check each finding, report"),
               "The loop an agent runs. Every finding comes back with `next`: the calls, arguments filled in, that "
               "confirm or fix it, so the agent never has to work out which tool comes next.") + legend(
        [("#d8efeb", "lblkit tool calls"), ("#dfe8f2", "the agent's own step")])


def _sizes() -> pl.DataFrame:
    from lblkit.agent import Workspace, call

    root = ROOT / "benchmarks" / "cftc_eu_margin"
    ws = Workspace(root)
    a = {"source": "data/eu_paraphrase.md", "target": "data/us_paraphrase.md", "mapping": "gold_mapping.csv"}
    rows = []
    full = call("audit_mapping", {**a, "output": "full", "limit": 100000}, workspace=ws)
    rows.append(("full, every finding", len(json.dumps(full, ensure_ascii=False)), len(full["findings"])))
    rs = call("audit_mapping", {**a, "output": "reasons", "limit": 100000}, workspace=ws)
    rows.append(("reasons, every finding", len(json.dumps(rs, ensure_ascii=False)), len(rs["findings"])))
    for lim in (50, 20):
        c = call("audit_mapping", {**a, "limit": lim}, workspace=ws)
        rows.append((f"compact, limit {lim}", len(json.dumps(c, ensure_ascii=False)), len(c["findings"])))
    return pl.DataFrame(rows, schema=["output", "chars", "findings"], orient="row").with_columns(
        tokens=(pl.col("chars") / 4).round(0))


def size_chart():
    df = _sizes()
    return alt.Chart(df).mark_bar().encode(
        y=alt.Y("output:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
        x=alt.X("tokens:Q", scale=alt.Scale(type="log"), title="approximate tokens (characters / 4, log scale)"),
        color=alt.condition(alt.datum.output == "compact, limit 20", alt.value("#1f9e8e"), alt.value("#9b8a6f")),
        tooltip=["output", "findings", "chars", "tokens"],
    ).properties(width=560, height=150, title="One audit of the EU–US margin pair (296 links), measured at build time")


FIGURES = {"agent-loop": agent_loop}
CHARTS = {"agent-size": size_chart}
