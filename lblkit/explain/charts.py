"""Altair charts for lblkit.explain (needs the `charts` extra)."""

from __future__ import annotations

import polars as pl

from .._optional import require

UP, DOWN, BASE = "#df5236", "#1f9e8e", "#9b8a6f"


def waterfall_chart(local: dict):
    """One link: typical score, one bar per evidence push, final score, threshold rule."""
    alt = require("altair", "charts")
    rows, run = [], local["typical"]
    rows.append({"step": "typical link", "start": 0.0, "end": run, "kind": "base", "push": run})
    for s in local["steps"]:
        rows.append({"step": s["label"], "start": run, "end": run + s["push"], "kind": "up" if s["push"] > 0 else "down",
                     "push": s["push"]})
        run += s["push"]
    rows.append({"step": "this link", "start": 0.0, "end": local["score"], "kind": "base", "push": local["score"]})
    order = [r["step"] for r in rows]
    df = pl.DataFrame(rows).to_dicts()
    bars = alt.Chart(alt.Data(values=df)).mark_bar(height=16).encode(
        y=alt.Y("step:N", sort=order, title=None),
        x=alt.X("start:Q", title="wrong-link " + local.get("scale", "score"),
                scale=alt.Scale(domain=[0, 1]) if local.get("scale", "score") == "score" else alt.Undefined),
        x2="end:Q",
        color=alt.Color("kind:N", scale=alt.Scale(domain=["base", "up", "down"], range=[BASE, UP, DOWN]), legend=None),
        tooltip=["step:N", alt.Tooltip("push:Q", format="+.3f")],
    )
    rule = alt.Chart(alt.Data(values=[{"t": local["threshold"]}])).mark_rule(strokeDash=[4, 3]).encode(x="t:Q")
    return (bars + rule).properties(width=420, height=28 * len(rows),
                                    title=f"{local['source_id']} → {local['target_id']}")


def importance_chart(gi: pl.DataFrame):
    """Global importance: mean absolute push per evidence."""
    alt = require("altair", "charts")
    return alt.Chart(alt.Data(values=gi.to_dicts())).mark_bar(color=UP).encode(
        y=alt.Y("label:N", sort="-x", title=None),
        x=alt.X("importance:Q", title="mean push on the score (absolute)"),
        tooltip=["label:N", alt.Tooltip("importance:Q", format=".3f")],
    ).properties(width=360, height=150)


def shapes_chart(shapes: pl.DataFrame):
    """Each evidence curve with the mapping's links as dots (EBM's shape plots)."""
    alt = require("altair", "charts")
    from . import LABEL
    import polars as pl
    shapes = shapes.with_columns(pl.col("feature").replace_strict(LABEL, default=None).alias("clue"))
    base = alt.Chart(alt.Data(values=shapes.to_dicts()))
    line = base.transform_filter("datum.kind == 'curve'").mark_line(color=BASE).encode(
        x=alt.X("x:Q", title=None), y=alt.Y("contribution:Q", title="push on the score"))
    dots = base.transform_filter("datum.kind == 'link'").mark_circle(size=18, opacity=0.5, color=UP).encode(x="x:Q", y="contribution:Q")
    return (line + dots).properties(width=200, height=140).facet(
        facet=alt.Facet("clue:N", title=None), columns=2).resolve_scale(x="independent")


def gap_chart(ex, source_id: str):
    """Where an unlinked clause's best similarity falls among the best similarities of clauses that
    do have credible links (the uncovered check's comparison), with the alpha cut-off."""
    alt = require("altair", "charts")
    g = ex.gap(source_id)
    cal = ex._calibration()
    pts = [{"sim": float(v), "kind": "clauses with credible links"} for v in cal]
    pts.append({"sim": g["best_sim"], "kind": f"{source_id}: closest target"})
    base = alt.Chart(alt.Data(values=pts))
    dots = base.mark_tick(thickness=2, size=26).encode(
        x=alt.X("sim:Q", title="best similarity to a target"),
        color=alt.Color("kind:N", scale=alt.Scale(range=[BASE, UP]), title=None))
    layers = [dots]
    if g["to_flip"] == g["to_flip"]:
        layers.append(alt.Chart(alt.Data(values=[{"x": g["to_flip"]}])).mark_rule(strokeDash=[4, 3]).encode(x="x:Q"))
    return alt.layer(*layers).properties(width=420, height=60, title=g["verdict"][:90])
