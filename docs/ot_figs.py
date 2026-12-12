"""Pictures and eval charts for the optimal transport page (docs/content/techniques/ot.md).

Pictures are hand-drawn SVG in the scout theme. Charts read eval/suite/results/ot.csv, written by
`python -m eval.suite.ot`, so the page always shows the latest test-seed run."""
from __future__ import annotations

import os
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl

from visuals import box, fig, ln, svg, tx

INK, AMBER, TEAL, GREEN, RED, BLUE, MUTED = "#1c150d", "#e8902e", "#1f9e8e", "#54b441", "#df5236", "#3a6ea5", "#9b8a6f"
RESULTS = Path(os.environ.get("LBLKIT_OT_CSV") or Path(__file__).resolve().parent.parent / "eval" / "suite" / "results" / "ot.csv")

SETTING = {
    ("nist", "T0"): "NIST 800-171 → 800-53, as is",
    ("nist", "T2"): "NIST, targets reworded",
    ("nist", "T4"): "NIST, look-alike decoys for deleted targets",
    ("cftc_units", "T0"): "CFTC → EU margin units, as is",
    ("cftc_units", "T2"): "CFTC → EU, targets reworded",
    ("cftc_units", "T4"): "CFTC → EU, look-alike decoys",
    ("sim", "clean"): "simulated: one target per topic",
    ("sim", "breadth"): "simulated: broad targets, popular topics",
    ("sim", "lookalike"): "simulated: gaps with close siblings",
    ("sim", "surplus"): "simulated: 3x more targets, mostly unrelated",
}
SETTING_ORDER = list(SETTING.values())
ROWS = ["nearest neighbour (1 - max sim)", "balanced OT", "unbalanced OT", "partial OT",
        "unbalanced + breadth marginals", "unbalanced + ontology mask", "unbalanced, top-10 sparse",
        "control: targets scrambled per source", "lblkit conformal (existing check)"]
COLOR = [MUTED, INK, AMBER, RED, BLUE, GREEN, "#c8a06a", "#c9bfae", TEAL]

_DATA: list = []


def results() -> pl.DataFrame | None:
    if not _DATA:
        _DATA.append(pl.read_csv(RESULTS, infer_schema_length=None) if RESULTS.exists() else None)
    return _DATA[0]


def onum(check, metric, method, dataset, tier, ci="yes") -> str:
    """One number from the OT eval, e.g. [[onum "gap vs covered" auc "unbalanced OT" sim clean]]."""
    d = results()
    if d is None:
        return '<span class="num">n/a</span>'
    d = d.filter((pl.col("check") == check) & (pl.col("metric") == metric) & (pl.col("method") == method)
                 & (pl.col("dataset") == dataset) & (pl.col("tier") == tier))
    if d.height == 0 or d["value"][0] is None:
        return '<span class="num">n/a</span>'
    v, lo, hi = (float(d[c][0]) if d[c][0] is not None else float("nan") for c in ("value", "lo", "hi"))
    if ci == "no" or np.isnan(lo):
        return f'<span class="num">{v:.2f}</span>'
    return f'<span class="num">{v:.2f} [{lo:.2f}, {hi:.2f}]</span>'


# ----------------------------------------------------------------------------- pictures


def _dot(x, y, r, cls):
    fill = {"src": "var(--amber)", "tgt": "var(--teal)", "gap": "var(--red)", "ghost": "none"}[cls]
    stroke = "var(--red)" if cls in ("gap", "ghost") else "var(--ink)"
    dash = ' stroke-dasharray="3 2"' if cls == "ghost" else ""
    return f'<circle cx="{x}" cy="{y}" r="{r}" style="fill:{fill};stroke:{stroke};stroke-width:1.4"{dash}/>'


def _flow(x1, y1, x2, y2, w, color="var(--ink)", op=0.55):
    mx = (x1 + x2) / 2
    return (f'<path d="M{x1},{y1} C{mx},{y1} {mx},{y2} {x2},{y2}" '
            f'style="fill:none;stroke:{color};stroke-width:{w};opacity:{op};stroke-linecap:round"/>')


def mass_pic():
    src = [("EU art. 2", 40, "src"), ("EU art. 3", 80, "src"), ("EU art. 5", 120, "src"), ("EU art. 7", 160, "gap"),
           ("EU art. 9", 200, "src")]
    tgt = [("§23.152", 50, "tgt"), ("§23.153", 100, "tgt"), ("§23.155", 150, "tgt"), ("§23.157", 205, "tgt")]
    b = tx(10, 18, "Each source clause starts with one unit of mass. Moving it to a target costs its dissimilarity.", "tl")
    flows = [(0, 0, 9), (1, 0, 3), (1, 1, 6), (2, 1, 3), (2, 2, 6), (4, 3, 9), (3, 2, 1.2)]
    for i, j, w in flows:
        b += _flow(190, src[i][1] + 14, 430, tgt[j][1] + 14, w, "var(--red)" if i == 3 else "var(--ink)", 0.5)
    for name, y, c in src:
        b += _dot(180, y + 14, 9, c) + tx(165, y + 18, name, "sm", "end")
    for name, y, c in tgt:
        b += _dot(440, y + 14, 9, c) + tx(456, y + 18, name, "sm")
    b += f'<rect x="196" y="164" width="40" height="18" rx="3" style="fill:#fbd9d0;stroke:var(--red);stroke-width:1.2"/>'
    b += tx(216, 177, "85%", "sm", "middle")
    b += tx(520, 70, "Article 7 has no counterpart. Shipping it", "sm") + tx(520, 86, "anywhere is expensive, so most of its", "sm")
    b += tx(520, 102, "mass stays home (the red box).", "sm")
    b += tx(520, 132, "The share left behind is its gap score.", "sm")
    b += tx(520, 162, "Unbalanced OT makes leaving mass behind", "sm") + tx(520, 178, "cost something, so a clause with a real", "sm")
    b += tx(520, 194, "match still ships nearly all of its mass.", "sm")
    return fig(svg(860, 232, b, "unbalanced optimal transport between two rulebooks"),
               "Optimal transport treats each corpus as a pile of sand and finds the cheapest way to move one pile onto the "
               "other. The plan says where each clause's mass goes, which doubles as a soft mapping. The relaxed versions "
               "let some mass stay put, and the mass a clause keeps is the signal that it has nothing to map to.")


def knobs_pic():
    b = ""
    panels = [("Balanced", "every clause ships all of it", "art. 7 is forced onto a target", 0),
              ("Unbalanced", "mass left behind costs ρ a unit", "art. 7 keeps most of its mass", 1),
              ("Partial", "exactly s of the total moves", "the 1 − s left over is art. 7's", 2)]
    for k, (title, rule, out, mode) in enumerate(panels):
        x0 = 10 + k * 270
        b += box(x0, 28, 255, 150, "nb", 4) + tx(x0 + 10, 48, title, "tl") + tx(x0 + 10, 66, rule, "sm mut")
        ys = [92, 118, 144]
        b += _flow(x0 + 52, ys[0], x0 + 200, 96, 7) + _flow(x0 + 52, ys[1], x0 + 200, 134, 7)
        if mode == 0:
            b += _flow(x0 + 52, ys[2], x0 + 200, 134, 7, "var(--red)", 0.6)
        elif mode == 1:
            b += _flow(x0 + 52, ys[2], x0 + 200, 134, 1.5, "var(--red)", 0.6)
            b += f'<rect x="{x0 + 22}" y="150" width="22" height="14" rx="2" style="fill:#fbd9d0;stroke:var(--red)"/>'
        else:
            b += f'<rect x="{x0 + 22}" y="150" width="22" height="14" rx="2" style="fill:#fbd9d0;stroke:var(--red)"/>'
        for i, y in enumerate(ys):
            b += _dot(x0 + 44, y, 7, "gap" if i == 2 else "src")
        b += _dot(x0 + 208, 96, 7, "tgt") + _dot(x0 + 208, 134, 7, "tgt")
        b += tx(x0 + 10, 196, out, "sm")
    return fig(svg(830, 206, b, "balanced, unbalanced and partial transport"),
               "Three versions of the same problem. Balanced OT has no way to say \"no match\", so a gap clause is pushed onto "
               "whatever is cheapest. Unbalanced OT (Chizat et al. 2018) charges a price ρ for each unit left behind: small ρ "
               "lets clauses opt out easily. Partial OT (Chapel et al. 2020) fixes how much moves in total: if you expect "
               "about 10% of clauses to be gaps, move 90%.")


def mask_pic():
    fams = ["access", "audit", "incident"]
    b = ('<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
         '<line x1="0" y1="0" x2="0" y2="6" style="stroke:var(--red);stroke-width:2"/></pattern></defs>')
    b += tx(10, 18, "Cost matrix, sources down, targets across", "tl")
    cell = 18
    rng = np.random.default_rng(2)
    for i in range(9):
        for j in range(9):
            same = i // 3 == j // 3
            v = rng.uniform(0.3, 0.9) if same else rng.uniform(0.55, 1.0)
            shade = int(250 - 120 * (1 - v))
            style = f"fill:rgb({shade},{shade - 6},{shade - 20});stroke:#fff;stroke-width:1"
            b += f'<rect x="{90 + j * cell}" y="{36 + i * cell}" width="{cell}" height="{cell}" style="{style}"/>'
            if not same:
                b += f'<rect x="{90 + j * cell}" y="{36 + i * cell}" width="{cell}" height="{cell}" style="fill:url(#hatch);opacity:.55"/>'
    for k, f in enumerate(fams):
        b += tx(84, 36 + k * 3 * cell + 32, f, "sm", "end")
        b += f'<rect x="{90 + k * 3 * cell}" y="{36 + k * 3 * cell}" width="{3 * cell}" height="{3 * cell}" style="fill:none;stroke:var(--green);stroke-width:2"/>'
    b += tx(290, 60, "If both corpora share an ontology (control families,", "sm")
    b += tx(290, 76, "topic headings), moving mass across families costs", "sm")
    b += tx(290, 92, "extra (hatched). Mass then stays inside the green", "sm")
    b += tx(290, 108, "blocks unless the text match is strong.", "sm")
    b += tx(290, 138, "It helps when the ontology is right and hurts when", "sm")
    b += tx(290, 154, "real links cross families, as some NIST links do.", "sm")
    return fig(svg(640, 210, b, "ontology-masked cost"),
               "The ontology mask adds a fixed penalty to every source and target pair in different families. It is one of "
               "the scout card's enhancements and the one with the clearest effect in the eval, in both directions.")


FIGURES = {"ot-mass": mass_pic, "ot-knobs": knobs_pic, "ot-mask": mask_pic}


# ----------------------------------------------------------------------------- charts


def _empty():
    return alt.Chart(pl.DataFrame({"x": [0]})).mark_text(text="run python -m eval.suite.ot").properties(width="container")


def _named(d: pl.DataFrame) -> pl.DataFrame:
    key = pl.struct("dataset", "tier")
    return d.with_columns(key.map_elements(lambda r: SETTING.get((r["dataset"], r["tier"]), f'{r["dataset"]} {r["tier"]}'),
                                           return_dtype=pl.String).alias("setting"))


def gap_chart():
    d = results()
    if d is None:
        return _empty()
    d = _named(d.filter(pl.col("metric").is_in(["auc"]) & pl.col("check").is_in(["gap vs covered", "gap vs missing link"])))
    pick = alt.param(name="otset", value=SETTING_ORDER[0], bind=alt.binding_select(options=SETTING_ORDER, name="Setting  "))
    enc = dict(y=alt.Y("method:N", sort=ROWS, title=None, axis=alt.Axis(labelLimit=260)),
               color=alt.Color("method:N", scale=alt.Scale(domain=ROWS, range=COLOR), legend=None))
    base = alt.Chart(d).transform_filter(alt.datum.setting == pick)
    rule = base.mark_rule(strokeWidth=2.2).encode(x=alt.X("lo:Q", title="AUC of the gap score (0.5 = chance)",
                                                          scale=alt.Scale(domain=[0.4, 1])), x2="hi:Q", **enc)
    dot = base.mark_point(filled=True, size=80, opacity=1).encode(
        x="value:Q", tooltip=["method", "setting", "check", alt.Tooltip("value:Q", format=".3f"),
                              alt.Tooltip("lo:Q", format=".3f"), alt.Tooltip("hi:Q", format=".3f"), "n"], **enc)
    return (rule + dot).properties(width=300, height=210).facet(
        column=alt.Column("check:N", title=None, sort=["gap vs covered", "gap vs missing link"]), spacing=12).add_params(pick).properties(
        title="How well each score ranks real gaps above covered clauses")


def link_chart():
    d = results()
    if d is None:
        return _empty()
    d = _named(d.filter(pl.col("metric") == "hit@1"))
    rows = [r for r in ROWS if r != "lblkit conformal (existing check)"]
    base = alt.Chart(d).encode(
        y=alt.Y("method:N", sort=rows, title=None, axis=alt.Axis(labelLimit=260)),
        color=alt.Color("method:N", scale=alt.Scale(domain=rows, range=COLOR[: len(rows)]), legend=None))
    rule = base.mark_rule(strokeWidth=2.2).encode(x=alt.X("lo:Q", title="share of covered clauses whose biggest flow goes to a right target",
                                                          scale=alt.Scale(domain=[0, 1])), x2="hi:Q")
    dot = base.mark_point(filled=True, size=70, opacity=1).encode(
        x="value:Q", tooltip=["method", "setting", alt.Tooltip("value:Q", format=".3f"), "n"])
    return (rule + dot).properties(width=240, height=170).facet(
        facet=alt.Facet("setting:N", sort=SETTING_ORDER, title=None, header=alt.Header(labelAngle=0, labelAlign="left", labelAnchor="start")),
        columns=2, spacing=10).properties(title="Does the plan point covered clauses at the right target?")


def flag_chart():
    d = results()
    if d is None:
        return _empty()
    d = _named(d.filter(pl.col("check") == "flagged at BH q=0.1"))
    d = d.with_columns(pl.col("metric").replace({"fdp": "false discoveries among flags (lower is better)", "recall": "share of real gaps flagged"}))
    pick = alt.param(name="otflag", value=SETTING_ORDER[0], bind=alt.binding_select(options=SETTING_ORDER, name="Setting  "))
    enc = dict(y=alt.Y("method:N", sort=ROWS, title=None, axis=alt.Axis(labelLimit=260)),
               color=alt.Color("method:N", scale=alt.Scale(domain=ROWS, range=COLOR), legend=None))
    base = alt.Chart(d).transform_filter(alt.datum.setting == pick)
    rule = base.mark_rule(strokeWidth=2.2).encode(x=alt.X("lo:Q", title=None, scale=alt.Scale(domain=[0, 1])), x2="hi:Q", **enc)
    dot = base.mark_point(filled=True, size=80, opacity=1).encode(
        x="value:Q", tooltip=["method", "setting", "metric", alt.Tooltip("value:Q", format=".3f"), "n"], **enc)
    return (rule + dot).properties(width=300, height=210).facet(
        column=alt.Column("metric:N", title=None), spacing=12).add_params(pick).properties(
        title="Flagging gaps at a 10% false discovery target (conformal p-values, then Benjamini–Hochberg)")


CHARTS = {"ot-gaps": gap_chart, "ot-links": link_chart, "ot-flags": flag_chart}
