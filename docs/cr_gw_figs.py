"""Pictures and eval charts for the capture-recapture and Gromov-Wasserstein pages.

Pictures are hand-drawn SVG in the scout theme. Charts read eval/suite/results/recapture.csv and
eval/suite/results/gw.csv, written by `python -m eval.suite.recapture` and `python -m eval.suite.gw`,
so the pages always show the latest test-seed run."""
from __future__ import annotations

import os
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl

from visuals import box, fig, ln, svg, tx

INK, AMBER, TEAL, GREEN, RED, BLUE, MUTED = "#1c150d", "#e8902e", "#1f9e8e", "#54b441", "#df5236", "#3a6ea5", "#9b8a6f"
HERE = Path(__file__).resolve().parent.parent / "eval" / "suite" / "results"
CR_CSV = Path(os.environ.get("LBLKIT_RECAPTURE_CSV") or HERE / "recapture.csv")
GW_CSV = Path(os.environ.get("LBLKIT_GW_CSV") or HERE / "gw.csv")

SCEN = {"independent": "independent finders", "uneven_gaps": "some gaps harder", "agent_family": "echo family",
        "rubber_stamp": "rubber stamps", "specialists": "specialists", "mixed": "mixed"}
CR_NAMES = {"capture_recapture": "capture–recapture (lblkit)", "capture_recapture, seeds ignored": "same, seeds ignored",
            "Mills (seed ratio)": "Mills seed ratio", "Chao2": "Chao2", "Mt (independent finders)": "independent finders (Mt)",
            "observed (nothing missed)": "assume nothing missed"}
CR_ROWS = list(CR_NAMES.values())
DATASET = {"nist": "NIST 800-171 → 800-53", "cftc_units": "CFTC → EU margin units", "cftc_clause": "CFTC → EU clauses"}
GW_NAMES = {"gromov_wasserstein": "fused Gromov–Wasserstein (lblkit)", "relative representations": "relative representations",
            "ridge map": "ridge map from anchors", "pure GW, no anchors": "pure GW, no anchors",
            "reference: tfidf_word, shared coordinates": "reference: one shared space",
            "reference: 1 - tfidf_word, shared coordinates": "reference: one shared space",
            "reference: ot_mapping_structure, shared coordinates": "reference: OT mapping structure, shared space",
            "reference: 1 - max tfidf_word, shared coordinates": "reference: one shared space"}
GW_ROWS = list(dict.fromkeys(GW_NAMES.values()))

_DATA: dict = {}


def _read(path: Path) -> pl.DataFrame | None:
    if path not in _DATA:
        _DATA[path] = pl.read_csv(path, infer_schema_length=None) if path.exists() else None
    return _DATA[path]


def _num(v, lo, hi, ci, pct=False):
    f = (lambda x: f"{x:.0%}") if pct else (lambda x: f"{x:.2f}")
    if ci == "no" or lo is None or np.isnan(lo):
        return f'<span class="num">{f(v)}</span>'
    return f'<span class="num">{f(v)} [{f(lo)}, {f(hi)}]</span>'


def crnum(metric, method, scenario, setting="30 seeds", kind="simulated", ci="yes") -> str:
    """One number from the capture-recapture eval, e.g. [[crnum coverage Chao2 mixed]].
    Documents: [[crnum rel_error capture_recapture nist "T0, 10 seeds" kind=documents]]."""
    d = _read(CR_CSV)
    if d is None:
        return '<span class="num">n/a</span>'
    d = d.filter((pl.col("kind") == kind) & (pl.col("metric") == metric) & (pl.col("method") == method)
                 & (pl.col("dataset") == scenario) & (pl.col("tier") == setting))
    if d.height == 0:
        return '<span class="num">n/a</span>'
    return _num(float(d["value"][0]), float(d["lo"][0]), float(d["hi"][0]), ci, pct=metric == "coverage")


def gwnum(component, metric, method, dataset, tier="T0", anchors="", kill="", ci="yes") -> str:
    """One number from the GW eval, e.g. [[gwnum retrieve hit@3 gromov_wasserstein cftc_units T0 anchors=0.25]]."""
    d = _read(GW_CSV)
    if d is None:
        return '<span class="num">n/a</span>'
    d = d.filter((pl.col("component") == component) & (pl.col("metric") == metric) & (pl.col("method") == method)
                 & (pl.col("dataset") == dataset) & (pl.col("tier") == tier)
                 & (pl.col("kill").fill_null("") == kill))
    if anchors:
        d = d.filter((pl.col("anchors") - float(anchors)).abs() < 1e-9)
    if d.height == 0:
        return '<span class="num">n/a</span>'
    v = float(d["value"][0])
    if metric == "seconds":
        return f'<span class="num">{v:.1f} s</span>'
    lo, hi = (float(d[c][0]) if d[c][0] is not None else float("nan") for c in ("lo", "hi"))
    return _num(v, lo, hi, ci)


# ----------------------------------------------------------------------------- pictures


def _fish(x, y, cls):
    fill = {"a": "var(--amber)", "b": "var(--teal)", "ab": "var(--green)", "none": "var(--card)", "seed": "var(--red)"}[cls]
    dash = ' stroke-dasharray="3 2"' if cls == "none" else ""
    return f'<circle cx="{x}" cy="{y}" r="7" style="fill:{fill};stroke:var(--ink);stroke-width:1.3"{dash}/>'


def ponds_pic():
    rng = np.random.default_rng(3)
    cls = ["ab"] * 6 + ["a"] * 6 + ["b"] * 6 + ["none"] * 4
    b = tx(10, 18, "Two finders look for gaps in the same mapping. Each dot is a real gap.", "tl")
    b += box(20, 34, 330, 170, "nb", 8)
    for i, c in enumerate(cls):
        x, y = 44 + (i % 8) * 38 + rng.uniform(-5, 5), 60 + (i // 8) * 50 + rng.uniform(-6, 6)
        b += _fish(x, y, c)
    for k, (c, lab) in enumerate([("a", "found by finder A only"), ("b", "found by finder B only"),
                                  ("ab", "found by both"), ("none", "found by nobody")]):
        b += _fish(380, 50 + k * 26, c) + tx(394, 55 + k * 26, lab, "sm")
    b += tx(380, 170, "A found 12, B found 12, and 6 of B's were", "sm") + tx(380, 186, "already in A's list. So A finds about half", "sm")
    b += tx(380, 202, "of everything: 12 ÷ ½ ≈ 24 gaps in all (truth 22), 18 found.", "sm")
    b += tx(680, 60, "The overlap is the ruler.", "tl") + tx(680, 82, "Lots of overlap: the finders have", "sm")
    b += tx(680, 98, "seen most of what is there.", "sm") + tx(680, 122, "Little overlap: much is still unseen.", "sm")
    return fig(svg(900, 222, b, "two finders and their overlap"),
               "Capture–recapture comes from counting fish in a pond: net some, tag them, net again, and see how many of the "
               "second catch carry tags. Here the nets are gap finders (agents, reviewers or scores) and the fish are gaps. "
               "How much their finds overlap tells you how many gaps nobody found yet.")


def echo_pic():
    b = tx(10, 18, "When two finders share a blind spot, the overlap lies.", "tl")
    for k, (title, a, bb, both, hidden, note) in enumerate([
            ("independent", 6, 6, 6, 4, "estimate 24, truth 22"),
            ("echo family", 2, 2, 10, 8, "estimate 14, truth 22")]):
        x0 = 20 + k * 440
        b += tx(x0, 46, title, "th")
        cls = ["ab"] * both + ["a"] * a + ["b"] * bb + ["none"] * hidden
        for i, c in enumerate(cls):
            b += _fish(x0 + 18 + (i % 11) * 30, 72 + (i // 11) * 30, c)
        b += tx(x0, 150, note, "sm")
    b += tx(460, 176, "Both finders miss the same hard gaps, so they agree a lot and the count looks complete.", "sm", "middle")
    return fig(svg(900, 190, b, "echo family undercounts"),
               "The classic estimate assumes finders miss things independently. Agents built on the same model, or a "
               "reviewer who checks only what an agent flagged, fail together. Their overlap is high because they share "
               "blind spots, not because little is left, and the estimate comes out too low.")


def seeds_pic():
    b = tx(10, 18, "Plant gaps you know about, then watch who finds them.", "tl")
    rows = [("finder A", "xx.xx.x.x."), ("finder B", "xx.xx.x..."), ("finder C", "x..x..xx.x")]
    for i, (name, marks) in enumerate(rows):
        y = 40 + i * 30
        b += box(20, y, 90, 22, "nb") + tx(28, y + 16, name, "sm")
        for j, m in enumerate(marks):
            b += box(120 + j * 26, y, 22, 22, "ok" if m == "x" else "nb", 2)
    b += tx(120, 146, "10 planted gaps. A and B catch the same ones far more often than chance:", "sm")
    b += tx(120, 162, "that pair gets its own term in the model. C behaves independently.", "sm")
    b += tx(470, 54, "Planted gaps help twice:", "th")
    b += tx(470, 76, "1. You know exactly how many there are, so the", "sm") + tx(470, 92, "    model's miss rate on them is checked, not assumed.", "sm")
    b += tx(470, 114, "2. Co-detection among them shows which finders", "sm") + tx(470, 130, "    are one voice (a Fisher test, as on the judges page).", "sm")
    return fig(svg(900, 176, b, "seeded gaps"),
               "Error seeding is how software testers estimated the bugs left in a program in the 1970s (Mills): hide known "
               "bugs, count how many testers catch. lblkit fits planted and natural gaps in one model that shares the "
               "dependence terms, so the planted ones teach it how the finders lean on each other.")


def shapes_pic():
    a = [(60, 150), (90, 80), (140, 120), (170, 60), (210, 140)]
    th = 1.1
    bpts = [(560 + 0.9 * (np.cos(th) * (x - 130) - np.sin(th) * (y - 110)), 110 + 0.9 * (np.sin(th) * (x - 130) + np.cos(th) * (y - 110)))
            for x, y in a]
    b = tx(10, 18, "Two embeddings of the same clauses, in coordinates that have nothing in common.", "tl")
    col = ["var(--amber)", "var(--teal)", "var(--green)", "var(--red)", "var(--blue)"]
    for i, (x, y) in enumerate(a):
        for j in range(i):
            b += ln(x, y, *a[j], "ln")
        b += f'<circle cx="{x}" cy="{y}" r="8" style="fill:{col[i]};stroke:var(--ink);stroke-width:1.3"/>'
    for i, (x, y) in enumerate(bpts):
        for j in range(i):
            b += ln(x, y, *bpts[j], "ln")
        b += f'<circle cx="{x:.0f}" cy="{y:.0f}" r="8" style="fill:{col[i]};stroke:var(--ink);stroke-width:1.3"/>'
    b += tx(130, 196, "space A: word topics", "sm", "middle") + tx(560, 196, "space B: character n-grams", "sm", "middle")
    b += tx(330, 100, "no shared axes,", "sm", "middle") + tx(330, 116, "but the same triangles", "sm", "middle")
    b += tx(700, 70, "Gromov–Wasserstein compares", "sm") + tx(700, 86, "distances inside each space,", "sm")
    b += tx(700, 102, "never across. It finds the", "sm") + tx(700, 118, "matching that keeps every", "sm")
    b += tx(700, 134, "pair as far apart in B as in A.", "sm")
    return fig(svg(900, 210, b, "two spaces with the same shape"),
               "You cannot measure the distance from a point in one embedding to a point in another when their axes mean "
               "different things. You can compare shapes: if clauses 1 and 2 are close in space A, their counterparts should "
               "be close in space B. Gromov–Wasserstein finds the soft matching that best keeps those within-space distances.")


def fused_pic():
    b = tx(10, 18, "lblkit's version: a few known links pin the shape down.", "tl")
    steps = [("anchors", "A quarter of the links are known. Each clause gets a fingerprint: how close it is to each anchor.",
              AMBER),
             ("shape", "Distances inside each space follow the text's own neighbourhoods (geodesic on a k-nearest-neighbour graph).",
              TEAL),
             ("fuse", "Minimise α × shape mismatch + (1 − α) × fingerprint mismatch, with entropy that shrinks as it goes.",
              GREEN),
             ("let go", "Target capacity is soft, so a clause with no counterpart can stay unmatched instead of being forced.",
              RED)]
    for i, (h, t, c) in enumerate(steps):
        x = 20 + i * 220
        b += f'<rect x="{x}" y="34" width="205" height="112" rx="4" style="fill:{c};fill-opacity:.18;stroke:var(--ink);stroke-width:1.5"/>'
        b += tx(x + 10, 56, h, "th")
        words, line, yy = t.split(), "", 78
        for w in words:
            if len(line) + len(w) > 30:
                b += tx(x + 10, yy, line, "sm")
                line, yy = "", yy + 16
            line += w + " "
        b += tx(x + 10, yy, line, "sm")
        if i < 3:
            b += ln(x + 205, 90, x + 220, 90, "ln", True)
    return fig(svg(900, 160, b, "fused Gromov-Wasserstein in four steps"),
               "Pure Gromov–Wasserstein has many near-ties when shapes are symmetric or noisy. A handful of anchor links "
               "breaks the ties, and the shape term carries those anchors to the clauses they do not touch directly.")


FIGURES = {"cr-ponds": ponds_pic, "cr-echo": echo_pic, "cr-seeds": seeds_pic, "gw-shapes": shapes_pic, "gw-fused": fused_pic}


# ----------------------------------------------------------------------------- charts


def _empty(cmd):
    return alt.Chart(pl.DataFrame({"x": [0]})).mark_text(text=f"run {cmd}").properties(width="container")


def cr_coverage_chart():
    d = _read(CR_CSV)
    if d is None:
        return _empty("python -m eval.suite.recapture")
    d = d.filter((pl.col("kind") == "simulated") & (pl.col("metric") == "coverage")).with_columns(
        pl.col("method").replace(CR_NAMES).alias("name"), pl.col("dataset").replace(SCEN).alias("panel"),
        (pl.col("method") == "capture_recapture").alias("ours"))
    opts = [s for s in ("no seeds", "30 seeds", "30 easier seeds") if s in set(d["tier"])]
    pick = alt.param(name="crs", value=opts[min(1, len(opts) - 1)], bind=alt.binding_select(options=opts, name="Planted gaps  "))
    shown = [r for r in CR_ROWS if r in set(d["name"])]
    enc = dict(y=alt.Y("name:N", sort=shown, title=None, axis=alt.Axis(labelLimit=220)),
               color=alt.Color("ours:N", scale=alt.Scale(domain=[False, True], range=[MUTED, AMBER]), legend=None))
    base = alt.Chart(d).transform_filter(alt.datum.tier == pick)
    c = (base.mark_rule(strokeDash=[5, 4], color=INK).encode(x=alt.datum(0.95))
         + base.mark_bar(height=12).encode(x=alt.X("value:Q", title="share of runs whose 95% interval holds the truth",
                                                    scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                                           tooltip=["name", "panel", alt.Tooltip("value:Q", format=".0%"), "n"], **enc))
    return c.properties(width=250, height=140).facet(facet=alt.Facet("panel:N", sort=list(SCEN.values()), title=None),
                                                     columns=3, spacing=10).add_params(pick).properties(
        title="Does the interval hold the true number of gaps? (dashed line = the 95% it promises)")


def cr_error_chart():
    d = _read(CR_CSV)
    if d is None:
        return _empty("python -m eval.suite.recapture")
    d = d.filter((pl.col("kind") == "documents") & pl.col("metric").is_in(["coverage", "rel_error"])).with_columns(
        pl.col("method").replace(CR_NAMES).alias("name"), pl.col("dataset").replace(DATASET).alias("corpus pair"),
        (pl.col("method") == "capture_recapture").alias("ours"),
        pl.col("metric").replace({"coverage": "interval holds the truth", "rel_error": "error ÷ true total"}).alias("measure"))
    opts = sorted(set(d["tier"]))
    pick = alt.param(name="crd", value=next((o for o in opts if o.startswith("T0") and "seed" in o and "no" not in o), opts[0]),
                     bind=alt.binding_select(options=opts, name="Tier and planted gaps  "))
    shown = [r for r in CR_ROWS if r in set(d["name"])]
    enc = dict(y=alt.Y("name:N", sort=shown, title=None, axis=alt.Axis(labelLimit=220)),
               color=alt.Color("ours:N", scale=alt.Scale(domain=[False, True], range=[MUTED, AMBER]), legend=None))
    base = alt.Chart(d).transform_filter(alt.datum.tier == pick)
    c = (base.mark_rule(strokeWidth=2.2).encode(x=alt.X("lo:Q", title=None), x2="hi:Q", **enc)
         + base.mark_point(filled=True, size=70, opacity=1).encode(
             x="value:Q", tooltip=["name", "corpus pair", "measure", alt.Tooltip("value:Q", format=".3f"), "n"], **enc))
    return c.properties(width=240, height=150).facet(row=alt.Row("measure:N", title=None),
                                                     column=alt.Column("corpus pair:N", title=None), spacing=10).resolve_scale(
        x="independent").add_params(pick).properties(title="Real rulebooks, gaps planted by deleting targets, five text scores as finders")


def _gw(d):
    return d.with_columns(pl.col("method").replace(GW_NAMES).alias("name"), pl.col("dataset").replace(DATASET).alias("corpus pair"),
                          (pl.col("method") == "gromov_wasserstein").alias("ours"),
                          pl.col("method").str.starts_with("reference").alias("ref"))


def gw_retrieve_chart():
    d = _read(GW_CSV)
    if d is None:
        return _empty("python -m eval.suite.gw")
    d = _gw(d.filter((pl.col("component") == "retrieve") & (pl.col("metric") == "hit@3")
                     & (pl.col("kill").fill_null("") == "")))
    opts = [t for t in ("T0", "T2") if t in set(d["tier"])]
    pick = alt.param(name="gwr", value=opts[0], bind=alt.binding_select(options=opts, name="Tier (T2 = reworded)  "))
    shown = [r for r in GW_ROWS if r in set(d["name"])]
    base = alt.Chart(d).transform_filter(alt.datum.tier == pick).encode(
        x=alt.X("anchors:Q", title="share of links given as anchors", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 0.55])),
        color=alt.Color("name:N", sort=shown, scale=alt.Scale(domain=shown, range=[AMBER, TEAL, BLUE, RED, MUTED, MUTED][:len(shown)]),
                        title=None, legend=alt.Legend(orient="bottom", columns=2, labelLimit=300)),
        strokeDash=alt.condition(alt.datum.ref, alt.value([5, 4]), alt.value([1, 0])))
    c = (base.mark_area(opacity=0.12).encode(y="lo:Q", y2="hi:Q")
         + base.mark_line(point=True).encode(y=alt.Y("value:Q", title="right target in the top 3"),
                                             tooltip=["name", "corpus pair", "anchors", alt.Tooltip("value:Q", format=".3f"),
                                                      alt.Tooltip("chance:Q", format=".4f")]))
    return c.properties(width=270, height=220).facet(column=alt.Column("corpus pair:N", title=None), spacing=12).add_params(
        pick).properties(title="Proposing links across two unrelated embeddings (dashed = both sides in one shared space)")


def gw_checks_chart():
    d = _read(GW_CSV)
    if d is None:
        return _empty("python -m eval.suite.gw")
    d = _gw(d.filter((pl.col("metric") == "auc") & pl.col("component").is_in(["verify", "uncovered"]))).with_columns(
        pl.when(pl.col("component") == "uncovered").then(pl.lit("real gap over missing link"))
        .when(pl.col("tier") == "T4").then(pl.lit("look-alike wrong links"))
        .otherwise(pl.lit("random wrong links")).alias("check"))
    shown = [r for r in GW_ROWS if r in set(d["name"])]
    enc = dict(y=alt.Y("name:N", sort=shown, title=None, axis=alt.Axis(labelLimit=260)),
               color=alt.Color("ours:N", scale=alt.Scale(domain=[False, True], range=[MUTED, AMBER]), legend=None))
    base = alt.Chart(d)
    c = (base.mark_rule(strokeDash=[5, 4], color=MUTED).encode(x=alt.datum(0.5))
         + base.mark_rule(strokeWidth=2.2).encode(x=alt.X("lo:Q", title="AUC (0.5 = chance)", scale=alt.Scale(domain=[0, 1])),
                                                  x2="hi:Q", **enc)
         + base.mark_point(filled=True, size=70, opacity=1).encode(
             x="value:Q", tooltip=["name", "corpus pair", "check", alt.Tooltip("value:Q", format=".3f"), "n"], **enc))
    return c.properties(width=220, height=120).facet(row=alt.Row("check:N", title=None,
                                                                 header=alt.Header(labelAngle=0, labelAlign="left", labelAnchor="start",
                                                                                   labelOrient="top")),
                                                     column=alt.Column("corpus pair:N", title=None), spacing=10).properties(
        title="Checking an existing mapping when the two sides live in different spaces")


def gw_kill_chart():
    d = _read(GW_CSV)
    if d is None:
        return _empty("python -m eval.suite.gw")
    d = d.filter((pl.col("component") == "retrieve") & (pl.col("metric") == "hit@3") & (pl.col("tier") == "T0")
                 & (pl.col("method") == "gromov_wasserstein")).with_columns(
        pl.col("kill").fill_null("").replace({"": "real spaces"}).alias("run"), pl.col("dataset").replace(DATASET).alias("corpus pair"))
    runs = ["real spaces", "shuffled geometry", "random source space"]
    base = alt.Chart(d).encode(x=alt.X("anchors:Q", title="share of links given as anchors", axis=alt.Axis(format="%")),
                               color=alt.Color("run:N", sort=runs, scale=alt.Scale(domain=runs, range=[AMBER, RED, MUTED]), title=None,
                                               legend=alt.Legend(orient="bottom")))
    c = base.mark_line(point=True).encode(y=alt.Y("value:Q", title="right target in the top 3"),
                                          tooltip=["run", "corpus pair", "anchors", alt.Tooltip("value:Q", format=".3f")])
    return c.properties(width=270, height=180).facet(column=alt.Column("corpus pair:N", title=None), spacing=12).properties(
        title="Kill tests: break the shape and the gain should go")


CHARTS = {"cr-coverage": cr_coverage_chart, "cr-error": cr_error_chart, "gw-retrieve": gw_retrieve_chart,
          "gw-checks": gw_checks_chart, "gw-kill": gw_kill_chart}
