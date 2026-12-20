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

NAMES = {
    "lblkit_weak": "lblkit weak-link score", "mapping_context": "lblkit + mapping context",
    "1-sim:tfidf_word": "1 − similarity", "popularity prior": "popularity prior",
    "judge x prior": "similarity × popularity", "relative similarity": "similarity ÷ source's best",
    "ot:unbalanced+breadth [no competition]": "control: plug-in, no competition", "lblkit_conformal": "lblkit uncovered check",
    "1-max_sim:tfidf_word": "1 − best similarity", "tfidf_word": "similarity ranking",
    "ot:balanced": "balanced OT", "ot:partial": "partial OT", "ot:unbalanced": "unbalanced OT (default)",
    "ot:unbalanced+breadth": "+ breadth marginals (plug-in)", "ot:unbalanced+cocluster": "+ co-cluster mask",
    "ot:unbalanced+fgw0.3": "+ structure (FGW 0.3)", "ot:unbalanced+top10": "+ top-10 sparse",
}
BASELINES = ["lblkit weak-link score", "lblkit + mapping context", "lblkit uncovered check", "1 − similarity",
             "1 − best similarity", "similarity ranking", "popularity prior", "similarity × popularity",
             "similarity ÷ source's best"]
OT_ROWS = ["balanced OT", "partial OT", "unbalanced OT (default)", "+ breadth marginals (plug-in)",
           "+ co-cluster mask", "+ structure (FGW 0.3)", "+ top-10 sparse"]
ROWS = BASELINES + OT_ROWS + ["control: plug-in, no competition"]
TIER_NAME = {"T0": "as is", "T1": "scanned (OCR noise)", "T2": "targets reworded", "T3": "wrong target from the same family",
             "T4": "most similar wrong target", "T4p": "most similar wrong target, reworded",
             "T4b": "most similar wrong target among the mapping's neighbours"}
UNC_TIER = {"T0": "as is", "T1": "scanned (OCR noise)", "T2": "targets reworded", "T4": "deleted targets come back as look-alikes"}
DATASET = {"nist": "NIST 800-171 → 800-53", "cftc_units": "CFTC → EU margin units"}

_DATA: list = []


def results() -> pl.DataFrame | None:
    if not _DATA:
        _DATA.append(pl.read_csv(RESULTS, infer_schema_length=None) if RESULTS.exists() else None)
    return _DATA[0]


def _fmt(v, metric):
    if metric == "seconds":
        return f"{v:.2f} s" if v >= 0.01 else f"{v * 1000:.1f} ms"
    if metric == "auc_gain":
        return f"{v:+.2f}"
    return f"{v:.2f}"


def onum(check, metric, method, dataset, tier, ci="yes", variant=None) -> str:
    """One number from the OT eval, e.g. [[onum "flag wrong links" auc ot:unbalanced nist T4]].
    variant= keeps rows whose variant contains that text (natural gaps: "full mapping" / "no mapping").
    Directives cannot hold "]", so write a control as "ot:unbalanced+breadth (no competition)"."""
    method = method.replace("(", "[").replace(")", "]")
    d = results()
    if d is None:
        return '<span class="num">n/a</span>'
    d = d.filter((pl.col("check") == check) & (pl.col("metric") == metric) & (pl.col("method") == method)
                 & (pl.col("dataset") == dataset) & (pl.col("tier") == tier))
    if variant:
        d = d.filter(pl.col("variant").str.contains(variant, literal=True))
    if d.height == 0 or d["value"][0] is None:
        return '<span class="num">n/a</span>'
    v, lo, hi = (float(d[c][0]) if d[c][0] is not None else float("nan") for c in ("value", "lo", "hi"))
    if ci == "no" or np.isnan(lo) or metric == "seconds":
        return f'<span class="num">{_fmt(v, metric)}</span>'
    return f'<span class="num">{_fmt(v, metric)} [{_fmt(lo, metric)}, {_fmt(hi, metric)}]</span>'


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
              ("Unbalanced", "mass left behind costs τ a unit", "art. 7 keeps most of its mass", 1),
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
               "whatever is cheapest. Unbalanced OT (Chizat et al. 2018) charges a price τ for each unit left behind: small τ "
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
    b += tx(290, 60, "Co-clustering the similarity matrix finds concept", "sm")
    b += tx(290, 76, "groups shared by both corpora. Moving mass across", "sm")
    b += tx(290, 92, "groups costs extra (hatched), so mass stays inside", "sm")
    b += tx(290, 108, "the green blocks unless the text match is strong.", "sm")
    b += tx(290, 138, "It helps when the groups are right and hurts when", "sm")
    b += tx(290, 154, "real links cross them, as some NIST links do.", "sm")
    return fig(svg(640, 210, b, "ontology-masked cost"),
               "The co-cluster mask adds a fixed penalty to every source and target pair in different concept groups. The "
               "groups come from the similarity matrix itself (Dhillon 2001), or from an ontology you supply.")


FIGURES = {"ot-mass": mass_pic, "ot-knobs": knobs_pic, "ot-mask": mask_pic}


# ----------------------------------------------------------------------------- charts


def _empty():
    return alt.Chart(pl.DataFrame({"x": [0]})).mark_text(text="run python -m eval.suite.ot").properties(width="container")


def _named(d: pl.DataFrame) -> pl.DataFrame:
    return d.with_columns(pl.col("method").replace(NAMES).alias("name"),
                          pl.col("dataset").replace(DATASET).alias("corpus pair"),
                          pl.col("method").str.starts_with("ot:").alias("is_ot"))


def _dots(d, pick_field, pick, x_title, domain=(0, 1), rule_at=0.5, height=270):
    """Methods down the side, one panel per corpus pair, a dropdown for the tier."""
    shown = [r for r in ROWS if r in set(d["name"])]
    enc = dict(y=alt.Y("name:N", sort=shown, title=None, axis=alt.Axis(labelLimit=260)),
               color=alt.Color("is_ot:N", scale=alt.Scale(domain=[False, True], range=[MUTED, AMBER]), legend=None),
               opacity=alt.condition(alt.datum.method == "ot:unbalanced+breadth [no competition]", alt.value(0.45), alt.value(1.0)))
    base = alt.Chart(d).transform_filter(alt.datum[pick_field] == pick)
    rule = base.mark_rule(strokeWidth=2.2).encode(x=alt.X("lo:Q", title=x_title, scale=alt.Scale(domain=list(domain))), x2="hi:Q", **enc)
    dot = base.mark_point(filled=True, size=80).encode(
        x="value:Q", tooltip=["name", "corpus pair", "variant", alt.Tooltip("value:Q", format=".3f"),
                              alt.Tooltip("lo:Q", format=".3f"), alt.Tooltip("hi:Q", format=".3f"), "n"], **enc)
    ref = base.mark_rule(strokeDash=[5, 4], color=MUTED).encode(x=alt.datum(rule_at))
    return (ref + rule + dot).properties(width=290, height=height)


def verify_chart():
    d = results()
    if d is None:
        return _empty()
    d = _named(d.filter((pl.col("check") == "flag wrong links") & (pl.col("metric") == "auc")
                        & ~pl.col("method").str.contains("shuffled") & (pl.col("method") != "1-sim:tfidf_word")
                        & (pl.col("method") != "ot:unbalanced [no competition]")))
    d = d.with_columns(pl.col("tier").replace(TIER_NAME).alias("case"))
    opts = [TIER_NAME[k] for k in TIER_NAME if k in set(d["tier"])]
    pick = alt.param(name="otv", value=TIER_NAME["T4"], bind=alt.binding_select(options=opts, name="Wrong links  "))
    return _dots(d, "case", pick, "AUC for putting wrong links first (0.5 = chance)").facet(
        column=alt.Column("corpus pair:N", title=None), spacing=14).add_params(pick).properties(
        title="Which links are wrong? Transport (amber) against scores that use no transport (grey)")


def kill_chart():
    d = results()
    if d is None:
        return _empty()
    d = _named(d.filter((pl.col("component") == "kill tests") & pl.col("method").is_in(["ot:unbalanced", "ot:unbalanced+breadth"])))
    tests = {"plan minus judge x prior": "plan − similarity × popularity",
             "plan minus relative similarity": "plan − similarity ÷ source's best",
             "plan minus no competition": "plan − same plan with no competition",
             "rows shuffled minus popularity": "shuffled plan − popularity"}
    d = d.with_columns(pl.col("check").replace(tests).alias("test"))
    base = alt.Chart(d).encode(x=alt.X("tier:N", sort=list(TIER_NAME), title=None,
                                       axis=alt.Axis(labelExpr="{'T0':'as is','T1':'OCR','T2':'reworded','T3':'family',"
                                                               "'T4':'look-alike','T4p':'look-alike, reworded',"
                                                               "'T4b':'look-alike, neighbours'}[datum.value]", labelAngle=-35)),
                               color=alt.Color("name:N", scale=alt.Scale(domain=OT_ROWS[2:4], range=[AMBER, TEAL]),
                                               title=None, legend=alt.Legend(orient="bottom")), xOffset="name:N")
    c = (alt.Chart(d).mark_rule(color=INK).encode(y=alt.datum(0))
         + base.mark_rule(strokeWidth=2.2).encode(y=alt.Y("lo:Q", title="AUC difference"), y2="hi:Q")
         + base.mark_point(filled=True, size=60, opacity=1).encode(
             y="value:Q", tooltip=["name", "test", "corpus pair", "variant", alt.Tooltip("value:Q", format="+.3f"),
                                   alt.Tooltip("lo:Q", format="+.3f"), alt.Tooltip("hi:Q", format="+.3f")]))
    return c.properties(width=300, height=130).facet(
        row=alt.Row("test:N", title=None, sort=list(tests.values()),
                    header=alt.Header(labelAngle=0, labelAlign="left", labelAnchor="start", labelOrient="top")),
        column=alt.Column("corpus pair:N", title=None), spacing=10).resolve_scale(y="independent").properties(
        title="Kill tests: above zero means the plan adds something (top three) or leaks the mapping's shape (bottom)")


def gap_chart():
    d = results()
    if d is None:
        return _empty()
    d = _named(d.filter((pl.col("check") == "gap vs missing link") & (pl.col("metric") == "auc")))
    d = d.with_columns(pl.col("tier").replace(UNC_TIER).alias("case"))
    opts = [UNC_TIER[k] for k in UNC_TIER if k in set(d["tier"])]
    pick = alt.param(name="otu", value=UNC_TIER["T0"], bind=alt.binding_select(options=opts, name="Setting  "))
    return _dots(d, "case", pick, "AUC for real gap over missing link (0.5 = chance)", height=210).facet(
        column=alt.Column("corpus pair:N", title=None), spacing=14).add_params(pick).properties(
        title="A clause with no link: is it a real gap or a link nobody made?")


def natural_chart():
    d = results()
    if d is None:
        return _empty()
    d = _named(d.filter(pl.col("component") == "natural gaps"))
    d = d.with_columns(
        pl.when(pl.col("variant").str.contains("full mapping")).then(pl.lit("full mapping"))
        .when(pl.col("variant").str.contains("no mapping needed")).then(pl.lit("no mapping needed"))
        .otherwise(pl.lit("no mapping")).alias("mapping"),
        (pl.col("corpus pair") + ", " + pl.col("check").str.extract(r"\((\w+)\)") + " side").alias("panel"))
    d = d.filter(pl.col("mapping") != "full mapping")
    shown = [r for r in ROWS if r in set(d["name"])]
    base = alt.Chart(d).encode(y=alt.Y("name:N", sort=shown, title=None, axis=alt.Axis(labelLimit=260)),
                               color=alt.Color("is_ot:N", scale=alt.Scale(domain=[False, True], range=[MUTED, AMBER]), legend=None))
    c = (alt.Chart(d).mark_rule(strokeDash=[5, 4], color=MUTED).encode(x=alt.datum(0.5))
         + base.mark_rule(strokeWidth=2.2).encode(x=alt.X("lo:Q", title="AUC for never cited over cited (0.5 = chance)",
                                                          scale=alt.Scale(domain=[0, 1])), x2="hi:Q")
         + base.mark_point(filled=True, size=70, opacity=1).encode(
             x="value:Q", tooltip=["name", "panel", "variant", alt.Tooltip("value:Q", format=".3f"), "n"]))
    return c.properties(width=290, height=170).facet(facet=alt.Facet("panel:N", title=None,
                                                                     header=alt.Header(labelAngle=0, labelAlign="left", labelAnchor="start")),
                                                     columns=2, spacing=10).properties(
        title="Clauses the real mapping never cites, with no mapping given to the methods")


def explain_chart():
    """Which clue the OT explanation blames for each planted wrong link it flags."""
    f = Path(__file__).resolve().parents[1] / "benchmarks" / "ot_explain" / "planted_cause.csv"
    if not f.exists():
        return _empty()
    d = pl.read_csv(f)
    names = {"nist": "NIST 800-171 to 800-53", "cftc_units": "CFTC to EU margin", "attack_nist": "ATT&CK to NIST 800-53",
             "kev_attack": "CISA KEV to ATT&CK", "cuad": "CUAD contracts", "ics_mitigation": "ICS ATT&CK mitigations"}
    tier = {"T0": "random wrong target", "T4": "look-alike wrong target"}
    clue = {"text": "the wording", "structure": "the mapping's structure", "demand": "competition for the target"}
    order = sorted(set(d["dataset"]), key=lambda x: float(d.filter(pl.col("dataset") == x)["alpha"].mean()))
    rows = [f"{names.get(n, n)} ({t}), structure weight {float(d.filter((pl.col('dataset') == n) & (pl.col('tier') == k))['alpha'].mean()):.2f}"
            for n in order for k, t in tier.items()]
    d = d.with_columns(
        pl.struct("dataset", "tier", "alpha").map_elements(
            lambda r: f"{names.get(r['dataset'], r['dataset'])} ({tier[r['tier']]}), structure weight {r['alpha']:.2f}",
            return_dtype=pl.Utf8).alias("case"),
        pl.col("clue").replace(clue).alias("clue name"))
    return alt.Chart(d).mark_bar().encode(
        y=alt.Y("case:N", sort=rows, title=None, axis=alt.Axis(labelLimit=420)),
        x=alt.X("share:Q", stack="normalize", title="Share of flagged planted wrong links", axis=alt.Axis(format="%")),
        color=alt.Color("clue name:N", title="Blamed clue",
                        scale=alt.Scale(domain=list(clue.values()), range=["#6b8fb3", AMBER, MUTED])),
        tooltip=["case", "clue name", alt.Tooltip("share:Q", format=".0%"), "planted_flagged"],
    ).properties(width="container", height=330,
                 title="What the plan's explanation blames, by how much weight the method gives the mapping's structure")


CHARTS = {"ot-explain": explain_chart, "ot-verify": verify_chart, "ot-kill": kill_chart, "ot-gaps": gap_chart, "ot-natural": natural_chart}
