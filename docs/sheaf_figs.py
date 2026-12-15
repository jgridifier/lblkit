"""Pictures and eval charts for the sheaf consistency page.

Pictures are hand-drawn SVG in the scout theme. Charts read benchmarks/sheaf_dev/*.csv, written by
`python benchmarks/sheaf_dev/eval.py test | mapping | suggest`, so the page shows the latest
test-seed run."""
from __future__ import annotations

import os
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl

from visuals import box, fig, ln, svg, tx

INK, AMBER, TEAL, GREEN, RED, BLUE, MUTED = "#1c150d", "#e8902e", "#1f9e8e", "#54b441", "#df5236", "#3a6ea5", "#9b8a6f"
HERE = Path(os.environ.get("LBLKIT_SHEAF_DIR") or Path(__file__).resolve().parent.parent / "benchmarks" / "sheaf_dev")
LINKS, MAPPING, SUGGEST = HERE / "sheaf_eval.csv", HERE / "sheaf_mapping.csv", HERE / "sheaf_suggest.csv"

DATASET = {"nist": "NIST 800-171 → 800-53", "cftc_units": "EU margin RTS → CFTC rules"}
CHECK = {"T0": "random wrong target", "T3": "wrong target, same section", "T4": "look-alike wrong target",
         "T4p": "look-alike, wording paraphrased", "T4b": "look-alike from the neighbours' targets"}
NAMES = {"sheaf_consistency": "sheaf consistency (new)", "text channel only": "same scoring, wording only",
         "nearest neighbour": "nearest neighbour (wording)", "mapping_context (default)": "mapping_context (today's default)",
         "ot_mapping_structure": "OT on the mapping graph", "co-link only (gaps.context)": "co-link only"}
ROWS = list(NAMES.values())
KILLS = {"sheaf_consistency": "sheaf consistency", "text channel only": "wording only",
         "ablation: no tree channel": "without the section tree", "ablation: no cocite channel": "without co-citation",
         "ablation: no section channel": "without the neighbours",
         "ablation: section without harmonic solve": "neighbours without the harmonic solve",
         "KILL tree ids shuffled": "KILL: ids shuffled", "KILL mapping rewired": "KILL: other links rewired"}
KROWS = list(KILLS.values())

_DATA: dict = {}


def _read(path: Path) -> pl.DataFrame | None:
    if path not in _DATA:
        _DATA[path] = pl.read_csv(path, infer_schema_length=None) if path.exists() else None
    return _DATA[path]


def _num(v, lo=None, hi=None, ci="yes", pct=False):
    f = (lambda x: f"{x:.0%}") if pct else (lambda x: f"{x:.2f}")
    if ci == "no" or lo is None or lo != lo:
        return f'<span class="num">{f(v)}</span>'
    return f'<span class="num">{f(v)} [{f(lo)}, {f(hi)}]</span>'


def _na():
    return '<span class="num">n/a</span>'


def snum(kind, method, dataset, what="T4", ci="yes") -> str:
    """One number for the page.

    [[snum link sheaf_consistency nist T4]]           AUC with 95% interval
    [[snum mapping sheaf_index cftc_units lookalike]]  Spearman of the index with the wrong-link share
    [[snum suggest sheaf cftc_units hit3]]             placement hit rate with 95% interval
    [[snum weight cocite cftc_units]]                  mean fitted channel weight"""
    if kind == "link":
        d = _read(LINKS)
        if d is None:
            return _na()
        d = d.filter((pl.col("method") == method) & (pl.col("dataset") == dataset) & (pl.col("tier") == what))
        return _num(d["auc"][0], d["lo"][0], d["hi"][0], ci) if d.height else _na()
    if kind == "mapping":
        d = _read(MAPPING)
        if d is None:
            return _na()
        d = d.filter((pl.col("dataset") == dataset) & (pl.col("mode") == what))
        if d.height == 0:
            return _na()
        rho = d.select(pl.corr(method, "rate", method="spearman")).item()
        return _num(rho, ci="no")
    if kind == "suggest":
        d = _read(SUGGEST)
        if d is None:
            return _na()
        d = d.filter((pl.col("method") == method) & (pl.col("dataset") == dataset) & (pl.col("metric") == what))
        return _num(d["value"][0], d["lo"][0], d["hi"][0], ci, pct=True) if d.height else _na()
    if kind == "weight":
        d = _read(MAPPING)
        if d is None:
            return _na()
        d = d.filter(pl.col("dataset") == dataset)
        return _num(float(d[f"w_{method}"].mean()), ci="no") if d.height else _na()
    return _na()


# ----------------------------------------------------------------------------- pictures


def _node(x, y, label, cls="nb", w=58):
    return box(x - w / 2, y - 11, w, 22, cls, 4) + tx(x, y + 4, label, "sm", "middle")


def _curve(x1, y1, x2, y2, color, dash=False, width=1.8):
    mx = (x1 + x2) / 2
    d = ' stroke-dasharray="6 4"' if dash else ""
    return (f'<path d="M{x1},{y1} C{mx},{y1} {mx},{y2} {x2},{y2}" '
            f'style="fill:none;stroke:{color};stroke-width:{width}"{d}/>')


def glue_pic():
    b = tx(10, 18, "Every link looks fine on its own. Together, one of them does not fit.", "tl")
    # source tree (left)
    b += tx(110, 44, "source rulebook", "th", "middle") + _node(110, 66, "Art. 3", "nb", 70)
    src = [("3(1)", 40), ("3(2)", 110), ("3(3)", 180)]
    for lab, x in src:
        b += ln(110, 77, x, 108) + _node(x, 120, lab)
    src2 = [("4(1)", 40), ("4(2)", 110)]
    b += _node(75, 172, "Art. 4", "nb", 70)
    for lab, x in src2:
        b += ln(75, 183, x, 212) + _node(x, 224, lab)
    # target tree (right)
    b += tx(760, 44, "target rulebook", "th", "middle")
    tgt = {"A": (690, 66, ["A.1", "A.2", "A.3"]), "B": (830, 172, ["B.1", "B.2"])}
    pos = {}
    for k, (x, y, kids) in tgt.items():
        b += _node(x, y, f"§ {k}", "nb", 60)
        for i, lab in enumerate(kids):
            kx = x - 70 + i * 70 if k == "A" else x - 35 + i * 70
            b += ln(x, y + 11, kx, y + 42) + _node(kx, y + 54, lab)
            pos[lab] = (kx - 29, y + 54)
    # links
    good = [((40, 120), "A.1"), ((110, 120), "A.2"), ((40, 224), "B.1"), ((110, 224), "B.2")]
    for (x, y), t in good:
        b += _curve(x + 29, y, *pos[t], TEAL)
    b += _curve(209, 120, *pos["B.2"], RED, dash=True, width=2.4)
    for i, line in enumerate(["3(3) reads a lot like B.2, so a wording check passes it.",
                              "But its siblings 3(1) and 3(2) land in § A,",
                              "and nobody else cites B.2 together with § A."]):
        b += tx(420, 52 + 16 * i, line, "sm", "middle")
    b += tx(450, 258, "The local pieces do not glue: that is the tear the sheaf finds.", "th", "middle")
    return fig(svg(900, 266, b, "a mapping whose links fail to fit together"),
               "Each source clause has a landing spot in the target rulebook: where its links go. Clauses that sit together "
               "in the source (siblings in the section tree, clauses that share targets) should land near each other in the "
               "target (same branch, targets cited together). A sheaf is the bookkeeping for exactly this: local data on "
               "each clause, and a rule for when neighbouring pieces agree.")


def _bars(x0, y0, vals, hi, color, label, w=24):
    out = tx(x0 - 8, y0 + 34, label, "sm", "end")
    for i, v in enumerate(vals):
        h = 44 * v
        cls = f"fill:{color if i != hi else AMBER};stroke:var(--ink);stroke-width:.8"
        out += f'<rect x="{x0 + i * (w + 6)}" y="{y0 + 44 - h}" width="{w}" height="{h}" style="{cls}"/>'
    return out


def vote_pic():
    b = tx(10, 18, "Where should clause 3(3) land? Four channels answer, each without 3(3)'s own links.", "tl")
    cands = ["A.1", "A.2", "A.3", "B.1", "B.2", "C.1"]
    x0 = 230
    for i, c in enumerate(cands):
        b += tx(x0 + i * 30 + 12, 46, c, "sm", "middle")
    rows = [("wording", [0.55, 0.5, 0.7, 0.3, 0.95, 0.2], TEAL),
            ("section tree", [0.9, 0.9, 1.0, 0.15, 0.15, 0.05], BLUE),
            ("co-citation", [0.8, 0.85, 0.9, 0.1, 0.05, 0.05], BLUE),
            ("neighbours", [0.9, 0.95, 0.8, 0.1, 0.1, 0.05], BLUE)]
    for k, (lab, vals, col) in enumerate(rows):
        b += _bars(x0, 52 + k * 52, vals, 4, col, lab)
    comb = np.ones(len(cands))
    for (_, vals, _), w in zip(rows, (1.0, 0.5, 0.5, 0.5)):
        comb = comb * np.array(vals) ** w
    comb = comb / comb.max()
    b += _bars(x0 + 260, 52 + 1.5 * 52, comb.tolist(), 4, GREEN, "")
    b += tx(x0 + 260 + 87, 52 + 1.5 * 52 - 10, "combined vote", "th", "middle")
    b += ln(x0 + 185, 52 + 1.5 * 52 + 22, x0 + 250, 52 + 1.5 * 52 + 22, "ln", True)
    note = ["The mapping sets the weights:", "a channel that predicts its", "own links counts more.", "",
            "Orange: where 3(3) is linked.", "Its share of the combined", "vote is small, so its", "discord is high."]
    for i, line in enumerate(note):
        b += tx(690, 80 + 16 * i, line, "sm")
    return fig(svg(900, 270, b, "four channels voting on where a clause lands"),
               "For each link, lblkit hides the source clause's own links and asks the rest of the mapping where the clause "
               "should land. Wording alone favours the look-alike. The section tree, co-citation and the neighbours' landing "
               "spots favour § A. Multiplying the votes (adding them on a log scale) gives a probability for every candidate, "
               "and a link's discord is how unlikely its target is.")


FIGURES = {"sheaf-glue": glue_pic, "sheaf-vote": vote_pic}


# ----------------------------------------------------------------------------- charts


def _empty(cmd):
    return alt.Chart(pl.DataFrame({"x": [0]})).mark_text(text=f"run {cmd} to fill this chart").properties(width=400, height=60)


def _links(d, names):
    return d.filter(pl.col("method").is_in(list(names)) & pl.col("tier").is_in(list(CHECK))).with_columns(
        pl.col("method").replace(names).alias("name"), pl.col("dataset").replace(DATASET).alias("corpus pair"),
        pl.col("tier").replace(CHECK).alias("check"), (pl.col("method") == "sheaf_consistency").alias("ours"))


def _dots(d, rows, title, width=210, height=120):
    shown = [r for r in rows if r in set(d["name"])]
    checks = [c for c in CHECK.values() if c in set(d["check"])]
    enc = dict(y=alt.Y("name:N", sort=shown, title=None, axis=alt.Axis(labelLimit=260)),
               color=alt.Color("ours:N", scale=alt.Scale(domain=[False, True], range=[MUTED, AMBER]), legend=None))
    base = alt.Chart(d)
    c = (base.mark_rule(strokeWidth=2.2).encode(x=alt.X("lo:Q", title="AUC, wrong vs right links (0.5 = chance)",
                                                         scale=alt.Scale(domain=[0, 1])), x2="hi:Q", **enc)
         + base.mark_point(filled=True, size=70, opacity=1).encode(
             x="auc:Q", tooltip=["name", "corpus pair", "check", alt.Tooltip("auc:Q", format=".3f"),
                                 alt.Tooltip("lo:Q", format=".3f"), alt.Tooltip("hi:Q", format=".3f"), "n"], **enc))
    return c.properties(width=width, height=height).facet(
        row=alt.Row("check:N", sort=checks, title=None,
                    header=alt.Header(labelAngle=0, labelAlign="left", labelAnchor="start", labelOrient="top")),
        column=alt.Column("corpus pair:N", title=None), spacing=10).properties(title=title)


def links_chart():
    d = _read(LINKS)
    if d is None:
        return _empty("python benchmarks/sheaf_dev/eval.py test")
    return _dots(_links(d, NAMES), ROWS, "Flagging wrong links, held-out seeds (dots: AUC, bars: 95% interval)")


def kill_chart():
    d = _read(LINKS)
    if d is None:
        return _empty("python benchmarks/sheaf_dev/eval.py test")
    d = _links(d, KILLS).filter(pl.col("tier").is_in(["T0", "T4"]))
    return _dots(d, KROWS, "Kill tests and ablations: take a channel away and see what goes", height=150)


def mapping_chart():
    d = _read(MAPPING)
    if d is None:
        return _empty("python benchmarks/sheaf_dev/eval.py mapping")
    cols = {"sheaf_index": "sheaf index (new)", "nn_mean": "mean wording score", "mapping_context_mean": "mean mapping_context score"}
    long = d.unpivot(index=["dataset", "mode", "seed", "rate"], on=list(cols), variable_name="m", value_name="v")
    long = long.group_by("dataset", "mode", "rate", "m").agg(pl.col("v").mean())
    long = long.with_columns(((pl.col("v") - pl.col("v").min().over("dataset", "mode", "m"))
                              / (pl.col("v").max() - pl.col("v").min()).over("dataset", "mode", "m")).alias("scaled"),
                             pl.col("m").replace(cols).alias("index"),
                             (pl.col("dataset").replace(DATASET) + pl.lit(" · ")
                              + pl.col("mode").replace({"random": "random wrong links", "lookalike": "look-alike wrong links"}))
                             .alias("panel"))
    shown = list(cols.values())
    c = alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("rate:Q", title="share of wrong links in the mapping", axis=alt.Axis(format="%")),
        y=alt.Y("scaled:Q", title="index, scaled 0–1 per panel (should rise)"),
        color=alt.Color("index:N", sort=shown, scale=alt.Scale(domain=shown, range=[AMBER, TEAL, MUTED]), title=None,
                        legend=alt.Legend(orient="bottom")),
        tooltip=["panel", "index", "rate", alt.Tooltip("v:Q", format=".3f")])
    return c.properties(width=190, height=150).facet(facet=alt.Facet("panel:N", title=None), columns=2, spacing=12).properties(
        title="One number per mapping: does it get worse as the mapping gets worse?")


def weights_chart():
    d = _read(MAPPING)
    if d is None:
        return _empty("python benchmarks/sheaf_dev/eval.py mapping")
    ch = {"w_text": "wording", "w_tree": "section tree", "w_cocite": "co-citation", "w_section": "neighbours"}
    long = d.unpivot(index=["dataset"], on=list(ch), variable_name="c", value_name="w").group_by("dataset", "c").agg(
        pl.col("w").mean()).with_columns(pl.col("c").replace(ch).alias("channel"),
                                         pl.col("dataset").replace(DATASET).alias("corpus pair"))
    order = list(ch.values())
    c = alt.Chart(long).mark_bar().encode(
        y=alt.Y("channel:N", sort=order, title=None),
        x=alt.X("w:Q", title="fitted weight (per unit of log-vote)"),
        color=alt.Color("channel:N", sort=order, scale=alt.Scale(domain=order, range=[TEAL, BLUE, AMBER, GREEN]), legend=None),
        tooltip=["corpus pair", "channel", alt.Tooltip("w:Q", format=".2f")])
    return c.properties(width=260, height=110).facet(column=alt.Column("corpus pair:N", title=None), spacing=12).properties(
        title="What each mapping follows: channel weights fitted on its own links, no labels")


CHARTS = {"sheaf-links": links_chart, "sheaf-kill": kill_chart, "sheaf-mapping": mapping_chart, "sheaf-weights": weights_chart}
