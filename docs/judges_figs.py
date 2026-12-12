"""Pictures and eval charts for the judges page (docs/content/techniques/judges.md).

Pictures are hand-drawn SVG in the scout theme. Charts read eval/suite/results/judges.csv,
written by `python -m eval.suite.judges`, so the page always shows the latest test-seed run."""
from __future__ import annotations

import os
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl

from visuals import box, fig, ln, svg, tx

INK, AMBER, TEAL, GREEN, RED, BLUE, MUTED = "#1c150d", "#e8902e", "#1f9e8e", "#54b441", "#df5236", "#3a6ea5", "#9b8a6f"
RESULTS = Path(os.environ.get("LBLKIT_JUDGES_CSV") or Path(__file__).resolve().parent.parent / "eval" / "suite" / "results" / "judges.csv")

SCEN = {"independent": "all independent", "family_minority": "echo family, minority",
        "family_majority": "echo family, majority", "rubber_stamps": "rubber stamps", "mixed": "mixed"}
SCEN_ORDER = list(SCEN.values())
ACC = {"hard": "harder judges (60–75% right)", "easy": "easier judges (75–90% right)"}

_DATA: list = []


def results() -> pl.DataFrame | None:
    if not _DATA:
        _DATA.append(pl.read_csv(RESULTS, infer_schema_length=None) if RESULTS.exists() else None)
    return _DATA[0]


def jnum(component, metric, method, scenario, acc="hard", decoys="40", group="main", ci="yes") -> str:
    """One number from the judges eval, e.g. [[jnum fuse accuracy "fuse (default)" family_majority]]."""
    d = results()
    if d is None:
        return '<span class="num">n/a</span>'
    d = d.filter((pl.col("component") == component) & (pl.col("metric") == metric) & (pl.col("method") == method)
                 & (pl.col("scenario") == scenario) & (pl.col("acc") == acc) & (pl.col("n_decoys") == int(decoys))
                 & (pl.col("group") == group))
    if d.height == 0:
        return '<span class="num">n/a</span>'
    v, lo, hi = (float(d[c][0]) for c in ("mean", "lo", "hi"))
    if ci == "no" or np.isnan(lo):
        return f'<span class="num">{v:.2f}</span>'
    return f'<span class="num">{v:.2f} [{lo:.2f}, {hi:.2f}]</span>'


# ----------------------------------------------------------------------------- pictures


def _grid(x0, y0, rows, cell=22, gap=3):
    """rows: list of (label, cls_label, marks) where marks is a string of 'r' (right) and 'w' (wrong)."""
    out = ""
    for i, (label, lcls, marks) in enumerate(rows):
        y = y0 + i * (cell + gap)
        out += box(x0, y, 92, cell, lcls) + tx(x0 + 8, y + cell - 7, label, "sm")
        for j, m in enumerate(marks):
            x = x0 + 100 + j * (cell + gap)
            out += box(x, y, cell, cell, "ok" if m == "r" else "gap", 2)
            out += tx(x + cell / 2, y + cell - 7, "✓" if m == "r" else "✗", "sm", "middle")
    return out


def echo_pic():
    rows = [("agent A", "part", "rrwrrwrrrw"), ("agent A′", "part", "rrwrrwrrrw"), ("agent A″", "part", "rrwrrwrrww"),
            ("agent B", "ca", "rrrrwrrrrr"), ("analyst C", "cb", "rwrrrrrrrr")]
    b = tx(10, 18, "Five judges, ten links: ✓ judged right, ✗ judged wrong", "tl")
    b += _grid(10, 32, rows)
    for j in (2, 5, 9):
        x = 110 + j * 25
        b += f'<rect x="{x - 2}" y="30" width="26" height="80" rx="3" style="fill:none;stroke:var(--red);stroke-width:2;stroke-dasharray:4 3"/>'
    b += tx(375, 48, "The three A agents share a base model,", "sm") + tx(375, 63, "so they miss the same links.", "sm")
    b += tx(375, 88, "On the circled links three wrong votes", "sm") + tx(375, 103, "beat two right ones.", "sm")
    b += tx(375, 128, "Dawid–Skene counts them as three", "sm") + tx(375, 143, "witnesses. They are closer to one.", "sm")
    return fig(svg(640, 160, b, "an echo family of judges outvoting independent ones"),
               "Every vote looks independent on its own. The trouble only shows across judges: three of them are wrong on "
               "the same links. A vote-counting model that assumes independence hears one opinion three times and gives it "
               "three times the weight.")


def decoy_pic():
    n = 40
    rng = np.random.default_rng(4)
    a = np.zeros(n, bool)
    b_ = np.zeros(n, bool)
    a[:10] = True
    b_[:7] = True
    b_[rng.choice(np.arange(10, n), 5, replace=False)] = True
    s = tx(10, 18, "40 decoy links: made-up links we know are wrong", "tl")
    cell, gap = 13, 2
    for r, (name, v) in enumerate((("judge A accepted", a), ("judge B accepted", b_))):
        y = 32 + r * 22
        s += tx(10, y + 11, name, "sm")
        for i in range(n):
            x = 130 + i * (cell + gap)
            both = a[i] and b_[i]
            cls = "gap" if both else ("part" if v[i] else "cell")
            s += box(x, y, cell, cell, cls, 2)
    s += tx(130, 92, f"A fell for {a.sum()}, B for {b_.sum()}. If they slipped independently, both would accept about "
            f"{a.sum()} × {b_.sum()} / {n} = {a.sum() * b_.sum() / n:.1f}.", "sm")
    s += tx(130, 108, f"They both accepted {int((a & b_).sum())} (red). The chance of that many by luck is tiny, so they "
            "share a blind spot.", "sm")
    return fig(svg(800, 118, s, "decoy co-acceptance test"),
               "The decoy test needs no model of the truth: on decoys the right answer is known, so every acceptance is a "
               "mistake. Two independent judges make mistakes on the same decoys only as often as chance allows. A "
               "one-sided Fisher exact test says how surprising the overlap is.")


def stamp_pic():
    b = tx(10, 18, "Who copied whom?", "tl")
    b += box(10, 34, 160, 40, "part") + tx(20, 52, "agent", "sm") + tx(20, 66, "wrong on 30 links", "sm mut")
    b += box(10, 104, 160, 40, "cb") + tx(20, 122, "analyst", "sm") + tx(20, 136, "wrong on 26 links", "sm mut")
    b += ln(90, 74, 90, 104, "ln", True)
    # venn of errors
    b += '<circle cx="330" cy="88" r="58" style="fill:#fbe5c8;stroke:var(--amber);stroke-width:1.8;opacity:.9"/>'
    b += '<circle cx="355" cy="92" r="44" style="fill:#d8efeb;stroke:var(--teal);stroke-width:1.8;opacity:.85"/>'
    b += tx(285, 60, "agent's errors", "sm") + tx(355, 96, "22 shared", "sm", "middle") + tx(395, 150, "analyst's", "sm")
    b += tx(440, 56, "The analyst shares 22 of the agent's 30 errors, far more", "sm")
    b += tx(440, 72, "than two independent people would. That is the copy test.", "sm")
    b += tx(440, 98, "Direction: the analyst's own mistakes (4 outside the", "sm")
    b += tx(440, 114, "overlap) are few, and its shared ones look like the agent's.", "sm")
    b += tx(440, 130, "A copier inherits the source's errors and adds a few", "sm")
    b += tx(440, 146, "of its own, so the arrow points from agent to analyst.", "sm")
    return fig(svg(800, 160, b, "copy detection with direction for a rubber-stamping analyst"),
               "A rubber stamp is a person who mostly accepts what an agent proposed. Their errors are a subset of the "
               "agent's errors plus a few of their own. Copy detection (Dong et al. 2009) weighs shared errors much more "
               "than shared right answers, because right answers are shared by everyone who is right.")


def fuse_pic():
    b = tx(10, 18, "Before: five votes on one link", "tl") + tx(420, 18, "After: three voters", "tl")
    for i, (lab, cls, v) in enumerate((("A", "part", "✗"), ("A′", "part", "✗"), ("A″", "part", "✗"), ("B", "ca", "✓"), ("C", "cb", "✓"))):
        b += box(10 + i * 60, 34, 52, 40, cls) + tx(36 + i * 60, 52, lab, "sm", "middle") + tx(36 + i * 60, 68, v, "", "middle")
    b += tx(10, 96, "3 against 2: the link is called wrong", "sm")
    b += ln(320, 54, 410, 54, "ln", True)
    b += box(420, 34, 140, 40, "part") + tx(490, 52, "A family", "sm", "middle") + tx(490, 68, "pattern ✗✗✗", "sm", "middle")
    b += box(570, 34, 52, 40, "ca") + tx(596, 52, "B", "sm", "middle") + tx(596, 68, "✓", "", "middle")
    b += box(630, 34, 52, 40, "cb") + tx(656, 52, "C", "sm", "middle") + tx(656, 68, "✓", "", "middle")
    b += tx(420, 96, "The family is one voter whose patterns are learned:", "sm")
    b += tx(420, 112, "✗✗✗ happens on right links too, so it counts for little.", "sm")
    return fig(svg(770, 124, b, "dependence-aware fusion merges an echo family into one voter"),
               "Once a group is found, the model treats it as one judge with a joint vote (✓✓✓, ✓✓✗, …). Dawid–Skene then "
               "learns how often each pattern shows up on right and on wrong links. A copier simply joins the group of the "
               "judge it copies.")


FIGURES = {"judges-echo": echo_pic, "judges-decoy": decoy_pic, "judges-stamp": stamp_pic, "judges-fuse": fuse_pic}


# ----------------------------------------------------------------------------- charts

FUSE_ROWS = ["majority vote", "Dawid-Skene", "crowd-kit GLAD", "crowd-kit MACE", "Dawid-Skene + decoys",
             "fuse (default)", "fuse + 30 checked links", "fuse, true groups (ceiling)"]
FUSE_COLOR = {"majority vote": MUTED, "Dawid-Skene": INK, "crowd-kit GLAD": BLUE, "crowd-kit MACE": "#8fb0d3",
              "Dawid-Skene + decoys": RED, "fuse (default)": AMBER, "fuse + 30 checked links": GREEN,
              "fuse, true groups (ceiling)": TEAL}


def _cond(d: pl.DataFrame) -> pl.DataFrame:
    return d.with_columns(
        pl.col("scenario").replace(SCEN).alias("panel"),
        (pl.col("acc").replace({"hard": "harder judges", "easy": "easier judges"}) + ", "
         + pl.when(pl.col("n_decoys") > 0).then(pl.col("n_decoys").cast(str) + " decoys").otherwise(pl.lit("no decoys"))).alias("setting"))


def _fuse_chart(metric: str, title: str, xtitle: str, domain):
    d = results()
    if d is None:
        return alt.Chart(pl.DataFrame({"x": [0]})).mark_text(text="run python -m eval.suite.judges").properties(width="container")
    d = _cond(d.filter((pl.col("group") == "main") & (pl.col("component") == "fuse") & (pl.col("metric") == metric)
                       & pl.col("method").is_in(FUSE_ROWS)))
    if metric == "block wins":
        d = d.filter(pl.col("scenario") != "independent")
    settings = ["harder judges, 40 decoys", "easier judges, 40 decoys", "harder judges, no decoys", "easier judges, no decoys"]
    pick = alt.param(name="setting", value=settings[0],
                     bind=alt.binding_select(options=settings, name="Setting  "))
    color = alt.Color("method:N", scale=alt.Scale(domain=FUSE_ROWS, range=[FUSE_COLOR[m] for m in FUSE_ROWS]),
                      legend=alt.Legend(title=None, columns=2))
    base = alt.Chart(d).transform_filter(alt.datum.setting == pick).encode(
        y=alt.Y("method:N", sort=FUSE_ROWS, title=None, axis=alt.Axis(labelLimit=240)), color=color)
    rule = base.mark_rule(strokeWidth=2.2).encode(x=alt.X("lo:Q", title=xtitle, scale=alt.Scale(domain=domain)), x2="hi:Q")
    dot = base.mark_point(filled=True, size=80, opacity=1).encode(
        x="mean:Q", tooltip=["method", "panel", "setting", alt.Tooltip("mean:Q", format=".3f"),
                             alt.Tooltip("lo:Q", format=".3f"), alt.Tooltip("hi:Q", format=".3f"), "n"])
    c = (rule + dot).properties(width="container", height=135).facet(
        row=alt.Row("panel:N", sort=SCEN_ORDER, title=None, header=alt.Header(labelAngle=0, labelAlign="left", labelAnchor="start", labelOrient="top")),
        spacing=6).add_params(pick).properties(title=title)
    return c


def fuse_accuracy_chart():
    return _fuse_chart("accuracy", "Share of links judged correctly, by panel", "accuracy (higher is better)", [0.4, 1.0])


def block_wins_chart():
    return _fuse_chart("block wins", "When a block is wrong together and the rest are right, who wins?",
                       "share of those links where the wrong block won (lower is better)", [0, 1])


DET_ROWS = ["decoy co-acceptance", "copy detection", "leftover agreement (BVR)", "learned structure"]
DET_COLOR = [AMBER, RED, BLUE, TEAL]


def detect_chart():
    d = results()
    if d is None:
        return alt.Chart(pl.DataFrame({"x": [0]})).mark_text(text="run python -m eval.suite.judges")
    d = _cond(d.filter((pl.col("group") == "main") & (pl.col("component") == "detect")
                       & (pl.col("scenario") != "independent") & pl.col("metric").is_in(["auc", "precision"])))
    chance = d.filter(pl.col("method") == "chance").select("panel", "setting", "metric", pl.col("mean").alias("chance"))
    d = d.filter(pl.col("method") != "chance").join(chance, on=["panel", "setting", "metric"], how="left")
    d = d.with_columns(pl.col("metric").replace({"auc": "AUC (ranking)", "precision": "precision (of flagged pairs)"}))
    settings = ["harder judges, 40 decoys", "easier judges, 40 decoys", "harder judges, no decoys", "easier judges, no decoys"]
    pick = alt.param(name="dsetting", value=settings[0], bind=alt.binding_select(options=settings, name="Setting  "))
    base = alt.Chart(d).transform_filter(alt.datum.setting == pick)
    enc = dict(y=alt.Y("method:N", sort=DET_ROWS, title=None, axis=alt.Axis(labelLimit=200)),
               color=alt.Color("method:N", scale=alt.Scale(domain=DET_ROWS, range=DET_COLOR), legend=None))
    rule = base.mark_rule(strokeWidth=2.2).encode(x=alt.X("lo:Q", title=None, scale=alt.Scale(domain=[0, 1])), x2="hi:Q", **enc)
    dot = base.mark_point(filled=True, size=80, opacity=1).encode(
        x="mean:Q", tooltip=["method", "panel", alt.Tooltip("mean:Q", format=".3f"), alt.Tooltip("chance:Q", format=".3f"), "n"], **enc)
    ch = base.mark_tick(color=MUTED, thickness=2, size=18).encode(x="chance:Q", y=alt.Y("method:N", sort=DET_ROWS))
    return (ch + rule + dot).properties(width=260, height=110).facet(
        row=alt.Row("panel:N", sort=SCEN_ORDER[1:], title=None, header=alt.Header(labelAngle=0, labelAlign="left", labelAnchor="start", labelOrient="top")),
        column=alt.Column("metric:N", title=None), spacing=8).add_params(pick).properties(
        title="How well each test finds the dependent pairs (grey tick: chance)")


def stress_chart():
    d = results()
    if d is None:
        return alt.Chart(pl.DataFrame({"x": [0]})).mark_text(text="run python -m eval.suite.judges")
    keep = ["Dawid-Skene + decoys", "fuse (default)", "fuse, true groups (ceiling)"]
    d = d.filter((pl.col("component") == "fuse") & (pl.col("metric") == "accuracy") & pl.col("method").is_in(keep)
                 & pl.col("scenario").is_in(["family_majority", "rubber_stamps", "mixed"]) & (pl.col("acc") == "hard"))
    d = d.filter((pl.col("group") != "main") | (pl.col("n_decoys") == 40))
    d = d.with_columns(
        pl.when(pl.col("group") == "main").then(pl.lit("40 decoys (main grid)"))
        .when(pl.col("group") == "decoys").then(pl.col("n_decoys").cast(str) + " decoys")
        .when(pl.col("group") == "easy decoys").then(pl.lit("40 obvious decoys"))
        .otherwise(pl.lit("40 decoys, 60% coverage")).alias("condition"),
        pl.col("scenario").replace(SCEN).alias("panel"))
    order = ["20 decoys", "40 decoys (main grid)", "80 decoys", "40 obvious decoys", "40 decoys, 60% coverage"]
    color = alt.Color("method:N", scale=alt.Scale(domain=keep, range=[RED, AMBER, TEAL]), legend=alt.Legend(title=None))
    base = alt.Chart(d).encode(x=alt.X("condition:N", sort=order, title=None, axis=alt.Axis(labelAngle=-25, labelLimit=200)),
                               color=color, xOffset=alt.XOffset("method:N", sort=keep))
    c = (base.mark_rule(strokeWidth=2.2).encode(y=alt.Y("lo:Q", title="accuracy", scale=alt.Scale(domain=[0.4, 1])), y2="hi:Q")
         + base.mark_point(filled=True, size=70, opacity=1).encode(y="mean:Q", tooltip=["method", "condition", alt.Tooltip("mean:Q", format=".3f"), "n"]))
    return c.properties(width=230, height=220).facet(column=alt.Column("panel:N", sort=SCEN_ORDER, title=None), spacing=10).properties(
        title="Harder judges: how many decoys you need, and what happens when judges rarely fall for them")


CHARTS = {"judges-accuracy": fuse_accuracy_chart, "judges-blocks": block_wins_chart, "judges-detect": detect_chart,
          "judges-stress": stress_chart}
