"""Pictures and eval charts for the coverage holes page.

Pictures are hand-drawn SVG in the scout theme. Charts read eval/suite/results/holes.csv, written by
`python -m eval.suite.holes` (held-out seeds 0-9), so the page shows the latest held-out run."""
from __future__ import annotations

import os
from pathlib import Path

import altair as alt
import polars as pl

from visuals import box, fig, ln, svg, tx

INK, AMBER, TEAL, GREEN, RED, BLUE, MUTED = "#1c150d", "#e8902e", "#1f9e8e", "#54b441", "#df5236", "#3a6ea5", "#9b8a6f"
CSV = Path(os.environ.get("LBLKIT_HOLES_CSV") or Path(__file__).resolve().parent.parent / "eval" / "suite" / "results" / "holes.csv")

DATASET = {"nist": "NIST 800-171 → 800-53", "cftc_units": "EU margin RTS → CFTC (articles)",
           "cftc_clause": "EU margin RTS → CFTC (clauses)"}
TIER = {"T0": "as is", "T2": "targets reworded", "T4": "look-alike decoys"}
REGION = {"coverage_holes": "coverage holes (new)", "flags->components": "per-clause flags, joined up",
          "jsm_gap_pattern": "JSM gap patterns", "mmd_thin_region": "MMD thin regions"}
CLAUSE = {"coverage_holes": "coverage holes (new)", "conformal": "conformal + BH (default)",
          "concept_weighted_bh": "concept-weighted BH", "1-max_sim": "nearest neighbour"}
KILLS = {"coverage_holes": "coverage holes", "search=balls": "circles instead of the merge tree",
         "null=permute": "shuffle null instead of fresh draws", "field=raw": "raw similarity instead of conformal",
         "graph=text only": "wording graph only", "graph=tree only": "section tree only",
         "kill: rewired graph": "KILL: graph rewired"}

_DATA: dict = {}


def _read() -> pl.DataFrame | None:
    if "d" not in _DATA:
        _DATA["d"] = pl.read_csv(CSV, infer_schema_length=None) if CSV.exists() else None
    return _DATA["d"]


def _fmt(v, pct):
    return f"{v:.0%}" if pct else f"{v:.2f}"


def hnum(metric, *rest, ci="yes", **kw) -> str:
    """One held-out number: [[hnum hole_hit coverage_holes nist topic T2]] (mean with 95% interval).

    Ablation names hold an "=", which the directive parser reads as a keyword, so
    [[hnum hole_found "null=permute" nist topic T2]] arrives as null="permute" and is put back."""
    if kw:
        rest = tuple(f"{k}={v}" for k, v in kw.items()) + rest
    method, dataset, setup, tier = rest
    d = _read()
    if d is None:
        return '<span class="num">n/a</span>'
    d = d.filter((pl.col("metric") == metric) & (pl.col("method") == method) & (pl.col("dataset") == dataset)
                 & (pl.col("setup") == setup) & (pl.col("tier") == tier))
    if d.height == 0:
        return '<span class="num">n/a</span>'
    pct = metric not in ("auc", "false_regions")
    v, lo, hi = d["value"][0], d["lo"][0], d["hi"][0]
    if ci == "no" or lo is None or lo != lo:
        return f'<span class="num">{_fmt(v, pct)}</span>'
    return f'<span class="num">{_fmt(v, pct)} [{_fmt(lo, pct)}, {_fmt(hi, pct)}]</span>'


# ----------------------------------------------------------------------------- pictures

# a small source graph: (x, y, state) with state ok = linked, gap = unlinked and strange,
# weak = unlinked and only a little strange, miss = unlinked but its match is there
NODES = {
    "a": (70, 70, "ok"), "b": (150, 50, "ok"), "c": (230, 75, "ok"), "d": (310, 55, "ok"),
    "e": (90, 150, "ok"), "f": (170, 130, "gap"), "g": (250, 150, "weak"), "h": (330, 135, "ok"),
    "i": (110, 230, "ok"), "j": (190, 210, "weak"), "k": (270, 230, "gap"), "l": (350, 215, "ok"),
    "m": (380, 290, "miss"), "n": (60, 300, "ok"), "o": (180, 300, "ok"), "p": (290, 305, "ok"),
}
EDGES = ["ab", "bc", "cd", "ae", "bf", "cg", "dh", "ef", "fg", "gh", "ei", "fj", "gk", "hl", "ij", "jk", "kl",
         "lm", "in", "jo", "kp", "no", "op", "pm"]
HOLE = {"f", "g", "j", "k"}
CLS = {"ok": "ok", "gap": "gap", "weak": "part", "miss": "part"}


def _graph(x0=0, ring=True, shore=True):
    b = ""
    for u, v in EDGES:
        (x1, y1, _), (x2, y2, _) = NODES[u], NODES[v]
        b += ln(x0 + x1, y1, x0 + x2, y2, "lnm")
    if ring:
        b += (f'<path d="M{x0 + 150},{115} L{x0 + 270},{128} L{x0 + 292},{250} L{x0 + 172},{232} Z" '
              f'style="fill:{AMBER};fill-opacity:.12;stroke:{AMBER};stroke-width:2;stroke-dasharray:7 4"/>')
    ringset = {u for e in EDGES for u, v in ((e[0], e[1]), (e[1], e[0])) if v in HOLE and u not in HOLE} if ring else set()
    for k, (x, y, s) in NODES.items():
        cls = CLS[s]
        r = 13 if k in ringset else 11
        sw = ' style="stroke-width:3.2"' if k in ringset else ""
        b += f'<circle cx="{x0 + x}" cy="{y}" r="{r}" class="{cls}"{sw}/>'
    return b, ringset


def map_pic():
    b = tx(10, 18, "Uncovered clauses that sit together are a missing topic. The covered clauses around them say where it belongs.", "tl")
    g, _ = _graph(20)
    b += g
    b += tx(230, 340, "source rulebook (clauses linked to their neighbours)", "sm mut", "middle")
    # targets on the right
    tg = [("A.1", 70), ("A.2", 110), ("B.1", 160), ("B.2", 200), ("B.3", 240), ("C.1", 290)]
    for lab, y in tg:
        cls = "hl" if lab in ("B.1", "B.2", "B.3") else "nb"
        b += box(640, y - 13, 70, 26, cls, 4) + tx(675, y + 4, lab, "sm", "middle")
    for k, ty in (("h", 160), ("l", 200), ("p", 240)):
        x, y, _ = NODES[k]
        b += f'<path d="M{20 + x + 13},{y} C{520},{y} {560},{ty} {638},{ty}" style="fill:none;stroke:{GREEN};stroke-width:1.6"/>'
    b += tx(675, 40, "target rulebook", "th", "middle")
    b += tx(740, 205, "the shore:", "sm") + tx(740, 219, "where the missing", "sm") + tx(740, 233, "topic would sit", "sm")
    b += tx(250, 186, "the hole", "sm", "middle")
    b += tx(420, 62, "the ring (thick):", "sm") + tx(420, 75, "covered clauses", "sm") + tx(420, 88, "next to the hole", "sm")
    b += ln(416, 80, 352, 132, "lnm", True)
    lg = [("ok", "linked"), ("gap", "unlinked, far off"), ("part", "unlinked, a bit off")]
    for i, (c, t) in enumerate(lg):
        b += f'<circle cx="{745}" cy="{75 + 20 * i}" r="6" class="{c}"/>' + tx(757, 79 + 20 * i, t, "sm")
    return fig(svg(880, 350, b, "A coverage hole with its ring and shore"),
               "Each clause gets a number for how badly it is covered, measured against the pair's own linked clauses. "
               "A hole is a connected patch of poorly covered clauses on the source graph (wording neighbours plus section "
               "siblings). The covered clauses that touch it are its <b>ring</b>; the targets those clauses are linked to are "
               "its <b>shore</b>, the part of the other rulebook where the missing topic would most likely go. The lone "
               "amber clause at the bottom right is a single miss, not a hole.")


def _bar(x, y, h, cls):
    return box(x, y - h, 26, h, cls, 2)


def pool_pic():
    b = tx(10, 18, "Five mild doubts in one place add up. One mild doubt on its own does not.", "tl")
    base, thr = 200, 120
    # left: one clause
    b += tx(110, 48, "one clause, p = 0.15", "th", "middle")
    b += _bar(97, base, 30, "part")
    b += ln(30, thr, 200, thr, "lgap") + tx(30, thr - 6, "bar a single clause must clear", "sm")
    b += tx(110, base + 18, "not flagged", "sm", "middle")
    # right: five neighbours pooled
    b += tx(470, 48, "five neighbours, p = 0.15 each", "th", "middle")
    for i in range(5):
        b += _bar(390 + 34 * i, base, 30, "part")
    b += ln(330, thr, 610, thr, "lgap")
    b += tx(470, base + 18, "none flagged on its own", "sm", "middle")
    # pooled column
    b += f'<path d="M{560},{base - 30} C{600},{base - 30} {620},{100} {660},{100}" style="fill:none;stroke:{INK};stroke-width:1.4" marker-end="url(#ah)"/>'
    b += _bar(670, base, 150, "gap") + tx(683, base + 18, "pooled", "sm", "middle")
    b += tx(712, 74, "as one region:", "sm") + tx(712, 88, "p about 0.05,", "sm") + tx(712, 102, "then paid for", "sm") + tx(712, 116, "the search", "sm")
    return fig(svg(880, 230, b, "Pooling evidence across a region"),
               "Each clause's doubt is turned into a score (−log p). A region's score is the chance that that many "
               "unremarkable clauses would add up to this much (Fisher's method, exact). The region search is then paid "
               "for: its p-value is ranked against the best region in many simulated rulebooks with no hole in them.")


def layers_pic():
    b = tx(10, 18, "Two answers, each with its own error rate. The region never changes a clause's verdict.", "tl")
    b += box(20, 40, 400, 170, "nb", 6) + tx(220, 62, "clause layer (unchanged)", "th", "middle")
    rows = [("Art. 11(2)", "likely gap", "gap"), ("Art. 12(1)", "no call", "nb"), ("Art. 12(3)", "no call", "nb"),
            ("Art. 30(4)", "likely gap", "gap")]
    for i, (a, v, c) in enumerate(rows):
        y = 86 + 30 * i
        b += tx(40, y + 4, a, "sm") + box(170, y - 11, 110, 22, c, 4) + tx(225, y + 4, v, "sm", "middle")
    b += tx(300, 196, "per-clause test + BH", "sm mut")
    b += box(460, 40, 400, 170, "nb", 6) + tx(660, 62, "region layer (new)", "th", "middle")
    b += box(480, 80, 360, 70, "part", 6)
    b += tx(495, 100, "Hole: Art. 11(2), 12(1), 12(3)", "sm") + tx(495, 118, "q = 0.03, ring: Art. 10(1), 13", "sm")
    b += tx(495, 136, "shore: CFTC § 23.152(b)", "sm")
    b += tx(480, 180, "a place to look: some members may be", "sm mut") + tx(480, 196, "missing links, not gaps", "sm mut")
    return fig(svg(880, 225, b, "Clause verdicts and holes side by side"),
               "(Made-up ids, for illustration.) Our first version raised every member of a hole by the hole's evidence. On practice pairs that pushed "
               "single gaps down the list behind look-alike members, so the two layers are now kept apart: clause verdicts "
               "keep their false-discovery control, and holes are reported beside them with their own q-value.")


FIGURES = {"holes-map": map_pic, "holes-pool": pool_pic, "holes-layers": layers_pic}


# ----------------------------------------------------------------------------- charts


def _empty():
    return alt.Chart(pl.DataFrame({"x": [0]})).mark_text(text="run python -m eval.suite.holes to fill this chart").properties(width=400, height=60)


def _dots(d, names, xtitle, title, domain=(0, 1), fmt="%", width=200, height=95, rows="tier"):
    d = d.filter(pl.col("method").is_in(list(names))).with_columns(
        pl.col("method").replace(names).alias("name"), pl.col("dataset").replace(DATASET).alias("corpus pair"),
        pl.col("tier").replace(TIER).alias("check"), (pl.col("method") == "coverage_holes").alias("ours"))
    shown = [n for n in names.values() if n in set(d["name"])]
    enc = dict(y=alt.Y("name:N", sort=shown, title=None, axis=alt.Axis(labelLimit=240)),
               color=alt.Color("ours:N", scale=alt.Scale(domain=[False, True], range=[MUTED, AMBER]), legend=None))
    base = alt.Chart(d)
    c = (base.mark_rule(strokeWidth=2.2).encode(x=alt.X("lo:Q", title=xtitle, scale=alt.Scale(domain=list(domain)),
                                                         axis=alt.Axis(format=fmt)), x2="hi:Q", **enc)
         + base.mark_point(filled=True, size=70, opacity=1).encode(
             x="value:Q", tooltip=["name", "corpus pair", "check", alt.Tooltip("value:Q", format=".2f"),
                                   alt.Tooltip("lo:Q", format=".2f"), alt.Tooltip("hi:Q", format=".2f"), "n"], **enc))
    checks = [t for t in TIER.values() if t in set(d["check"])]
    return c.properties(width=width, height=height).facet(
        row=alt.Row("check:N", sort=checks, title=None,
                    header=alt.Header(labelAngle=0, labelAlign="left", labelAnchor="start", labelOrient="top")),
        column=alt.Column("corpus pair:N", title=None, sort=[v for v in DATASET.values() if v in set(d["corpus pair"])]),
        spacing=10).properties(title=title)


def found_chart():
    d = _read()
    if d is None:
        return _empty()
    d = d.filter((pl.col("setup") == "topic") & (pl.col("metric") == "hole_found"))
    return _dots(d, REGION, "topic named (share of cases)",
                 "Naming the missing topic, held-out seeds (dots: share of 10 cases, bars: 95% interval)")


def members_chart():
    d = _read()
    if d is None:
        return _empty()
    d = d.filter(pl.col("setup") == "topic")
    ours = d.filter((pl.col("method") == "coverage_holes") & pl.col("metric").is_in(["recall", "member_recall"]))
    ours = ours.with_columns(pl.when(pl.col("metric") == "recall").then(pl.lit("coverage_holes_clause"))
                             .otherwise(pl.lit("coverage_holes")).alias("method"))
    base = d.filter((pl.col("method") == "conformal") & (pl.col("metric") == "recall"))
    names = {"coverage_holes": "inside a hole (new)", "conformal": "flagged one by one (default)"}
    return _dots(pl.concat([ours.filter(pl.col("method") == "coverage_holes"), base]), names,
                 "topic clauses caught", "How much of the missing topic each layer catches")


def lone_chart():
    d = _read()
    if d is None:
        return _empty()
    d = d.filter((pl.col("setup") == "scattered") & (pl.col("metric") == "auc"))
    return _dots(d, CLAUSE, "AUC (0.5 = chance)",
                 "Lone gaps: the clause layer matches today's methods, it does not beat them", fmt=".1f")


def kill_chart():
    d = _read()
    if d is None:
        return _empty()
    d = d.filter((pl.col("setup") == "topic") & (pl.col("metric") == "hole_found") & pl.col("tier").is_in(["T0", "T2"])
                 & (pl.col("dataset") == "nist"))
    return _dots(d, KILLS, "topic named (share of cases)", "Take a piece away and see what goes (NIST)",
                 height=150)


CHARTS = {"holes-found": found_chart, "holes-members": members_chart, "holes-lone": lone_chart, "holes-kill": kill_chart}
