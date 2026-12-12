"""Build the lblkit docs site into site/ (or --out).

    python docs/build.py                 # then: python -m http.server -d site 8000

Two kinds of page:

  written pages      docs/content/*.md (Home, Where it fits, Applications, How we test) and
                     docs/content/techniques/*.md (one deep dive per technique). Plain Markdown
                     with a small front matter block and [[directives]] for pictures, charts,
                     refreshers and live numbers. Edit these to change the words.
  generated pages    scoreboard.html (eval/suite/results/results.csv) and methods/<name>.html
                     (one per registered plug-in, with its score card from eval/scores/).

Directives (each on its own line, or inline for [[num]]):

  [[fig NAME]]            an SVG figure from figures.FIGURES or visuals.py (problem, fca, jsm, rough,
                          deadend, try-it, natlog, venn, ncd)
  [[chart NAME]]          an Altair chart from figures.CHARTS
  [[ref NAME]]            a refresher box from docs/content/refreshers.md (or visuals.REF_*)
  [[evidence component=verify metric=auc methods=a,b datasets=x,y title="..."]]
                          eval results for one component: tiers on x, 95% intervals, gate, chance
  [[num component dataset tier method metric]]
                          one eval number with its interval, e.g. 0.75 [0.71, 0.79]
  [[jnum component metric method scenario acc=hard decoys=40]]
                          one number from the judges eval (eval/suite/results/judges.csv)
  [[onum check metric method dataset tier]]
                          one number from the OT eval (eval/suite/results/ot.csv)
  [[card METHOD]]         the score-card chart of a registered method
  [[picture METHOD]]      the live picture of a registered method on the toy example
  [[passmap]] [[methods-grid]] [[techniques-grid]] [[ticker]]

Charts are Altair specs rendered in the browser with vega-embed. Theme: docs/assets/brief.css,
the research-lab scout theme, plus the figure classes in visuals.STYLE.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shlex
import shutil
import sys
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DOCS))

from lblkit import __version__, load_corpus, load_mapping  # noqa: E402
from lblkit.methods import KINDS, Method, methods  # noqa: E402

import figures  # noqa: E402
import judges_figs  # noqa: E402
import ot_figs  # noqa: E402
import visuals  # noqa: E402

CONTENT = DOCS / "content"
REPO = "https://github.com/jgridifier/lblkit"
INK, AMBER, TEAL, GREEN, RED, BLUE, MUTED = "#1c150d", "#e8902e", "#1f9e8e", "#54b441", "#df5236", "#3a6ea5", "#9b8a6f"
FONTS = ("https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400..800"
         "&family=Newsreader:ital,opsz,wght@0,6..72,400..600;1,6..72,400..500&family=JetBrains+Mono:wght@400;500;700&display=swap")
VEGA = ('<script src="https://cdn.jsdelivr.net/npm/vega@6"></script>'
        '<script src="https://cdn.jsdelivr.net/npm/vega-lite@6"></script>'
        '<script src="https://cdn.jsdelivr.net/npm/vega-embed@7"></script>')
TIERS = {"T0": "base", "T1": "surface noise", "T2": "wording", "T3": "structure", "T4": "adversarial", "T5": "held out"}
HEADLINE = {"retrieve": "hit@3", "verify": "auc", "uncovered": "auc", "conflict": "balanced_acc",
            "direction": "accuracy", "redline": "recall", "recovery": "recall", "split": "id_stability"}
DEFAULT_ROWS = {"retrieve": "tfidf_word", "verify": "lblkit_weak+context", "uncovered": "lblkit_conformal",
                "conflict": "lblkit_natlog", "direction": "lblkit_natlog", "redline": "lblkit_redline",
                "recovery": "lblkit_recovery", "split": "lblkit_split"}
MANIFEST = {
    "name": "lblkit docs", "short_name": "lblkit", "start_url": "./index.html", "scope": "./",
    "display": "standalone", "background_color": "#f2e8d5", "theme_color": "#f2e8d5",
    "description": "Line-by-line checks for one document mapped onto another: the techniques, the evidence and the scoreboard.",
    "icons": [
        {"src": "assets/icons/icon-192.png", "sizes": "192x192", "type": "image/png"},
        {"src": "assets/icons/icon-512.png", "sizes": "512x512", "type": "image/png"},
        {"src": "assets/icons/icon-512-maskable.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"},
        {"src": "assets/icons/icon.svg", "sizes": "any", "type": "image/svg+xml"},
    ],
}
KIND_COLOR = {"similarity": "teal", "calibrator": "green", "link_scorer": "red", "other": "blue"}
DATASETS = {
    "nist": "NIST 800-171 → 800-53 (official links)",
    "cftc_units": "EU → US margin, articles (paraphrased)",
    "cftc_clause": "EU → US margin, clauses (paraphrased)",
    "cfpb_1005_pairs": "Reg E paragraph pairs",
    "cfpb_1002_pairs": "Reg B pairs (held out)",
    "cfpb_1005 (2018-01305.xml)": "Reg E, planted edits",
    "cfpb_1005": "Reg E, real amendments",
    "cfpb_1002 (2017-20417_20220101.xml)": "Reg B (held out)",
    "invented EU plan v1 -> v2": "invented plan pair",
}
METHOD_NAMES = {
    "lblkit_weak": "weak score, text only", "lblkit_weak+context": "weak score + mapping context (default)",
    "lblkit_weak[char]": "weak score, char n-grams", "lblkit_weak[char]+context": "char n-grams + context",
    "context:colink": "context alone: co-links", "context:ppr": "context alone: random walk",
    "natlog_mismatch": "natural-logic mismatch", "round_trip_rank": "round-trip rank", "random": "random guess",
    "1-sim:tfidf_word": "1 − similarity", "1-max_sim:tfidf_word": "1 − best similarity",
    "lblkit_conformal": "conformal p-value (default)", "lblkit_natlog": "natural logic (default)",
    "lblkit_redline": "lblkit redline", "keyword_regex": "keyword regex", "length_ratio": "length ratio",
    "difflib_paragraphs": "paragraph diff", "difflib_sentences": "sentence diff", "lblkit_recovery": "lblkit recovery",
    "lblkit_split": "lblkit split", "tfidf_word": "TF-IDF words (default)", "tfidf_char": "TF-IDF char 4-grams",
    "bm25": "BM25", "ncd": "compression distance", "tfidf_word+conflict_filter": "TF-IDF + conflict filter",
}

STYLE = """<style>
nav a.brand{display:inline-flex;align-items:center;gap:.4em;font-weight:800}
nav a.brand img{display:inline-block;vertical-align:middle}
.chart{width:100%;margin:1rem 0 .4rem;overflow-x:auto}.chart .vega-embed{width:100%}
.mgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:1.3rem;margin:1rem 0}
.mgrid .card{margin:0}.mgrid .card h3{margin:.2rem 0 .4rem;font-size:1.25rem}.mgrid .card p{font-size:.98rem;margin:.3rem 0}
.kicker{font-family:var(--f-mono);font-size:.72rem;letter-spacing:.12em;text-transform:uppercase;color:var(--muted)}
.limits li{margin:.45rem 0}.sig{font-family:var(--f-mono);font-size:.86rem;background:var(--code-bg);padding:.6rem .8rem;border-left:3px solid var(--amber);white-space:pre-wrap}
.passmap td{text-align:center;font-family:var(--f-mono);font-size:.85rem}.pass{background:#d8efcf!important}.fail{background:#f6d3c9!important}.na{color:var(--muted-dim)}
.findings td{font-size:.86rem}.findings td:nth-child(3){font-family:var(--f-mono)}
.prose>ul>li,.prose>ol>li{margin:.35rem 0}
.num{font-family:var(--f-mono);font-size:.9em;white-space:nowrap;background:#fbf0dc;padding:0 .25em;border-radius:2px}
.status{display:inline-block;font-family:var(--f-mono);font-size:.68rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;padding:.15rem .45rem;border:2px solid var(--ink);margin-right:.3rem}
.status.tested{background:#d8efcf}.status.partial{background:#fbe5c8}.status.untested{background:#f6d3c9}
.answers{font-size:1.12rem;border-left:6px solid var(--teal);padding:.3rem .9rem;margin:.6rem 0 1.2rem;background:var(--card)}
.pager{display:flex;justify-content:space-between;gap:1rem;margin-top:2.4rem;font-family:var(--f-mono);font-size:.85rem}
details.math{background:var(--card);color:var(--ink);border:2px solid var(--ink);border-left:8px solid var(--teal);box-shadow:none}
details.math summary{color:var(--teal)}details.math p,details.math li{color:var(--ink)}details.math code{background:var(--code-bg);color:var(--ink)}
.refresh p,.refresh li{color:var(--ink)}
</style>"""


# ----------------------------------------------------------------------------- page shell

NAV = [("index.html", "Home"), ("workflow.html", "Where it fits"), ("applications.html", "Applications"),
       ("techniques/index.html", "Techniques"), ("testing.html", "How we test"), ("scoreboard.html", "Scoreboard"),
       ("methods/index.html", "Plug-ins")]


def page(title: str, body: str, depth: int = 0, desc: str = "") -> str:
    up = "../" * depth
    nav = (f'<nav><a class="brand" href="{up}index.html"><img src="{up}assets/icons/favicon.svg" alt="" width="22" height="22">lblkit</a>'
           + "".join(f'<a href="{up}{h}">{t}</a>' for h, t in NAV) + f'<a href="{REPO}">GitHub</a></nav>')
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)} · lblkit</title>
<meta name="description" content="{html.escape(desc or title)}">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="{FONTS}">
<link rel="stylesheet" href="{up}assets/brief.css">
<link rel="icon" href="{up}assets/icons/favicon.svg" type="image/svg+xml">
<link rel="icon" href="{up}assets/icons/favicon-32.png" sizes="32x32" type="image/png">
<link rel="apple-touch-icon" href="{up}assets/icons/apple-touch-icon.png">
<link rel="manifest" href="{up}manifest.webmanifest">
<meta name="theme-color" content="#f2e8d5">
<meta name="apple-mobile-web-app-title" content="lblkit">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
{visuals.STYLE}{STYLE}{VEGA}
</head><body><main>
{body.replace("%%NAV%%", nav).replace("%%UP%%", up)}
<footer><p class="meta">lblkit {__version__} · MIT licence · pages built by docs/build.py; numbers and live examples
are computed from the code and the eval results at build time · <a href="{REPO}">source</a> ·
<a href="{REPO}/tree/main/docs/content">edit these pages</a></p></footer>
</main></body></html>
"""


_N = [0]


def chart(c) -> str:
    _N[0] += 1
    cid = f"c{_N[0]}"
    spec = c.to_dict() if hasattr(c, "to_dict") else c
    return (f'<div class="chart" id="{cid}"></div><script>vegaEmbed("#{cid}",{json.dumps(spec)},'
            f'{{actions:false,renderer:"svg"}}).catch(console.error)</script>')


def theme():
    return {"config": {
        "background": None, "view": {"stroke": None},
        "font": "JetBrains Mono, monospace",
        "axis": {"labelColor": INK, "titleColor": INK, "gridColor": "#e4d6b8", "domainColor": INK,
                 "labelFontSize": 11, "titleFontSize": 11, "titleFontWeight": 500},
        "legend": {"labelColor": INK, "titleColor": INK, "labelFontSize": 11, "titleFontSize": 11, "orient": "bottom",
                   "labelLimit": 320},
        "header": {"labelColor": INK, "titleColor": INK, "labelFontSize": 12, "labelFontWeight": 600, "labelLimit": 340},
        "title": {"color": INK, "font": "Bricolage Grotesque, sans-serif", "fontSize": 15, "anchor": "start"},
    }}


if hasattr(alt, "theme") and hasattr(alt.theme, "register"):
    alt.theme.register("brief", enable=True)(theme)
else:  # altair 5
    alt.themes.register("brief", theme)
    alt.themes.enable("brief")


def esc(s: str) -> str:
    return html.escape(s or "")


def md(text: str) -> str:
    import markdown
    return markdown.markdown(text, extensions=["tables", "fenced_code", "md_in_html"])


# ----------------------------------------------------------------------------- data


def load_cards() -> dict[str, dict]:
    out = {}
    for p in sorted((ROOT / "eval" / "scores").glob("*.json")):
        c = json.loads(p.read_text())
        out[c["method"]] = c
    return out


_BOARD: list = []


def board() -> pl.DataFrame | None:
    if not _BOARD:
        p = ROOT / "eval" / "suite" / "results" / "results.csv"
        _BOARD.append(pl.read_csv(p, infer_schema_length=10000) if p.exists() else None)
    return _BOARD[0]


def toy():
    src = load_corpus(ROOT / "examples" / "toy" / "eu.md")
    tgt = load_corpus(ROOT / "examples" / "toy" / "us.md")
    mp = load_mapping(ROOT / "examples" / "toy" / "mapping.csv")
    return src, tgt, mp


def short_id(cid: str) -> str:
    return cid.split(":", 1)[-1].replace("Article ", "Art. ")


def front_matter(text: str) -> tuple[dict, str]:
    meta = {}
    m = re.match(r"^---\n(.*?)\n---\n", text, flags=re.S)
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        text = text[m.end():]
    return meta, text


def load_refreshers() -> dict[str, str]:
    out = {"lattice": visuals.REF_LATTICE, "jaccard": visuals.REF_JACCARD, "deadend": visuals.REF_TEST,
           "rough": visuals.REF_ROUGH, "sets": visuals.REF_SETS, "calibration": visuals.REF_CAL}
    p = CONTENT / "refreshers.md"
    if p.exists():
        for block in re.split(r"^## ", p.read_text(), flags=re.M)[1:]:
            head, _, body = block.partition("\n")
            key, _, title = head.partition(":")
            out[key.strip()] = visuals.refresher(title.strip(), md(body.strip()))
    return out

# ----------------------------------------------------------------------------- pictures


def picture_similarity(m: Method) -> str:
    src, tgt, mp = toy()
    S = np.asarray(m.fn(src["text"].to_list(), tgt["text"].to_list()), float)
    linked = set(zip(mp["source_id"], mp["target_id"]))
    rows = []
    for i, s in enumerate(src["clause_id"]):
        best = int(np.argmax(S[i]))
        for j, t in enumerate(tgt["clause_id"]):
            rows.append({"EU clause": short_id(s), "US clause": short_id(t), "similarity": float(S[i, j]),
                         "linked": (s, t) in linked, "best": j == best,
                         "eu_text": src["text"][i][:110], "us_text": tgt["text"][j][:110]})
    d = pl.DataFrame(rows)
    order_s = [short_id(x) for x in src["clause_id"]]
    order_t = [short_id(x) for x in tgt["clause_id"]]
    base = alt.Chart(d).encode(
        x=alt.X("US clause:N", sort=order_t, axis=alt.Axis(labelAngle=-35)),
        y=alt.Y("EU clause:N", sort=order_s))
    heat = base.mark_rect().encode(
        color=alt.Color("similarity:Q", scale=alt.Scale(scheme="oranges"), legend=alt.Legend(title="similarity")),
        tooltip=["EU clause", "US clause", alt.Tooltip("similarity:Q", format=".2f"), "eu_text", "us_text"])
    box = base.transform_filter("datum.linked").mark_rect(fill=None, stroke=INK, strokeWidth=2.5)
    dot = base.transform_filter("datum.best").mark_point(shape="circle", size=55, filled=True, color=TEAL)
    c = (heat + box + dot).properties(width="container", height=300,
                                     title=f"{m.name} on the toy EU and US margin clauses")
    return (chart(c) + '<p class="meta">Darker = more alike. Black boxes are the links in the toy mapping; '
            'the teal dot is the target this method would pick first for each EU clause. '
            'A box without a dot is a link the method would not have proposed.</p>')


def picture_calibrator(m: Method) -> str:
    rng = np.random.default_rng(7)
    x = rng.beta(2, 2, 400)
    y = (rng.random(400) < 1 / (1 + np.exp(-(x - 0.62) * 9))).astype(int)  # raw score is optimistic
    grid = np.linspace(0.02, 0.98, 49)
    obj = m.fn().fit(x[:200], y[:200])
    if hasattr(obj, "adapt"):  # label-free calibrators learn from decoys: draws from the wrong links' score law
        cand = rng.beta(2, 2, 6000)
        decoys = cand[rng.random(6000) < 1 / (1 + np.exp(-(cand - 0.62) * 9))]
        obj.adapt(x, decoys)
    p, lo, hi = (np.asarray(v, float) for v in obj.predict(grid))
    d = pl.DataFrame({"raw score": grid, "probability wrong": p, "lo": lo, "hi": hi})
    bins = (pl.DataFrame({"x": x[200:], "y": y[200:]})
            .with_columns((pl.col("x") * 10).floor().alias("b"))
            .group_by("b").agg(pl.col("x").mean().alias("raw score"), pl.col("y").mean().alias("observed share wrong"),
                               pl.len().alias("n")))
    band = alt.Chart(d).mark_area(opacity=.3).encode(color=alt.value(GREEN),
        x=alt.X("raw score:Q", title="raw weak-link score"), y=alt.Y("lo:Q", title="probability the link is wrong"), y2="hi:Q")
    line = alt.Chart(d).mark_line(color=GREEN, strokeWidth=2.5).encode(x="raw score:Q", y="probability wrong:Q")
    diag = alt.Chart(pl.DataFrame({"a": [0, 1], "b": [0, 1]})).mark_line(strokeDash=[4, 4], color=MUTED).encode(
        x=alt.X("a:Q", title="raw weak-link score"), y="b:Q")
    obs = alt.Chart(bins).mark_point(filled=True, color=INK, size=60).encode(
        x="raw score:Q", y="observed share wrong:Q", tooltip=["raw score:Q", "observed share wrong:Q", "n:Q"])
    c = (band + diag + line + obs).properties(width="container", height=300,
                                              title=f"{m.name}: raw score in, probability out")
    return (chart(c) + '<p class="meta">Synthetic links whose raw score overstates the risk. Dashed line: taking the raw '
            'score at face value. Green: what the calibrator says after seeing 200 labelled links '
            '(or, for a calibrator that learns from decoys, the 400 links and decoy links instead of labels), with its interval. '
            'Black dots: what actually happened on 200 fresh links. Good calibration puts the green line through the dots.</p>')


def picture_generic(m: Method) -> str:
    return '<p class="meta">No live picture for this kind yet; see the walkthrough below.</p>'


PICTURES = {"similarity": picture_similarity, "calibrator": picture_calibrator}


# ----------------------------------------------------------------------------- score charts


def score_chart(card: dict) -> str:
    d = pl.DataFrame(card["rows"])
    if d.height == 0:
        return "<p>No rows in the score card.</p>"
    name = card["method"]
    if (d["component"] == "ot_gaps").all():
        return ot_score_chart(card, d)
    d = d.with_columns(
        pl.when(pl.col("is_method")).then(pl.lit("this method"))
        .when(pl.col("method").is_in(["random", "raw weak score"])).then(pl.lit("chance / raw"))
        .otherwise(pl.lit("lblkit default")).alias("who"),
        pl.col("tier").replace(TIERS).alias("tier name"),
        pl.col("dataset").replace(DATASETS))
    out = []
    if (d["component"] == "judges").all():
        return judges_score_chart(card, d)
    colors = alt.Scale(domain=["this method", "lblkit default", "chance / raw"], range=[AMBER, TEAL, MUTED])
    if card["kind"] == "calibrator":
        e = d.filter(pl.col("metric") == "ece").with_columns(
            pl.when(pl.col("variant").str.contains("cross-corpus")).then(pl.lit("fitted on another corpus pair"))
            .when(pl.col("variant").str.contains("in-domain")).then(pl.lit("fitted on the same corpus pair"))
            .otherwise(pl.lit("no calibration")).alias("fit"))
        base = alt.Chart(e).encode(
            y=alt.Y("fit:N", title=None, axis=alt.Axis(labelLimit=260, grid=False), sort=["no calibration", "fitted on the same corpus pair", "fitted on another corpus pair"]),
            color=alt.Color("method:N", title="method"), yOffset="method:N")
        c = (base.mark_rule(strokeWidth=2).encode(x=alt.X("lo:Q", title="expected calibration error (lower is better)"), x2="hi:Q")
             + base.mark_point(filled=True, size=80).encode(x="value:Q", tooltip=["method", "variant", alt.Tooltip("value:Q", format=".3f")])
             + alt.Chart(pl.DataFrame({"x": [0.10]})).mark_rule(strokeDash=[5, 4], color=RED).encode(x="x:Q"))
        c = c.properties(width="container", height=110).facet(row=alt.Row("dataset:N", title="scored on"))
        out.append(chart(c))
        out.append('<p class="meta">Each row is a corpus pair the probabilities were scored on. The red dashed line '
                   'is the 0.10 gate. "Another corpus pair" is the test that matters for using one calibration everywhere.</p>')
        return "\n".join(out)
    for comp, metric in (("retrieve", "hit@3"), ("verify", "auc")):
        sub = d.filter((pl.col("component") == comp) & (pl.col("metric") == metric))
        if comp == "verify" and card["kind"] == "similarity":
            sub = sub.filter(pl.col("method").is_in([f"1-sim:{name}", "1-sim:tfidf_word", "random"]))
        if sub.height == 0:
            continue
        sub = sub.group_by("dataset", "tier", "tier name", "who").agg(pl.col("value", "lo", "hi").mean())
        base = alt.Chart(sub).encode(
            x=alt.X("tier name:N", sort=list(TIERS.values()), title=None, axis=alt.Axis(labelAngle=-30)),
            color=alt.Color("who:N", scale=colors, title=None), xOffset="who:N")
        c = (base.mark_rule(strokeWidth=2).encode(y=alt.Y("lo:Q", title=metric, scale=alt.Scale(domain=[0, 1])), y2="hi:Q")
             + base.mark_point(filled=True, size=70).encode(y="value:Q", tooltip=["who", "dataset", "tier", alt.Tooltip("value:Q", format=".3f")]))
        title = {"retrieve": "Finds the right target in its top 3", "verify": "Tells wrong links from right ones (AUC)"}[comp]
        c = c.properties(width=330, height=210).facet(column=alt.Column("dataset:N", title=None)).properties(title=title)
        out.append(chart(c))
    out.append('<p class="meta">Points are means over seeds with 95% bootstrap intervals. Tiers get harder left to right; '
               'see the <a href="../scoreboard.html#tiers">tier guide</a>.</p>')
    return "\n".join(out)




def judges_score_chart(card: dict, d: pl.DataFrame) -> str:
    """Score card of a judge plug-in: simulated judge panels (eval/suite/judges.py)."""
    fusion = card["method"] == "dependence_aware_fusion"
    metric = "accuracy" if fusion else "auc"
    e = d.filter(pl.col("metric") == metric).with_columns(pl.col("dataset").replace(judges_figs.SCEN).alias("panel"))
    order = ["hard judges, 40 decoys", "easy judges, 40 decoys", "hard judges, no decoys", "easy judges, no decoys"]
    who = alt.Color("method:N", title=None, legend=alt.Legend(orient="bottom")) if fusion else alt.value(AMBER)
    base = alt.Chart(e).encode(y=alt.Y("tier:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)), color=who,
                               yOffset=alt.YOffset("method:N") if fusion else alt.value(0))
    xt = "accuracy of the fused verdicts" if fusion else "AUC for ranking dependent pairs first (0.5 = chance)"
    c = (base.mark_rule(strokeWidth=2).encode(x=alt.X("lo:Q", title=xt, scale=alt.Scale(domain=[0.3 if fusion else 0, 1])), x2="hi:Q")
         + base.mark_point(filled=True, size=70, opacity=1).encode(x="value:Q", tooltip=["method", "panel", "tier", alt.Tooltip("value:Q", format=".3f"), "n"]))
    if not fusion:
        c = c + alt.Chart(pl.DataFrame({"x": [0.5]})).mark_rule(strokeDash=[5, 4], color=MUTED).encode(x="x:Q")
    c = c.properties(width="container", height=150 if fusion else 90).facet(
        row=alt.Row("panel:N", sort=judges_figs.SCEN_ORDER, title=None,
                    header=alt.Header(labelAngle=0, labelAlign="left", labelAnchor="start", labelOrient="top")), spacing=6)
    return (chart(c) + f'<p class="meta">Simulated judge panels, {card["seeds"]} test seeds, 95% bootstrap intervals. '
            'Details and the other tests on the <a href="../techniques/judges.html">judges page</a>.</p>')


def ot_score_chart(card: dict, d: pl.DataFrame) -> str:
    """Score card of an OT plug-in: gap ranking against nearest neighbour (eval/suite/ot.py)."""
    e = d.filter((pl.col("check") == "gap vs covered") & (pl.col("metric") == "auc"))
    e = e.with_columns(pl.struct("dataset", "tier").map_elements(
        lambda r: ot_figs.SETTING.get((r["dataset"], r["tier"]), f'{r["dataset"]} {r["tier"]}'), return_dtype=pl.String).alias("setting"),
        pl.when(pl.col("is_method")).then(pl.lit("this method")).otherwise(pl.lit("nearest neighbour")).alias("who"))
    base = alt.Chart(e).encode(y=alt.Y("setting:N", sort=ot_figs.SETTING_ORDER, title=None, axis=alt.Axis(labelLimit=280)),
                               color=alt.Color("who:N", scale=alt.Scale(domain=["this method", "nearest neighbour"], range=[AMBER, MUTED]),
                                               title=None, legend=alt.Legend(orient="bottom")),
                               yOffset=alt.YOffset("who:N"))
    c = (base.mark_rule(strokeWidth=2).encode(x=alt.X("lo:Q", title="AUC of the gap score (0.5 = chance)", scale=alt.Scale(domain=[0.4, 1])), x2="hi:Q")
         + base.mark_point(filled=True, size=70, opacity=1).encode(x="value:Q", tooltip=["who", "setting", alt.Tooltip("value:Q", format=".3f"), "n"]))
    return (chart(c.properties(width="container", height=300)) + f'<p class="meta">{card["seeds"]} test seeds, 95% bootstrap intervals. '
            'Details and the enhancements on the <a href="../techniques/ot.html">optimal transport page</a>.</p>')


# ----------------------------------------------------------------------------- eval evidence


def _gate(g) -> tuple[str, float] | None:
    if not g:
        return None
    m = re.match(r"\s*([<>]=?)\s*([\d.]+)", str(g))
    return (m.group(1), float(m.group(2))) if m else None


def _pick_variant(d: pl.DataFrame) -> pl.DataFrame:
    """Within each (dataset, tier), keep the canonical variant (shortest name) unless asked otherwise."""
    if d.height == 0:
        return d
    best = (d.with_columns(pl.col("variant").fill_null("").str.len_chars().alias("_l"))
            .group_by("dataset", "tier").agg(pl.col("variant").fill_null("").sort_by("_l").first().alias("_v")))
    return d.with_columns(pl.col("variant").fill_null("")).join(best, on=["dataset", "tier"]).filter(
        pl.col("variant") == pl.col("_v")).drop("_v")


def evidence(component: str, metric: str | None = None, methods: str = "", datasets: str = "", variants: str = "",
             tiers: str = "", title: str = "", check: str = "") -> str:
    b = board()
    if b is None:
        return "<p class='meta'>No eval results in this build.</p>"
    metric = metric or HEADLINE.get(component, "")
    d = b.filter((pl.col("component") == component) & (pl.col("metric") == metric))
    if check:
        d = d.filter(pl.col("check").str.contains(check, literal=True))
    if methods:
        keep = methods.split(",")
        d = d.filter(pl.col("method").is_in(keep))
    else:
        keep = sorted(set(d["method"]))
    if datasets:
        d = d.filter(pl.col("dataset").is_in(datasets.split(",")))
    if tiers:
        d = d.filter(pl.col("tier").is_in(tiers.split(",")))
    if variants == "all":
        d = d.with_columns(pl.col("variant").fill_null(""))
    elif variants:
        pats = variants.split("|")
        d = d.with_columns(pl.col("variant").fill_null("")).filter(
            pl.any_horizontal(*[pl.col("variant") == p for p in pats]))
    else:
        d = _pick_variant(d)
    if d.height == 0:
        return f"<p class='meta'>No eval rows for {esc(component)} / {esc(metric)}.</p>"
    multi = d.group_by("dataset", "tier").agg(pl.col("variant").n_unique().alias("k"))["k"].max() > 1
    one_tier = d["tier"].n_unique() == 1
    label = (pl.col("variant").fill_null("") if (multi and one_tier) else
             pl.col("tier") + " " + pl.col("tier").replace(TIERS) + (pl.lit(": ") + pl.col("variant").fill_null("") if multi else pl.lit("")))
    d = d.with_columns(
        label.alias("case"),
        pl.col("dataset").replace(DATASETS).alias("data"),
        pl.col("method").replace(METHOD_NAMES).alias("who"))
    g = d.group_by("data", "case", "tier", "who", "method").agg(pl.col("value", "lo", "hi", "chance").mean(), pl.col("gate").first(), pl.col("n").first())
    g = g.with_columns(pl.col("chance").mean().over("data", "case").alias("chance_case"))
    cases = g.sort("tier", "case")["case"].unique(maintain_order=True).to_list()
    order = [METHOD_NAMES.get(m, m) for m in keep if METHOD_NAMES.get(m, m) in set(g["who"])]
    palette = [TEAL, AMBER, BLUE, RED, GREEN, MUTED, INK, "#a36fbf"]
    gates = [x for x in (_gate(v) for v in g["gate"].to_list()) if x]
    g = g.with_columns(pl.lit(gates[0][1] if gates else None, dtype=pl.Float64).alias("gate_v"))
    vmax = max(1.0, float(g["hi"].fill_null(0).max() or 0), float(g["value"].max() or 0))
    xs = alt.Scale(domain=[0, vmax], nice=True)
    xax = alt.Axis(tickCount=5, format=".1f" if vmax <= 1 else "~s")
    y = alt.Y("case:N", sort=cases, title=None, axis=alt.Axis(labelLimit=420))
    base = alt.Chart().encode(
        y=y, color=alt.Color("who:N", sort=order, scale=alt.Scale(domain=order, range=palette[:len(order)]), title=None),
        yOffset=alt.YOffset("who:N", sort=order))
    layers = [base.mark_rule(strokeWidth=2.2).encode(x=alt.X("lo:Q", title=metric, scale=xs, axis=xax), x2="hi:Q"),
              base.mark_point(filled=True, size=55).encode(
                  x=alt.X("value:Q", scale=xs), tooltip=["data", "case", "who", alt.Tooltip("value:Q", format=".3f"),
                                        alt.Tooltip("lo:Q", format=".3f"), alt.Tooltip("hi:Q", format=".3f"), "n"])]
    if g["chance_case"].is_not_null().any():
        layers.append(alt.Chart().mark_tick(color=MUTED, thickness=3, size=16, opacity=.8).encode(
            x=alt.X("chance_case:Q", scale=xs), y=y, tooltip=[alt.Tooltip("chance_case:Q", title="chance", format=".3f")]))
    if gates:
        layers.append(alt.Chart().mark_rule(strokeDash=[5, 4], color=RED, strokeWidth=1.5).encode(x=alt.X("gate_v:Q", scale=xs)))
    ndata = g["data"].n_unique()
    h = max(70, 16 * len(cases) * max(1, min(len(order), 4)) // 2 + 20)
    if ndata > 1:
        c = alt.layer(*layers).properties(width=310, height=h).facet(column=alt.Column("data:N", title=None), data=g)
    else:
        c = alt.layer(*layers, data=g).properties(width="container", height=h)
    if title:
        c = c.properties(title=title)
    gate_txt = f" Red dashed line: the gate ({esc(str(gates[0][0]))} {gates[0][1]:g})." if gates else ""
    return (chart(c) + f'<p class="meta">Dots are means over seeds with 95% bootstrap intervals; grey ticks are chance.{gate_txt} '
            f'Metric: {esc(metric)}. Source: <a href="{REPO}/blob/main/eval/suite/results/results.csv">results.csv</a>.</p>')


def num(component, dataset, tier, method, metric, variant="", ci="yes") -> str:
    b = board()
    if b is None:
        return "n/a"
    d = b.filter((pl.col("component") == component) & (pl.col("dataset") == dataset) & (pl.col("tier") == tier)
                 & (pl.col("method") == method) & (pl.col("metric") == metric))
    if variant:
        d = d.filter(pl.col("variant").fill_null("").str.contains(variant, literal=True))
    else:
        d = _pick_variant(d)
    if d.height == 0:
        return '<span class="num">n/a</span>'
    v, lo, hi = (float(d[c].mean()) for c in ("value", "lo", "hi"))
    if ci == "no" or np.isnan(lo):
        return f'<span class="num">{v:.2f}</span>'
    return f'<span class="num">{v:.2f} [{lo:.2f}, {hi:.2f}]</span>'


# ----------------------------------------------------------------------------- directives

VISUAL_FIGS = {"problem": visuals.problem, "fca": visuals.fca_steps, "jsm": visuals.jsm_pic, "rough": visuals.rough_pic,
               "deadend": visuals.deadend_pic, "try-it": visuals.try_it, "natlog": visuals.natlog_pic,
               "venn": lambda: visuals.fig(visuals.venn_pic(), "Venn–Abers fits the calibration twice, once for each label the new link could have. The gap between the two answers is how much the evidence leaves open."),
               "ncd": visuals.ncd_pic}


class Renderer:
    def __init__(self, ms: list[Method], cards: dict, techniques: list[dict], depth: int):
        self.ms, self.cards, self.techniques, self.depth = ms, cards, techniques, depth
        self.refs = load_refreshers()

    def __call__(self, name: str, args: list[str], kw: dict) -> str:
        up = "../" * self.depth
        if name == "fig":
            f = figures.FIGURES.get(args[0]) or VISUAL_FIGS.get(args[0]) or judges_figs.FIGURES.get(args[0]) or ot_figs.FIGURES.get(args[0])
            return f() if f else f"<p>[missing figure {esc(args[0])}]</p>"
        if name == "chart":
            return chart({**figures.CHARTS, **judges_figs.CHARTS, **ot_figs.CHARTS}[args[0]]())
        if name == "ref":
            return self.refs.get(args[0], f"<p>[missing refresher {esc(args[0])}]</p>")
        if name == "evidence":
            return evidence(**kw)
        if name == "num":
            return num(*args, **kw)
        if name == "jnum":
            return judges_figs.jnum(*args, **kw)
        if name == "onum":
            return ot_figs.onum(*args, **kw)
        if name == "card":
            card = self.cards.get(args[0])
            return score_chart(card).replace('href="../scoreboard.html', f'href="{up}scoreboard.html') if card else "<p class='meta'>No score card yet.</p>"
        if name == "picture":
            m = next((m for m in self.ms if m.name == args[0]), None)
            return PICTURES.get(m.kind, picture_generic)(m) if m else ""
        if name == "passmap":
            return passmap()
        if name == "methods-grid":
            return methods_grid(self.ms, self.cards, up)
        if name == "techniques-grid":
            return techniques_grid(self.techniques, up)
        if name == "ticker":
            return ticker(self.ms, self.cards)
        if name == "link":
            m = args[0]
            return f'<a href="{up}methods/{m}.html"><code>{esc(m)}</code></a>'
        return f"[unknown directive {esc(name)}]"


DIRECTIVE = re.compile(r"\[\[([a-z][\w-]*)((?:\s+[^\]]*)?)\]\]")


def render_md(text: str, r: Renderer) -> str:
    store: list[str] = []

    def sub(m):
        name, rest = m.group(1), m.group(2).strip()
        parts = shlex.split(rest) if rest else []
        args = [p for p in parts if "=" not in p]
        kw = dict(p.split("=", 1) for p in parts if "=" in p)
        store.append(r(name, args, kw))
        return f"XXDIR{len(store) - 1}XX"

    out = md(DIRECTIVE.sub(sub, text))
    for i, h in enumerate(store):
        out = out.replace(f"<p>XXDIR{i}XX</p>", h).replace(f"XXDIR{i}XX", h)
    return out


# ----------------------------------------------------------------------------- generated blocks


def passmap() -> str:
    b = board()
    if b is None:
        return ""
    b = b.filter(pl.col("metric") == pl.col("component").replace(HEADLINE))
    prim = b.filter(pl.col("method") == pl.col("component").replace(DEFAULT_ROWS))
    pm = (prim.filter(pl.col("passed").is_not_null())
          .group_by("component", "tier").agg(pl.col("passed").cast(pl.Float64).mean().alias("share"), pl.len().alias("cells")))
    comps = [c for c in HEADLINE if c in set(b["component"])]
    tiers = sorted(set(b["tier"]))
    rows = ""
    for c in comps:
        cells = ""
        for t in tiers:
            r = pm.filter((pl.col("component") == c) & (pl.col("tier") == t))
            if r.height == 0:
                cells += '<td class="na">·</td>'
            else:
                s = r["share"][0]
                cells += f'<td class="{"pass" if s == 1 else "fail"}">{int(round(s * r["cells"][0]))}/{r["cells"][0]}</td>'
        rows += f"<tr><th>{c} <span class='meta'>({METHOD_NAMES.get(DEFAULT_ROWS[c], DEFAULT_ROWS[c])}, {HEADLINE[c]})</span></th>{cells}</tr>"
    return ('<div class="table-wrap"><table class="passmap"><tr><th>component</th>'
            + "".join(f"<th>{t}<br><span class='meta'>{TIERS.get(t, '')}</span></th>" for t in tiers)
            + f"</tr>{rows}</table></div><p class='meta'>Gated checks passing / gated checks, over datasets, for the method a "
              "user gets by default. A check passes only if the low end of its 95% interval clears the gate.</p>")


def methods_grid(ms, cards, up) -> str:
    def card_html(m):
        color = KIND_COLOR.get(m.kind, "blue")
        scored = "score card" if m.name in cards else "not scored yet"
        return (f'<article class="card {color}"><div class="kicker">{esc(m.kind)} · {esc(m.status)} · {scored}</div>'
                f'<h3><a href="{up}methods/{m.name}.html">{esc(m.name)}</a></h3><p>{esc(m.summary)}</p>'
                f'<p class="meta">{esc(m.reference)}</p></article>')
    out = ""
    for k in KINDS:
        sub = [m for m in ms if m.kind == k]
        if sub:
            out += f'<h3>{k.replace("_", " ")}</h3><div class="mgrid">{"".join(card_html(m) for m in sub)}</div>'
    return out


STATUS_WORDS = {"tested": "tested on the eval board", "partial": "partly tested", "untested": "not on the eval board yet"}


def techniques_grid(techniques, up) -> str:
    cards = ""
    for t in techniques:
        st = t.get("status", "untested")
        cards += (f'<article class="card {t.get("color", "teal")}"><div class="kicker">{esc(t.get("tool", ""))}</div>'
                  f'<h3><a href="{up}techniques/{t["slug"]}.html">{esc(t["title"])}</a></h3>'
                  f'<p>{esc(t.get("answers", ""))}</p><p><span class="status {st}">{STATUS_WORDS.get(st, st)}</span></p></article>')
    return f'<div class="mgrid">{cards}</div>'


def ticker(ms, cards) -> str:
    b = board()
    extra = ""
    if b is not None:
        prim = b.filter((pl.col("metric") == pl.col("component").replace(HEADLINE))
                        & (pl.col("method") == pl.col("component").replace(DEFAULT_ROWS)) & pl.col("passed").is_not_null())
        extra = (f'<span><b>●</b> Default methods pass {int(prim["passed"].sum())} of {prim.height} gated eval checks; '
                 'the rest are shown, not hidden.</span>')
    return (f'<div class="ticker"><span><b>●</b> version {__version__}, early release.</span>'
            f'<span><b>●</b> {len(ms)} plug-in methods, {len(cards)} with a score card.</span>{extra}</div>')


# ----------------------------------------------------------------------------- pages


def content_page(path: Path, r: Renderer, depth: int, pager: str = "") -> tuple[dict, str]:
    meta, text = front_matter(path.read_text())
    body_html = render_md(text, r)
    kicker = esc(meta.get("kicker", ""))
    answers = f'<p class="answers">{esc(meta["answers"])}</p>' if meta.get("answers") and depth else ""
    body = (f'<header class="mast"><div class="date">{kicker}</div><h1>{esc(meta.get("title", path.stem))}</h1>'
            f'<p class="dek">{esc(meta.get("dek", ""))}</p>%%NAV%%</header>{answers}<div class="prose">{body_html}</div>{pager}')
    return meta, page(meta.get("title", path.stem), body, depth=depth, desc=meta.get("dek", ""))


def method_page(m: Method, card: dict | None, techniques: list[dict]) -> str:
    pic = PICTURES.get(m.kind, picture_generic)(m)
    extra = DOCS / "methods" / f"{m.name}.md"
    walk = md(re.sub(r"^---.*?---\s*", "", extra.read_text(), flags=re.S)) if extra.exists() else ""
    used = [t for t in techniques if m.name in [x.strip() for x in t.get("plugins", "").split(",")]]
    used_html = ("<p>Used by: " + ", ".join(f'<a href="../techniques/{t["slug"]}.html">{esc(t["title"])}</a>' for t in used) + "</p>") if used else ""
    if card:
        when = card.get("when", "")[:10]
        score = (f"<p>Scored {when}, lblkit {card['lblkit_version']}, {card['seeds']} seed(s), datasets: "
                 f"{', '.join(card['datasets'])}. Card: <a href='{REPO}/blob/main/eval/scores/{m.name}.json'>"
                 f"eval/scores/{m.name}.json</a>.</p>" + score_chart(card))
    else:
        score = (f"<p>No score card yet. Run <code>python -m eval.suite.score {m.name} --seeds 3</code> "
                 f"and commit <code>eval/scores/{m.name}.json</code>.</p>")
    use = {
        "similarity": f"from lblkit.gaps import audit\nfrom lblkit.methods import get\n\nresult = audit(\"eu.pdf\", \"us.html\", \"mapping.csv\", similarity=get(\"{m.name}\").fn)",
        "calibrator": f"from lblkit.methods import get\n\ncal = get(\"{m.name}\").fn().fit(raw_scores, was_wrong)\np, lo, hi = cal.predict(new_scores)",
        "link_scorer": f"from lblkit.methods import get\n\nscores = get(\"{m.name}\").fn(src_clauses, tgt_clauses, mapping)",
    }.get(m.kind, f"from lblkit.methods import get\n\nfn = get(\"{m.name}\").fn")
    tags = "".join(f'<span class="tag">{esc(t)}</span> ' for t in (m.kind, m.status, *m.tags))
    body = f"""<header class="mast"><div class="date">plug-in · {esc(m.kind)} · {esc(m.status)}</div>
<h1>{esc(m.name)}</h1><p class="dek">{esc(m.summary)}</p>%%NAV%%</header>
<p>{tags}</p>{used_html}
<section class="tldr"><h2>The idea</h2><p>{esc(m.intuition) or esc(m.summary)}</p>
<p class="meta">Source: {esc(m.reference) or "in-house"}</p></section>
<h2>See it work</h2>{pic}
<h2>How it scores</h2>{score}
{"<h2>Walkthrough</h2>" + walk if walk else ""}
<h2>Use it</h2><pre><code>{esc(use)}</code></pre>
<p class="meta">Signature for this kind: {esc(KINDS[m.kind])}</p>"""
    return page(m.name, body, depth=1, desc=m.summary)


def methods_index(ms, cards) -> str:
    body = f"""<header class="mast"><div class="date">plug-ins</div><h1>Plug-in methods</h1>
<p class="dek">A plug-in is a swappable part inside a technique: a similarity, a calibrator or a link scorer. Each
has a page that runs it on the toy example and shows its eval score card next to the default and chance.</p>%%NAV%%</header>
<div class="prose"><p>Adding one is a single module in <code>lblkit/methods/</code> plus its score card. See
<a href="{REPO}/blob/main/MODULES.md">MODULES.md</a>.</p></div>
{methods_grid(ms, cards, "../")}"""
    return page("Plug-in methods", body, depth=1, desc="lblkit plug-in methods")


def scoreboard_page() -> str:
    b = board()
    if b is None:
        return page("Scoreboard", "<header class='mast'><h1>Scoreboard</h1>%%NAV%%</header><p>No eval results found.</p>", desc="eval")
    panels = ""
    for c in [c for c in HEADLINE if c in set(b["component"])]:
        panels += f'<h3 id="{c}">{c}</h3>' + evidence(c, HEADLINE[c], variants="all" if c == "verify" else "")
    tier_rows = "".join(f"<tr><td>{k}</td><td>{v}</td><td>{w}</td></tr>" for k, _, w, v in figures.TIER_STEPS)
    body = f"""<header class="mast"><div class="date">eval suite · the base tier is the yardstick</div><h1>Scoreboard</h1>
<p class="dek">Every component, every dataset, every tier, with the default method next to baselines and chance.
Gates sit above today's base tier in places on purpose, so the board shows what is not good enough yet.</p>%%NAV%%</header>
<div class="prose"><p>New here? <a href="testing.html">How we test</a> explains the tiers, the intervals and the gates in plain words.</p></div>
<h2>Pass map: default methods</h2>{passmap()}
<h2>Per component</h2>{panels}
<h2 id="tiers">Tiers</h2><div class="table-wrap"><table><tr><th>tier</th><th>why</th><th>what changes</th></tr>{tier_rows}</table></div>
<p>Full definitions: <a href="{REPO}/blob/main/eval/suite/README.md">eval/suite/README.md</a>.</p>"""
    return page("Scoreboard", body, desc="lblkit eval scoreboard")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "site"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "methods").mkdir(parents=True)
    (out / "techniques").mkdir()
    shutil.copytree(DOCS / "assets", out / "assets")
    ms = methods()
    cards = load_cards()
    tpaths = sorted((CONTENT / "techniques").glob("*.md"))
    techniques = []
    for p in tpaths:
        meta, _ = front_matter(p.read_text())
        techniques.append({**meta, "slug": p.stem, "title": meta.get("title", p.stem)})
    techniques.sort(key=lambda t: float(t.get("order", 99)))
    # written pages
    for p in sorted(CONTENT.glob("*.md")):
        if p.stem == "refreshers":
            continue
        _, html_ = content_page(p, Renderer(ms, cards, techniques, 0), 0)
        (out / f"{p.stem}.html").write_text(html_)
    _, html_ = content_page(CONTENT / "techniques" / "index.md", Renderer(ms, cards, techniques, 1), 1) if (CONTENT / "techniques" / "index.md").exists() else ({}, "")
    for i, t in enumerate(techniques):
        if t["slug"] == "index":
            continue
        prev_t = techniques[i - 1] if i > 0 and techniques[i - 1]["slug"] != "index" else None
        next_t = techniques[i + 1] if i + 1 < len(techniques) else None
        pager = ('<div class="pager">' + (f'<a href="{prev_t["slug"]}.html">← {esc(prev_t["title"])}</a>' if prev_t else "<span></span>")
                 + (f'<a href="{next_t["slug"]}.html">{esc(next_t["title"])} →</a>' if next_t else "<span></span>") + "</div>")
        _, h = content_page(CONTENT / "techniques" / f"{t['slug']}.md", Renderer(ms, cards, techniques, 1), 1, pager)
        (out / "techniques" / f"{t['slug']}.html").write_text(h)
    techniques = [t for t in techniques if t["slug"] != "index"]
    if html_:
        _, html_ = content_page(CONTENT / "techniques" / "index.md", Renderer(ms, cards, techniques, 1), 1)
        (out / "techniques" / "index.html").write_text(html_)
    (out / "scoreboard.html").write_text(scoreboard_page())
    (out / "methods" / "index.html").write_text(methods_index(ms, cards))
    for m in ms:
        (out / "methods" / f"{m.name}.html").write_text(method_page(m, cards.get(m.name), techniques))
    (out / ".nojekyll").write_text("")
    (out / "manifest.webmanifest").write_text(json.dumps(MANIFEST, indent=2))
    print(f"{len(list(out.rglob('*.html')))} pages, {len(techniques)} techniques, {len(ms)} plug-ins, {len(cards)} score cards -> {out}")


if __name__ == "__main__":
    main()
