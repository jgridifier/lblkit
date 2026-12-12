"""Pictures and eval charts for the kernel two-sample page (docs/content/techniques/two-sample.md).

Pictures run lblkit.twosample on the scout card's toy numbers at build time. Eval charts read
eval/suite/results/twosample.csv, written by `python -m eval.suite.twosample`.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
INK, AMBER, TEAL, GREEN, RED, BLUE, MUTED = "#1c150d", "#e8902e", "#1f9e8e", "#54b441", "#df5236", "#3a6ea5", "#9b8a6f"
US = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
EU = np.array([0.15, 0.25, 0.35, 2.0, 2.1])
BW = 0.5


def _k(x, y):
    return np.exp(-((x[:, None] - y[None, :]) ** 2) / (2 * BW * BW))


def clouds():
    grid = np.linspace(-0.3, 2.6, 160)
    w = _k(grid, EU).mean(1) - _k(grid, US).mean(1)
    d = pl.DataFrame({"x": grid, "w": w, "side": np.where(w >= 0, "EU has more here", "US has more here")})
    pts = pl.DataFrame({"x": np.r_[US, EU], "y": [-0.36] * 5 + [-0.46] * 5, "who": ["US clauses"] * 5 + ["EU clauses"] * 5})
    area = alt.Chart(d).mark_area(opacity=.35, interpolate="monotone").encode(
        x=alt.X("x:Q", title="where a clause sits (one dimension, for the picture)", scale=alt.Scale(domain=[-0.3, 2.6])),
        y=alt.Y("w:Q", title="witness", scale=alt.Scale(domain=[-0.5, 0.4])),
        color=alt.Color("side:N", scale=alt.Scale(domain=["EU has more here", "US has more here"], range=[AMBER, TEAL]), title=None))
    line = alt.Chart(d).mark_line(color=INK, strokeWidth=1.6, interpolate="monotone").encode(x="x:Q", y="w:Q")
    zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(color=MUTED, strokeDash=[3, 3]).encode(y="y:Q")
    dots = (alt.Chart(pts.filter(pl.col("who") == "US clauses")).mark_point(filled=True, size=110, shape="circle", color=TEAL).encode(x="x:Q", y="y:Q")
            + alt.Chart(pts.filter(pl.col("who") == "EU clauses")).mark_point(filled=True, size=120, shape="diamond", color=AMBER).encode(x="x:Q", y="y:Q"))
    side = alt.Chart(pl.DataFrame({"x": [-0.28, -0.28], "y": [-0.36, -0.46], "t": ["US", "EU"]})).mark_text(
        align="left", fontSize=11, fontWeight="bold", color=INK).encode(x="x:Q", y="y:Q", text="t:N")
    lab = alt.Chart(pl.DataFrame({"x": [2.05, 0.3], "y": [0.3, -0.25], "t": ["EU's two extra clauses: a peak", "the shared part: a shallow dip"]})
                    ).mark_text(fontSize=11, color=INK).encode(x="x:Q", y="y:Q", text="t:N")
    return (area + zero + line + dots + side + lab).properties(
        width="container", height=260, title="The witness: a landscape that rises where one side has more clauses")


def null():
    z = np.r_[US, EU]
    K = _k(z, z)

    def m(bi):
        s = np.where(np.isin(np.arange(10), bi), 1 / 5, -1 / 5)
        return float(s @ K @ s)

    obs = m(list(range(5, 10)))
    vals = np.array([m(list(c)) for c in combinations(range(10), 5)])
    p = float((vals >= obs - 1e-12).mean())
    d = pl.DataFrame({"mmd": vals})
    h = alt.Chart(d).mark_bar(color=MUTED, opacity=.75).encode(
        x=alt.X("mmd:Q", bin=alt.Bin(maxbins=30), title="MMD² after shuffling the US/EU labels"),
        y=alt.Y("count():Q", title="relabellings"))
    r = alt.Chart(pl.DataFrame({"mmd": [obs], "t": [f"the real labels: {obs:.3f}  (p = {p:.2f})"]}))
    return (h + r.mark_rule(color=RED, strokeWidth=2.5).encode(x="mmd:Q")
            + r.mark_text(align="left", dx=6, dy=-70, color=RED, fontSize=12).encode(x="mmd:Q", text="t:N")).properties(
        width="container", height=200, title="Is the gap bigger than shuffling makes it? All 252 relabellings of the toy")


def concepts():
    rows = [("margin", 25, 24), ("reporting", 30, 31), ("capital", 22, 23), ("custody", 20, 6), ("governance", 18, 19), ("liquidity", 26, 25)]
    na, nb = sum(r[1] for r in rows), sum(r[2] for r in rows)
    d = pl.DataFrame([{"concept": c, "side": s, "share": k / n, "flag": "thinner in US (q < 0.10)" if c == "custody" else "no difference"}
                      for c, a, b in rows for s, k, n in (("EU", a, na), ("US", b, nb))])
    return alt.Chart(d).mark_bar().encode(
        y=alt.Y("concept:N", title=None, sort=[r[0] for r in rows]), yOffset="side:N",
        x=alt.X("share:Q", axis=alt.Axis(format="%"), title="share of the rulebook's clauses"),
        color=alt.Color("side:N", scale=alt.Scale(domain=["EU", "US"], range=[AMBER, TEAL]), title=None),
        opacity=alt.Opacity("flag:N", scale=alt.Scale(domain=["thinner in US (q < 0.10)", "no difference"], range=[1, .45]), title=None),
        tooltip=["concept", "side", alt.Tooltip("share:Q", format=".1%")]).properties(
        width="container", height=230, title="One test per shared concept, then BH across concepts (made-up shares)")


# ----------------------------------------------------------------------------- eval charts

DATA = {"nist53": "NIST 800-53, half-split", "cftc_clause_eu": "EU margin clauses, half-split (held out)",
        "nist": "NIST 171 vs 53", "cftc_units": "EU vs US margin, articles", "cftc_clause": "EU vs US margin, clauses (held out)"}
TIER = {"T0": "T0 as is", "T1": "T1 OCR noise", "T2": "T2 reworded", "T3": "T3 split/merged", "T4": "T4 look-alikes", "T4b": "T4b look-alikes, other wording",
        "T5": "T5 held out"}
PAL = [TEAL, AMBER, BLUE, RED, GREEN, MUTED]


def _ev():
    p = ROOT / "eval" / "suite" / "results" / "twosample.csv"
    return pl.read_csv(p, infer_schema_length=10000) if p.exists() else None


def _case(d):
    v = pl.col("variant").fill_null("").str.replace("half-split, ", "")
    t = pl.col("tier").replace(TIER)
    held = pl.col("variant").fill_null("").str.contains(" on B")
    lab = pl.when(held).then(v.str.replace(r"^(\w+), (T\w+) on B$", "$2: $1").str.replace("T0", "as is"))
    return d.with_columns(pl.when(pl.col("tier") == "T5").then(lab.otherwise("as is: " + v)).otherwise(t + ": " + v).alias("case"),
                          pl.col("dataset").replace(DATA).alias("data"))


def _dots(d, metric, title, chance=None, gate=None, xmax=1.0, flat=False):
    d = _case(d).with_columns(pl.col("lo").fill_nan(None).fill_null(pl.col("value")), pl.col("hi").fill_nan(None).fill_null(pl.col("value")))
    order = d["method"].unique(maintain_order=True).to_list()
    if flat:  # one row per dataset, no facets (real pairs)
        d = d.with_columns(pl.col("data").alias("case"))
    cases = d["case"].unique(maintain_order=True).to_list()
    xs = alt.Scale(domain=[0, xmax])
    y = alt.Y("case:N", sort=cases, title=None, axis=alt.Axis(labelLimit=300))
    base = alt.Chart().encode(y=y, yOffset=alt.YOffset("method:N", sort=order),
                              color=alt.Color("method:N", sort=order, scale=alt.Scale(domain=order, range=PAL[:len(order)]), title=None))
    layers = [base.mark_rule(strokeWidth=2).encode(x=alt.X("lo:Q", scale=xs, title=metric), x2="hi:Q"),
              base.mark_point(filled=True, size=50).encode(x=alt.X("value:Q", scale=xs), tooltip=[
                  "data", "case", "method", alt.Tooltip("value:Q", format=".2f"), alt.Tooltip("lo:Q", format=".2f"),
                  alt.Tooltip("hi:Q", format=".2f"), "n"])]
    if chance is not None:
        layers.append(alt.Chart().mark_rule(color=MUTED, strokeWidth=2, opacity=.8).encode(x=alt.datum(chance)))
    if gate is not None:
        layers.append(alt.Chart().mark_rule(color=RED, strokeDash=[5, 4]).encode(x=alt.datum(gate)))
    if flat:
        return alt.layer(*layers, data=d).properties(width="container", height=max(90, 26 * len(cases) * min(len(order), 3)), title=title)
    h = max(60, 13 * d.group_by('data').agg(pl.col('case').n_unique())['case'].max() * min(len(order), 3))
    return alt.layer(*layers).properties(width=300, height=h).facet(
        facet=alt.Facet("data:N", title=None, sort=list(DATA.values())), columns=2, data=d).resolve_scale(
        y="independent").properties(title=title)


def _sel(check, metric, methods=None, datasets=None):
    d = _ev()
    if d is None:
        return None
    d = d.filter((pl.col("check") == check) & (pl.col("metric") == metric))
    if methods:
        d = d.filter(pl.col("method").is_in(methods))
    if datasets:
        d = d.filter(pl.col("dataset").is_in(datasets))
    return d


def ev_size():
    d = _sel("global test", "size", datasets=HALF)
    return _dots(d, "share of runs that said 'different'", "Nothing missing: how often each test still says the halves differ", chance=0.05)


def ev_power():
    d = _sel("global test", "power", datasets=HALF)
    return _dots(d, "share of runs that said 'different'", "Two concepts gone or thinned: how often each test notices")


HALF = ["nist53", "cftc_clause_eu"]
REAL = ["nist", "cftc_units", "cftc_clause"]


def ev_witness():
    d = _sel("find the gap clauses", "auc", datasets=HALF)
    return _dots(d, "AUC (0.5 = random)", "Does the witness point at the clauses whose counterpart is gone? (half-splits)", chance=0.5)


def ev_witness_real():
    d = _sel("find the gap clauses", "auc", datasets=REAL)
    return _dots(d, "AUC (0.5 = random)", "The same on real rulebook pairs, one concept removed from the target", chance=0.5, flat=True)


def ev_concepts():
    d = _sel("concept flags", "recall", ["stratified[tags]", "share_test[tags]", "stratified[clusters]"])
    return _dots(d, "share of planted concepts flagged on the right side", "Which concept is thinner, and on which side?")


def ev_concepts_fdp():
    d = _sel("concept flags", "fdp", ["stratified[tags]", "share_test[tags]", "stratified[clusters]"])
    return _dots(d, "share of flags that were wrong", "How many concept flags were false alarms (target 0.10)", gate=0.10)


def ev_real():
    d = _ev()
    if d is None:
        return None
    d = d.filter(pl.col("check").is_in(["remainder: theme or scattered", "gap ledger"]))
    lab = {"power": "skipped theme flagged", "size": "random misses flagged (should be ~0.05)"}
    d = d.with_columns(
        pl.when(pl.col("check").str.starts_with("remainder")).then("remainder: " + pl.col("metric").replace(lab))
        .otherwise(pl.col("method").str.replace(r" \(gaps.audit today\)", "") + " · " + pl.col("metric")).alias("method"))
    d = d.filter(~((pl.col("check") == "gap ledger") & (pl.col("metric") == "fdp")))
    return _dots(d, "rate", "On real rulebook pairs: the remainder check, and gap-ledger recall", flat=True)


# ----------------------------------------------------------------------------- the five fixes

FIX1 = {"stratified[tags]": "count clauses (default)", "stratified[tags,text]": "count text (share_by='text')",
        "stratified[tags,text,step-down]": "fix + step-down"}


def _rename(d, names):
    return d.filter(pl.col("method").is_in(list(names))).with_columns(pl.col("method").replace(names))


def fix1_fdp():
    d = _ev()
    if d is None:
        return None
    d = d.filter((pl.col("check") == "concept flags") & (pl.col("metric") == "fdp"))
    return _dots(_rename(d, FIX1), "share of flags that were wrong",
                 "Fix 1: false concept flags, counting clauses vs counting text (target 0.10)", gate=0.10)


def fix1_recall():
    d = _ev()
    if d is None:
        return None
    d = d.filter((pl.col("check") == "concept flags") & (pl.col("metric") == "recall"))
    return _dots(_rename(d, FIX1), "share of planted concepts flagged on the right side",
                 "Fix 1: what counting text costs in concepts found")


STY = {"no alignment (TF-IDF)": "no alignment", "Procrustes rotation (LSA)": "Procrustes rotation", "CCA (LSA)": "CCA (align='cca')"}


def fix2():
    d = _ev()
    if d is None:
        return None
    d = d.filter((pl.col("check") == "style alignment") & pl.col("metric").is_in(["size", "power"]))
    d = d.with_columns(pl.col("variant").str.replace("thirds, ", "half-split, "))
    return _dots(_rename(d, STY), "share of runs that said 'different'",
                 "Fix 2: a style map fitted on mapped pairs. Null rows should sit near 0.05", chance=0.05)


PK = {"top-10 peaks, one-sided (base)": "top 10 (textbook)", "two-sided peaks, FWER 0.05 per side": "two-sided, whole corpus",
      "peaks inside flagged concepts": "inside flagged concepts (fix)"}


def fix3():
    d = _ev()
    if d is None:
        return None
    d = d.filter((pl.col("check") == "reported peaks") & (pl.col("metric") == "precision"))
    return _dots(_rename(d, PK), "share of reported clauses that are gap clauses",
                 "Fix 3: are the reported clauses the missing ones? (precision)")


def fix3_recall():
    d = _ev()
    if d is None:
        return None
    d = d.filter((pl.col("check") == "reported peaks") & (pl.col("metric") == "recall"))
    return _dots(_rename(d, PK), "share of gap clauses reported", "Fix 3: how many of the missing clauses are reported (recall)")


POL = {"stratified[tags]": "text kernel", "stratified[tags,polarity]": "text x polarity kernel (fix)"}


def fix4():
    d = _ev()
    if d is None:
        return None
    d = d.filter((pl.col("check") == "concept flags") & (pl.col("metric") == "recall")
                 & pl.col("variant").str.contains("T4|gone|thinned") & (pl.col("tier").is_in(["T0", "T4", "T4b", "T5"])))
    return _dots(_rename(d, POL), "share of planted concepts flagged",
                 "Fix 4: look-alikes. T4 uses the old decoys; T4b uses wording outside the polarity word list")


LED = {"conformal p + BH (gaps.audit today)": "plain BH (today)", "conformal p + witness-weighted BH": "witness-weighted (card)",
       "conformal p + concept-weighted BH (clusters)": "concept-weighted, clusters (fix)",
       "conformal p + concept-weighted BH (tags)": "concept-weighted, tags (fix)"}


def fix5():
    d = _ev()
    if d is None:
        return None
    d = d.filter(pl.col("check") == "gap ledger")
    d = _rename(d, LED).with_columns((pl.col("method") + " · " + pl.col("metric")).alias("method"))
    return _dots(d, "rate", "Fix 5: gap ledger on real pairs: recall, and share of flags that were wrong", flat=True)


CHARTS = {"ts-clouds": clouds, "ts-null": null, "ts-concepts": concepts, "ts-size": ev_size, "ts-power": ev_power,
          "ts-witness": ev_witness, "ts-witness-real": ev_witness_real, "ts-concepts-ev": ev_concepts, "ts-concepts-fdp": ev_concepts_fdp, "ts-real": ev_real,
          "ts-fix1-fdp": fix1_fdp, "ts-fix1-recall": fix1_recall, "ts-fix2": fix2, "ts-fix3": fix3, "ts-fix3-recall": fix3_recall,
          "ts-fix4": fix4, "ts-fix5": fix5}
