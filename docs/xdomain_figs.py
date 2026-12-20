"""Pictures and charts for the cross-domain benchmark page (docs/content/cross-domain.md).

Charts read benchmarks/cross_domain/results/*.csv, written by
`python benchmarks/cross_domain/summarize.py` after the runs in benchmarks/cross_domain/run.py."""
from __future__ import annotations

from pathlib import Path

import altair as alt
import polars as pl

from visuals import box, fig, ln, svg, tx

INK, AMBER, TEAL, GREEN, RED, BLUE, MUTED = "#1c150d", "#e8902e", "#1f9e8e", "#54b441", "#df5236", "#3a6ea5", "#9b8a6f"
RES = Path(__file__).resolve().parent.parent / "benchmarks" / "cross_domain" / "results"

PAIRS = [  # name, label, source, target, answer key, domain
    ("nist", "NIST 171 → 53", "800-171 requirements", "800-53 controls", "NIST's own links", "familiar"),
    ("cftc_units", "EU → CFTC margin", "EU margin articles", "CFTC margin rules", "CFTC 2017 finding", "familiar"),
    ("attack_nist", "ATT&CK → 800-53", "attack techniques", "security controls", "MITRE CTID", "cyber"),
    ("kev_attack", "CVE → ATT&CK", "exploited-bug titles", "attack techniques", "MITRE CTID", "cyber"),
    ("ics_mitigation", "ICS attacks → mitigations", "attacks on plant control", "ICS mitigations", "MITRE", "industrial"),
    ("dfars_far", "DFARS → FAR", "defence contracting", "federal contracting", "DFARS numbering", "contracts"),
    ("dfars_far_hard", "DFARS → FAR (no titles)", "same, titles and cites cut", "same", "DFARS numbering", "contracts"),
    ("cuad", "contract clauses → checklist", "clauses from 510 contracts", "37 review categories", "Atticus lawyers", "contracts"),
]
LABEL = {p[0]: p[1] for p in PAIRS}
KIND = {p[0]: p[5] for p in PAIRS}


def _read(name: str) -> pl.DataFrame | None:
    p = RES / name
    return pl.read_csv(p, infer_schema_length=None) if p.exists() else None


# ----------------------------------------------------------------------------- picture


def pairs_pic() -> str:
    """Each new pair as source box -> target box, with who wrote the answer key on the arrow."""
    rows = [p for p in PAIRS if p[5] != "familiar"]
    h = 46 * len(rows) + 40
    cls = {"cyber": "ca", "industrial": "part", "contracts": "cb"}
    body = tx(20, 20, "held out: none of these was used to build or tune a method", "sm mut")
    for i, (_, label, s_, t, key, kind) in enumerate(rows):
        y = 34 + 46 * i
        body += box(20, y, 220, 32, cls[kind]) + tx(130, y + 20, s_, "sm", "middle")
        body += ln(242, y + 16, 446, y + 16, arrow=True) + tx(344, y + 11, key, "sm mut", "middle")
        body += box(450, y, 200, 32, cls[kind]) + tx(550, y + 20, t, "sm", "middle")
        body += tx(664, y + 20, label, "sm")
    return fig(svg(880, h, body, "the six held-out corpus pairs"),
               "Six new corpus pairs: cyber (blue), industrial (amber), contracts (teal). The arrow names who published the answer key.")


FIGURES = {"xdomain-pairs": pairs_pic}


# ----------------------------------------------------------------------------- charts


def _dots(d: pl.DataFrame, x: str, y: str, color: str, title: str, domain=(0, 1), chance: str | None = None):
    base = alt.Chart(d.to_pandas() if hasattr(d, "to_pandas") else d)
    enc_y = alt.Y(f"{y}:N", title=None, sort=None)
    rule = base.mark_rule(strokeWidth=2).encode(x=alt.X("lo:Q", scale=alt.Scale(domain=list(domain)), title=title),
                                                x2="hi:Q", y=enc_y, color=alt.Color(f"{color}:N", title=None))
    dot = base.mark_point(filled=True, size=70).encode(x="value:Q", y=enc_y, color=f"{color}:N",
                                                        tooltip=[y, color, alt.Tooltip("value:Q", format=".2f"),
                                                                 alt.Tooltip("lo:Q", format=".2f"), alt.Tooltip("hi:Q", format=".2f"), "n:Q"])
    layers = [rule, dot]
    if chance:
        layers.append(base.mark_tick(color=MUTED, thickness=2, size=14).encode(x=f"{chance}:Q", y=enc_y))
    return alt.layer(*layers)


def drop_chart():
    """Today's default on the familiar pairs and on each new pair, base tier."""
    h = _read("headline.csv")
    if h is None:
        return alt.Chart().mark_text(text="run summarize.py")
    h = h.filter(pl.col("tier") == "T0").filter(~pl.col("variant").str.contains("thinned", literal=True).fill_null(False))
    h = h.with_columns(pl.col("dataset").replace_strict(LABEL, default=pl.col("dataset")).alias("pair"),
                       pl.when(pl.col("familiar")).then(pl.lit("familiar pairs")).otherwise(pl.lit("new pairs")).alias("set"),
                       pl.col("component").replace({"retrieve": "find the right target (hit@3)",
                                                    "verify": "flag wrong links (AUC)",
                                                    "uncovered": "tell gaps from missing links (AUC)"}).alias("check"))
    order = [LABEL[p[0]] for p in PAIRS]
    charts = []
    for c in h["check"].unique(maintain_order=True).to_list():
        d = h.filter(pl.col("check") == c).with_columns(pl.col("pair").cast(pl.Enum(order))).sort("pair")
        charts.append(_dots(d, "value", "pair", "set", c, chance="chance").properties(width=220, height=24 * d.height, title=c))
    return alt.hconcat(*charts).resolve_scale(y="independent")


def tiers_chart(component="verify", metric="auc"):
    """Default method's score on each new pair across tiers T0-T4 and the real tiers."""
    h = _read("headline.csv")
    if h is None:
        return alt.Chart().mark_text(text="run summarize.py")
    d = h.filter((pl.col("component") == component) & ~pl.col("familiar"))
    d = d.with_columns(pl.col("dataset").replace_strict(LABEL, default=pl.col("dataset")).alias("pair"))
    return alt.Chart(d.to_pandas()).mark_line(point=True).encode(
        x=alt.X("tier:N", sort=["T0", "T1", "T2", "T3", "T4", "R1", "R2"], title="tier"),
        y=alt.Y("value:Q", scale=alt.Scale(domain=[0, 1]), title=metric),
        color=alt.Color("pair:N", title=None), tooltip=["pair", "tier", "variant", alt.Tooltip("value:Q", format=".2f")],
    ).properties(width=520, height=260)


def methods_chart():
    """Every wrong-link checker against today's default, on the look-alike tier and on the real
    retracted links."""
    r = _read("results.csv")
    if r is None:
        return alt.Chart().mark_text(text="run summarize.py")
    keep = ["lblkit_weak+context", "lblkit_weak", "1-sim:tfidf_word", "mapping_context", "ot_mapping_structure",
            "ot_concept_clusters", "sheaf_consistency", "unbalanced_ot", "random"]
    d = r.filter((pl.col("component") == "verify") & (pl.col("metric") == "auc") & pl.col("method").is_in(keep)
                 & (((pl.col("tier") == "T4") & (pl.col("variant") == "most similar wrong target")) | (pl.col("tier") == "R2")))
    d = d.filter(~pl.col("dataset").is_in(["nist", "cftc_units"]))
    d = d.with_columns(pl.col("dataset").replace_strict(LABEL, default=pl.col("dataset")).alias("pair"),
                       pl.when(pl.col("tier") == "R2").then(pl.lit("R2 real retracted: ") + pl.col("variant"))
                       .otherwise(pl.lit("T4 look-alike")).alias("test"),
                       pl.col("method").replace({"lblkit_weak+context": "today's default"}).alias("method"))
    d = d.unique(["pair", "test", "method"], keep="first")
    base = alt.Chart(d.to_pandas())
    y = alt.Y("method:N", title=None, sort=["today's default"] + keep[1:])
    rule = base.mark_rule().encode(x=alt.X("lo:Q", scale=alt.Scale(domain=[0, 1]), title="AUC, wrong links vs right links"), x2="hi:Q", y=y,
                                   color=alt.condition(alt.datum.method == "today's default", alt.value(AMBER), alt.value(BLUE)))
    dot = base.mark_point(filled=True, size=50).encode(x="value:Q", y=y,
                                                       color=alt.condition(alt.datum.method == "today's default", alt.value(AMBER), alt.value(BLUE)),
                                                       tooltip=["pair", "test", "method", alt.Tooltip("value:Q", format=".2f")])
    half = base.mark_rule(color=MUTED, strokeDash=[3, 3]).encode(x=alt.datum(0.5))
    return alt.layer(rule, dot, half).properties(width=200, height=170).facet(
        row=alt.Row("test:N", title=None), column=alt.Column("pair:N", title=None))


def calib_chart():
    """Calibration fitted on NIST and used on each new pair: expected calibration error."""
    r = _read("results.csv")
    if r is None:
        return alt.Chart().mark_text(text="run summarize.py")
    d = r.filter((pl.col("tier") == "T5") & (pl.col("metric") == "ece") & ~pl.col("dataset").is_in(["nist", "cftc_units"])
                 & pl.col("variant").str.contains("fit on nist|no calibration|calibrated on nist"))
    d = d.with_columns(pl.col("dataset").replace_strict(LABEL, default=pl.col("dataset")).alias("pair"))
    d = d.unique(["pair", "method"], keep="first")
    return _dots(d, "value", "method", "pair", "expected calibration error (lower is better)", domain=(0, 1)).properties(width=420, height=160)


CHARTS = {"xdomain-drop": drop_chart, "xdomain-tiers": tiers_chart, "xdomain-methods": methods_chart, "xdomain-calib": calib_chart}


def xnum(component, dataset, tier, method, metric, variant="", ci="yes") -> str:
    """[[xnum verify attack_nist T4 lblkit_weak+context auc variant="most similar wrong target"]]"""
    r = _read("results.csv")
    if r is None:
        return '<span class="num">n/a</span>'
    d = r.filter((pl.col("component") == component) & (pl.col("dataset") == dataset) & (pl.col("tier") == tier)
                 & (pl.col("method") == method) & (pl.col("metric") == metric))
    if variant:
        d = d.filter(pl.col("variant") == variant)
    if d.height == 0 or d["value"][0] != d["value"][0]:
        return '<span class="num">n/a</span>'
    v, lo, hi = d["value"][0], d["lo"][0], d["hi"][0]
    if ci == "no" or lo is None:
        return f'<span class="num">{v:.2f}</span>'
    return f'<span class="num">{v:.2f} [{lo:.2f}, {hi:.2f}]</span>'
