"""Charts for the "Why was this link flagged?" page (docs/content/techniques/explain.md).

The toy charts run lblkit.explain on examples/toy at build time. The evidence charts read
benchmarks/explain/results.csv (held-out wrong-link scores before and after this change, written
by benchmarks/explain/run.py) and benchmarks/explain/weights.csv (benchmarks/explain/weights.py).
"""

from __future__ import annotations

from pathlib import Path

import altair as alt
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "benchmarks" / "explain"
INK, AMBER, TEAL, GREEN, RED, BLUE, MUTED = "#1c150d", "#e8902e", "#1f9e8e", "#54b441", "#df5236", "#3a6ea5", "#9b8a6f"

DATASET = {"nist": "NIST 800-171 → 800-53", "cftc_units": "EU margin RTS → CFTC",
           "attack_nist": "ATT&CK → 800-53", "kev_attack": "CVE (KEV) → ATT&CK", "ics_mitigation": "ICS attacks → mitigations",
           "dfars_far_hard": "DFARS → FAR (no titles)", "cuad": "contract clauses → CUAD checklist"}
TIER = {"T0": "random wrong target", "T3": "same section", "T4": "look-alike",
        "T4b": "look-alike, nearby", "T4s": "look-alike, half the links",
        "T0s": "random, half the links"}
METHOD = {"main (before)": "before (main)", "learned": "learned combiner, always on",
          "auto": "auto: new default"}
FEAT = {"chance": "similarity vs random pairs", "rank": "rank of the target", "missing": "missing key terms",
        "context": "no co-links", "ppr": "no two-step paths", "order": "out of reading order",
        "cohort": "unlike the target's other sources"}


def _toy():
    from lblkit.explain import explain
    from lblkit.gaps import audit

    d = ROOT / "examples" / "toy"
    res = audit(d / "eu.md", d / "us.md", d / "mapping.csv", checks=("weak",))
    ex = explain(res)
    worst = ex.table.sort("score", descending=True).row(0, named=True)
    return ex, worst["source_id"], worst["target_id"]


def _short(cid: str) -> str:
    return cid.split(":", 1)[-1].replace("Article ", "Art. ")


def waterfall():
    ex, s, t = _toy()
    lo = ex.local(s, t)
    rows, run = [{"step": "a typical toy link", "start": 0.0, "end": lo["typical"], "kind": "start"}], lo["typical"]
    for st in lo["steps"]:
        rows.append({"step": st["label"], "start": run, "end": run + st["push"], "kind": "raises" if st["push"] > 0 else "lowers"})
        run += st["push"]
    rows.append({"step": f"{_short(s)} → {_short(t)}", "start": 0.0, "end": lo["score"], "kind": "start"})
    order = [r["step"] for r in rows]
    df = pl.DataFrame(rows).with_columns((pl.col("end") - pl.col("start")).alias("push"))
    bars = alt.Chart(df).mark_bar(height=18).encode(
        y=alt.Y("step:N", sort=order, title=None, axis=alt.Axis(labelLimit=300)),
        x=alt.X("start:Q", title="wrong-link score", scale=alt.Scale(domain=[0, 1])), x2="end:Q",
        color=alt.Color("kind:N", scale=alt.Scale(domain=["start", "raises", "lowers"], range=[MUTED, RED, TEAL]), title=None),
        tooltip=["step:N", alt.Tooltip("push:Q", format="+.3f")])
    rule = alt.Chart(pl.DataFrame({"t": [ex.threshold]})).mark_rule(strokeDash=[4, 3], color=INK).encode(x="t:Q")
    return (bars + rule).properties(width="container", height=34 * len(rows),
                                    title="Start from a typical link; each clue pushes the score up or down")


def terms():
    ex, s, t = _toy()
    ok = ex.table.sort("score").row(0, named=True)
    solid = ex.terms(ok["source_id"], ok["target_id"], top=6)
    flagged = ex.terms(s, t, top=6)
    left = alt.Chart(pl.DataFrame(solid["shared"] or [{"term": "(none)", "contribution": 0.0}])).mark_bar(color=TEAL).encode(
        y=alt.Y("term:N", sort="-x", title=None), x=alt.X("contribution:Q", title="contribution to the similarity"),
        tooltip=["term", alt.Tooltip("contribution:Q", format=".3f")],
    ).properties(width=260, height=130, title=f"Solid: {_short(ok['source_id'])} → {_short(ok['target_id'])} rests on these words")
    miss = flagged["missing"] or [{"term": "(none)", "push": 0.0}]
    right = alt.Chart(pl.DataFrame(miss).select("term", "push")).mark_bar(color=RED).encode(
        y=alt.Y("term:N", sort="-x", title=None), x=alt.X("push:Q", title="push on the wrong-link score"),
        tooltip=["term", alt.Tooltip("push:Q", format=".3f")],
    ).properties(width=260, height=130,
                 title=f"Flagged: {_short(s)} → {_short(t)} shares {'no' if not flagged['shared'] else 'few'} words and misses these")
    return alt.hconcat(left, right).resolve_scale(x="independent")


def _empty(msg):
    return alt.Chart(pl.DataFrame({"x": [0]})).mark_text(text=msg).properties(width="container")


def results():
    p = HERE / "results.csv"
    if not p.exists():
        return _empty("run python benchmarks/explain/run.py")
    df = pl.read_csv(p).with_columns(
        pl.col("dataset").replace(DATASET).alias("pair"), pl.col("tier").replace(TIER).alias("check"),
        pl.col("method").replace(METHOD).alias("score"), pl.lit(0.5).alias("coin"),
    ).with_columns(  # facet sort arrays mis-assign cells in Vega-Lite 5; sort by a hidden two-digit prefix instead
        pl.col("dataset").replace_strict({k: f"{i:02d}{v}" for i, (k, v) in enumerate(DATASET.items())}, default=None).alias("pair"),
        pl.col("tier").replace_strict({k: f"{i:02d}{v}" for i, (k, v) in enumerate(TIER.items())}, default=None).alias("check"))
    df = df.with_columns(pl.format("{} to {}", pl.col("lo").round(2), pl.col("hi").round(2)).alias("ci"))
    return alt.Chart(df).mark_circle(size=70, opacity=1).encode(
        x=alt.X("auc:Q", title="AUC (0.5 = coin)", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(values=[0, 0.5, 1])),
        y=alt.Y("score:N", title=None, sort=list(METHOD.values()), axis=alt.Axis(labels=False, ticks=False)),
        color=alt.Color("score:N", scale=alt.Scale(domain=list(METHOD.values()), range=[MUTED, BLUE, RED]), title=None),
        row=alt.Row("pair:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left", labelLimit=220,
                                                             labelExpr="slice(datum.label, 2)")),
        column=alt.Column("check:N", title=None, header=alt.Header(labelLimit=170, labelExpr="slice(datum.label, 2)")),
        tooltip=["dataset", "tier", "score", alt.Tooltip("auc:Q", format=".3f"), alt.Tooltip("ci:N", title="95% interval"),
                 alt.Tooltip("recall_at_flag:Q", format=".0%", title="wrong links flagged"),
                 alt.Tooltip("false_alarm:Q", format=".0%", title="right links flagged")],
    ).properties(width=150, height=42)


def weights():
    p = HERE / "weights.csv"
    if not p.exists():
        return _empty("run python benchmarks/explain/weights.py")
    df = pl.read_csv(p).with_columns(pl.col("dataset").replace(DATASET).alias("pair"),
                                     pl.col("feature").replace(FEAT).alias("clue"))
    df = df.with_columns((pl.col("importance") / pl.col("importance").sum().over("pair")).fill_nan(0).alias("share"))
    return alt.Chart(df).mark_rect().encode(
        y=alt.Y("pair:N", title=None, sort=list(DATASET.values())),
        x=alt.X("clue:N", title=None, sort=list(FEAT.values()), axis=alt.Axis(labelAngle=-30)),
        color=alt.Color("share:Q", scale=alt.Scale(range=["#f7f0e1", RED]), title="share of movement"),
        tooltip=["pair", "clue", alt.Tooltip("share:Q", format=".0%"), alt.Tooltip("weight:Q", format=".2f")],
    ).properties(width="container", height=230, title="Which clues the learned combiner leans on, pair by pair")


def gap():
    """EU margin RTS -> CFTC units with Article 11's links removed: does it read as a gap or a missing link?"""
    import sys
    sys.path.insert(0, str(ROOT))
    from eval.suite import data as D
    from lblkit.explain import explain
    from lblkit.gaps import audit

    d = D.cftc_units()
    if d is None:
        return _empty("EU-US benchmark data missing")
    s = "Article 11"
    ex = explain(audit(d.src, d.tgt, d.gold.filter(pl.col("source_id") != s), checks=("weak", "uncovered"), combine="fixed"))
    g = ex.gap(s)
    cal = ex._calibration()
    real, this = "best similarity of an article that has links", f"{s} (links removed): closest target"
    df = pl.DataFrame({"sim": list(map(float, cal)) + [g["best_sim"]], "kind": [real] * len(cal) + [this],
                       "w": [2.0] * len(cal) + [5.0]})
    enc = dict(x=alt.X("sim:Q", title="similarity of the closest target"),
               color=alt.Color("kind:N", scale=alt.Scale(domain=[real, this], range=[MUTED, RED]), title=None),
               tooltip=["kind", alt.Tooltip("sim:Q", format=".3f")])
    ticks = alt.Chart(df.filter(pl.col("kind") == real)).mark_tick(size=30, thickness=1.5).encode(**enc) + \
        alt.Chart(df.filter(pl.col("kind") == this)).mark_tick(size=40, thickness=4).encode(**enc)
    rule = alt.Chart(pl.DataFrame({"x": [g["to_flip"]], "what": ["below this line it would read as a real gap"]})).mark_rule(
        strokeDash=[4, 3], color=INK).encode(x="x:Q", tooltip=["what"])
    return (ticks + rule).properties(width="container", height=70,
                                     title=f"{s}: closer than {g['rank_share']:.0%} of real matches, so a missing link, not a gap")


def bridge_results():
    p = ROOT / "benchmarks" / "bridge" / "results.csv"
    if not p.exists():
        return _empty("run python benchmarks/bridge/run.py")
    df = pl.read_csv(p).group_by("dataset", "method", "metric").agg(pl.col("value").mean(), pl.col("value").std().alias("sd"))
    df = df.with_columns(
        pl.col("dataset").replace_strict({k: f"{i:02d}{v}" for i, (k, v) in enumerate(DATASET.items())}, default=None).alias("pair"),
        pl.col("metric").replace_strict({"hit@1": "0right target ranked first", "hit@3": "1right target in the top 3",
                                         "hit@10": "2right target in the top 10"}, default=None).alias("m"))
    return alt.Chart(df).mark_circle(size=80, opacity=1).encode(
        x=alt.X("value:Q", title="share of hidden clauses", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("pair:N", title=None, axis=alt.Axis(labelExpr="slice(datum.label, 2)", labelLimit=240)),
        color=alt.Color("method:N", scale=alt.Scale(domain=["tf-idf only", "bridge only (weight by CV)",
                                                            "suggest (bridge + neighbours, weights by CV)",
                                                            "suggest + reading order (weights by CV)"],
                                                    range=[MUTED, "#7fb3ad", TEAL, AMBER]), title=None,
                        legend=alt.Legend(orient="bottom", labelLimit=360)),
        column=alt.Column("m:N", title=None, header=alt.Header(labelExpr="slice(datum.label, 1)")),
        tooltip=["dataset", "method", "metric", alt.Tooltip("value:Q", format=".0%")],
    ).properties(width=200, height=200)



def cohort_chart():
    """Held-out AUC before and after the source-cohort clue, per pair and kind of error."""
    f = ROOT / "benchmarks" / "cohort" / "results.csv"
    if not f.exists():
        return alt.Chart(pl.DataFrame({"x": [0]})).mark_text(text="run benchmarks/cohort")
    names = {"nist": "NIST 800-171 to 800-53", "cftc_units": "EU to CFTC margin", "cuad": "CUAD contracts",
             "dfars_far_hard": "DFARS to FAR (no titles)", "kev_attack": "CISA KEV to ATT&CK",
             "ics_mitigation": "ICS attacks to mitigations", "attack_nist": "ATT&CK to NIST 800-53"}
    tiers = {"T0": "random", "T3": "same section", "T4": "look-alike"}
    d = (pl.read_csv(f).filter(pl.col("method") == "auto")
         .with_columns(pl.col("dataset").replace(names).alias("pair"), pl.col("tier").replace(tiers).alias("error")))
    order = [names[k] for k in names]
    base = alt.Chart(d).encode(y=alt.Y("pair:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)))
    rule = base.mark_rule(color="#999").encode(x=alt.X("min(auc):Q", scale=alt.Scale(domain=[0.4, 1.0])), x2="max(auc):Q")
    dots = base.mark_point(filled=True, size=70).encode(
        x=alt.X("auc:Q", title="AUC (0.5 = chance)", scale=alt.Scale(domain=[0.4, 1.0])),
        color=alt.Color("version:N", title=None, scale=alt.Scale(domain=["before (main)", "with cohort clue"],
                                                                 range=["#9aa3ad", "#d98e04"])),
        tooltip=["pair", "error", "version", alt.Tooltip("auc:Q", format=".3f"), alt.Tooltip("false_alarm:Q", format=".0%")])
    return (rule + dots).properties(width=230, height=230).facet(
        column=alt.Column("error:N", title=None, sort=list(tiers.values())), spacing=10).properties(
        title="Held out, seeds 100-102: the cohort clue lifts the category-style pairs and leaves the rest alone")


def shapes_results():
    """Held-out AUC, auto with one weight per clue against auto with bendable shapes."""
    f = ROOT / "benchmarks" / "shapes" / "results.csv"
    if not f.exists():
        return alt.Chart(pl.DataFrame({"x": [0]})).mark_text(text="run benchmarks/shapes")
    names = {"nist": "NIST 800-171 to 800-53", "cftc_units": "EU to CFTC margin", "cuad": "CUAD contracts",
             "dfars_far_hard": "DFARS to FAR (no titles)", "kev_attack": "CISA KEV to ATT&CK",
             "ics_mitigation": "ICS attacks to mitigations", "attack_nist": "ATT&CK to NIST 800-53"}
    tiers = {"T0": "random", "T3": "same section", "T4": "look-alike"}
    d = (pl.read_csv(f).filter(pl.col("method") == "auto")
         .with_columns(pl.col("dataset").replace(names).alias("pair"), pl.col("tier").replace(tiers).alias("error")))
    order = [names[k] for k in names]
    base = alt.Chart(d).encode(y=alt.Y("pair:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)))
    rule = base.mark_rule(color="#999").encode(x=alt.X("min(auc):Q", scale=alt.Scale(domain=[0.6, 1.0])), x2="max(auc):Q")
    dots = base.mark_point(filled=True, size=70).encode(
        x=alt.X("auc:Q", title="AUC (0.5 = chance)", scale=alt.Scale(domain=[0.6, 1.0])),
        color=alt.Color("version:N", title=None, scale=alt.Scale(domain=["one weight per clue", "bendable shapes"],
                                                                 range=["#9aa3ad", TEAL])),
        tooltip=["pair", "error", "version", alt.Tooltip("auc:Q", format=".3f"),
                 alt.Tooltip("recall_at_flag:Q", format=".0%", title="wrong links flagged"),
                 alt.Tooltip("false_alarm:Q", format=".0%", title="right links flagged")])
    return (rule + dots).properties(width=230, height=230).facet(
        column=alt.Column("error:N", title=None, sort=list(tiers.values())), spacing=10).properties(
        title="Held out, seeds 100-102: shapes help the hardest look-alikes, cost ICS a little")


def shapes_curves():
    """The learned curve of each clue on two real pairs (EBM-style shape plots)."""
    f = ROOT / "benchmarks" / "shapes" / "curves.csv"
    if not f.exists():
        return alt.Chart(pl.DataFrame({"x": [0]})).mark_text(text="run benchmarks/shapes/curves.py")
    names = {"cuad": "CUAD contracts", "dfars_far_hard": "DFARS to FAR", "kev_attack": "CISA KEV to ATT&CK"}
    d = pl.read_csv(f).with_columns(pl.col("dataset").replace(names).alias("pair"),
                                    pl.col("clue").replace(FEAT).alias("label"))
    keep = d.group_by("label").agg(pl.col("push").max()).filter(pl.col("push") > 1e-3)["label"].to_list()
    d = d.filter(pl.col("label").is_in(keep))
    return alt.Chart(d).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("evidence:Q", title="evidence (0 = looks right, 1 = looks wrong)"),
        y=alt.Y("push:Q", title="push toward wrong (log-odds)"),
        color=alt.Color("pair:N", title=None, scale=alt.Scale(range=[AMBER, BLUE, GREEN])),
        tooltip=["pair", "label", alt.Tooltip("evidence:Q", format=".2f"), alt.Tooltip("push:Q", format=".2f")],
    ).properties(width=200, height=140).facet(facet=alt.Facet("label:N", title=None), columns=3).properties(
        title="Each clue's learned curve: flat where the clue says nothing, steep where it starts to matter")


def conformal_sets():
    """Held-out coverage of suggest()'s conformal candidate sets, and how big they are."""
    f = ROOT / "benchmarks" / "conformal_sets" / "results.csv"
    if not f.exists():
        return alt.Chart(pl.DataFrame({"x": [0]})).mark_text(text="run benchmarks/conformal_sets/run.py")
    names = {"nist": "NIST 800-171 to 800-53", "cftc_units": "EU to CFTC margin", "cuad": "CUAD contracts",
             "attack_nist": "ATT&CK to NIST 800-53", "ics_mitigation": "ICS attacks to mitigations",
             "kev_attack": "CISA KEV to ATT&CK", "dfars_far_hard": "DFARS to FAR (no titles)"}
    order = list(names.values())
    raw = pl.read_csv(f).with_columns(pl.col("pair").replace(names).alias("name"))
    for c, v in (("set_rule", "auto"), ("set_exact", False)):
        if c not in raw.columns:
            raw = raw.with_columns(pl.lit(v).alias(c))
    raw = raw.with_columns(pl.when(pl.col("set_exact")).then(pl.lit("90%, exact (set_exact)"))
                           .otherwise(pl.lit("promise ") + (pl.col("target") * 100).round(0).cast(pl.Int64).cast(pl.String)
                                      + pl.lit("%")).alias("level"))
    levels = ["promise 80%", "promise 90%", "90%, exact (set_exact)"]
    lcol = alt.Color("level:N", title=None, scale=alt.Scale(domain=levels, range=[TEAL, AMBER, BLUE]))
    d = raw.filter(pl.col("set_rule") == "auto")
    base = alt.Chart(d).encode(y=alt.Y("name:N", sort=order, title=None, axis=alt.Axis(labelLimit=240)))
    cov = base.mark_point(filled=True, size=80, opacity=0.85).encode(
        x=alt.X("coverage:Q", title="held-out clauses whose set holds the right target", scale=alt.Scale(domain=[0.6, 1.0]),
                axis=alt.Axis(format="%")),
        color=lcol, tooltip=["name", "level", alt.Tooltip("coverage:Q", format=".0%"), "median_size", "mean_size", "picked"])
    rule = alt.Chart(d.filter(~pl.col("set_exact"))).mark_rule(strokeDash=[4, 3]).encode(
        x=alt.X("target:Q", scale=alt.Scale(domain=[0.6, 1.0])), color=lcol)
    how = {"margin": "one rule for every pair", "auto": "rule picked per pair"}
    s90 = raw.filter(pl.col("set_alpha") == 0.1).with_columns(
        pl.when(pl.col("set_exact")).then(pl.lit("picked per pair, exact")).otherwise(pl.col("set_rule").replace(how)).alias("how"))
    hows = ["one rule for every pair", "rule picked per pair", "picked per pair, exact"]
    size = alt.Chart(s90).mark_bar(opacity=0.85).encode(
        y=alt.Y("name:N", sort=order, title=None, axis=None),
        x=alt.X("mean_size:Q", title="mean set size at 90% (targets to read)", scale=alt.Scale(type="symlog")),
        color=alt.Color("how:N", title=None, scale=alt.Scale(domain=hows, range=[MUTED, AMBER, BLUE])),
        yOffset=alt.YOffset("how:N", sort=hows),
        tooltip=["name", "how", alt.Tooltip("mean_size:Q", format=".1f"), "median_size", "p90_size", alt.Tooltip("coverage:Q", format=".0%")])
    return alt.hconcat((rule + cov).properties(width=260, height=260), size.properties(width=220, height=260)).resolve_scale(
        color="independent").properties(
        title="Seeds 100-104: sets near their promise (KEV 90% over 40 seeds), and short once the rule is picked per pair")

CHARTS = {"conformal-sets": conformal_sets, "explain-shapes-results": shapes_results, "explain-shapes-curves": shapes_curves, "explain-cohort": cohort_chart, "bridge-results": bridge_results, "explain-gap": gap, "explain-waterfall": waterfall, "explain-terms": terms, "explain-results": results, "explain-weights": weights}
