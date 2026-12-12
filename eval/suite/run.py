"""Run the lblkit eval suite and draw the scoreboard.

    python -m eval.suite.run                      # everything, 3 seeds
    python -m eval.suite.run --quick              # 1 seed, no real-amendment replay (~2 min)
    python -m eval.suite.run --only redline split --seeds 5
    CFPB_REGML=/path/to/cfpb/regulations-xml python -m eval.suite.run

Writes to eval/suite/results/ (or --out): results.csv / .parquet (one row per score),
deltas.csv (each hard tier against the base tier), reproduction.csv (base tier against the
numbers already published in benchmarks/*/results.json), manifest.json (versions, seeds,
input hashes), scoreboard.html and scoreboard.png.

Rows from local-only data (the Capital One plan transcriptions) go to results_local.csv
and are left out of everything else unless --include-local is given.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from eval.suite import board as B  # noqa: E402
from eval.suite import data as D  # noqa: E402
from eval.suite import stats  # noqa: E402

COMPONENTS = ("retrieve", "verify", "uncovered", "conflict", "direction", "redline", "recovery", "split")

# headline metric per component for the chart (error rates get their own panel)
HEADLINE = {
    "retrieve": "hit@3", "verify": "auc", "uncovered": "auc", "conflict": "balanced_acc",
    "direction": "accuracy", "redline": "recall", "recovery": "recall", "split": "id_stability",
}
ERRORS = {"conflict": "false_alarm", "redline": "spurious_per_100", "recovery": "false_alarms_per_10k_words",
          "uncovered": "fdp", "verify": "ece"}

# numbers already published (and quoted in the pitch deck), to check the base tier reproduces them
REFERENCE = [
    ("verify", "nist", "T0", "lblkit_weak", "auc", 0.996, "nist_171_53/results.json e2_easy"),
    ("verify", "nist", "T3", "lblkit_weak", "auc", 0.9855, "nist_171_53/results.json e2_hard"),
    ("uncovered", "nist", "T0", "lblkit_conformal", "auc", 0.9726, "nist_171_53/results.json e1"),
    ("uncovered", "nist", "T0", "lblkit_conformal", "fdp", 0.0422, "nist_171_53/results.json e1"),
    ("retrieve", "cftc_units", "T0", "tfidf_word", "hit@1", 0.409, "cftc_eu_margin/results.json U1_align_tierA"),
    ("retrieve", "cftc_units", "T0", "tfidf_word", "hit@3", 0.591, "cftc_eu_margin/results.json U1_align_tierA"),
    ("verify", "cftc_units", "T0", "lblkit_weak", "auc", 0.781, "cftc_eu_margin/results.json U2_weak_random"),
    ("verify", "cftc_units", "T4", "lblkit_weak", "auc", 0.152, "cftc_eu_margin/results.json U2_weak_hard"),
    ("redline", "cfpb_1005", "T0", "lblkit_redline", "recall", 1.0, "redline/results/synthetic_1005.json"),
    ("redline", "cfpb_1005", "T0", "lblkit_redline", "precision", 0.991, "redline/results/cfpb_1005_txt.json (real amendments)"),
    ("redline", "cfpb_1005", "T0", "lblkit_redline", "recall@real", 0.991, "redline/results/cfpb_1005_txt.json (real amendments)"),
    ("recovery", "invented", "T0", "lblkit_recovery", "recall", 1.0, "eval/recovery/after.json synthetic 10/10"),
]


def _sha(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    except OSError:
        return None


def run_all(seeds: int, only: set[str], quick: bool, log=print) -> pl.DataFrame:
    from eval.suite import links, pairs, recovery, redline, split

    b = B.Board()
    t0 = time.time()

    def step(name, fn):
        if name not in only:
            return
        t = time.time()
        fn()
        log(f"  {name:<10} {time.time() - t:6.1f}s  ({len(b.rows)} rows so far)")

    lds = D.link_datasets()
    step("retrieve", lambda: links.retrieve(b, lds, 1))
    step("verify", lambda: (links.verify(b, lds, seeds),
                            links.verify_heldout_calibration(b, lds[0], lds[1], seeds) if len(lds) > 1 else None))
    step("uncovered", lambda: links.uncovered(b, lds, seeds))
    base, held = D.cfpb_pairs("1005"), D.cfpb_pairs("1002")
    if base is not None:
        step("conflict", lambda: pairs.conflict(b, base, held, seeds, cross=D.cftc_clause()))
        step("direction", lambda: pairs.direction(b, base, held, seeds))
    step("redline", lambda: redline.run(b, seeds, real=not quick))
    step("recovery", lambda: recovery.run(b, seeds))
    step("split", lambda: split.run(b, seeds))
    log(f"  total      {time.time() - t0:6.1f}s")
    return b.frame()


def deltas(df: pl.DataFrame) -> pl.DataFrame:
    keys = ["component", "check", "metric", "method", "dataset_root"]
    d = df.with_columns(pl.col("dataset").str.split(" ").list.first().alias("dataset_root"))
    base = (d.filter(pl.col("tier") == "T0").group_by(keys).agg(pl.col("value").first().alias("base")))
    hard = d.filter(pl.col("tier") != "T0").select(*keys, "tier", "variant", "value", "lo", "hi", "passed")
    return (hard.join(base, on=keys, how="left")
            .with_columns((pl.col("value") - pl.col("base")).alias("delta"))
            .sort("component", "metric", "method", "tier"))


def reproduction(df: pl.DataFrame) -> pl.DataFrame:
    out = []
    for comp, ds, tier, method, metric, ref, src in REFERENCE:
        m = "recall" if metric == "recall@real" else metric
        check = "real amendments" if metric in ("precision", "recall@real") else None
        sub = df.filter((pl.col("component") == comp) & pl.col("dataset").str.starts_with(ds) & (pl.col("tier") == tier)
                        & (pl.col("method") == method) & (pl.col("metric") == m))
        if comp == "redline":
            sub = sub.filter(pl.col("check") == (check or "find planted edits"))
        if sub.height == 0:
            out.append({"component": comp, "dataset": ds, "tier": tier, "method": method, "metric": metric,
                        "published": ref, "now": None, "lo": None, "hi": None, "inside_ci": None, "source": src})
            continue
        r = sub.row(0, named=True)
        out.append({"component": comp, "dataset": ds, "tier": tier, "method": method, "metric": metric,
                    "published": ref, "now": r["value"], "lo": r["lo"], "hi": r["hi"],
                    "inside_ci": bool(r["lo"] - 1e-9 <= ref <= r["hi"] + 1e-9), "source": src})
    return pl.DataFrame(out)


# the method a user gets by default, per component (the pass map shows these; baselines are in the panels)
PRIMARY = {"retrieve": ["tfidf_word"], "verify": ["lblkit_weak+context", "venn_abers(fit on nist) +context"], "uncovered": ["lblkit_conformal"],
           "conflict": ["lblkit_natlog", "lblkit_redline"], "direction": ["lblkit_natlog"], "redline": ["lblkit_redline"],
           "recovery": ["lblkit_recovery"], "split": ["lblkit_split"]}


def _clean(d: pl.DataFrame) -> pl.DataFrame:
    return d.with_columns([pl.when(pl.col(c).is_nan()).then(None).otherwise(pl.col(c)).alias(c)
                           for c in ("value", "lo", "hi", "chance")])


def scoreboard(df: pl.DataFrame, path_html: Path, path_png: Path | None = None):
    import altair as alt

    alt.data_transformers.disable_max_rows()
    df = _clean(df).with_columns(
        pl.col("dataset").str.split(" ").list.first().alias("data"),
        pl.col("gate").str.extract(r"([\d.]+)").cast(pl.Float64).alias("gate_v"),
        pl.when(pl.col("passed")).then(pl.lit("passes gate")).when(pl.col("passed").not_())
        .then(pl.lit("fails gate")).otherwise(pl.lit("no gate")).alias("verdict"))
    tip = ["check:N", "data:N", "tier:N", "variant:N", "method:N", "metric:N", alt.Tooltip("value:Q", format=".3f"),
           alt.Tooltip("lo:Q", format=".3f"), alt.Tooltip("hi:Q", format=".3f"), "n:Q", "gate:N", "verdict:N"]
    color = alt.Color("method:N", scale=alt.Scale(scheme="tableau10"), legend=alt.Legend(orient="right", title=None))

    def comp_chart(comp, metric, lower_better=False):
        d = df.filter((pl.col("component") == comp) & (pl.col("metric") == metric) & pl.col("value").is_not_null())
        if d.height == 0:
            return None
        src = alt.Data(values=d.to_dicts())
        x = alt.X("tier:O", title=None, axis=alt.Axis(labelAngle=0))
        enc = dict(x=x, xOffset="method:N", color=color)
        ci = alt.Chart(src).mark_rule(strokeWidth=2, opacity=0.55).encode(y=alt.Y("lo:Q", title=metric), y2="hi:Q", **enc)
        pt = alt.Chart(src).mark_point(filled=True, size=40).encode(y="value:Q", tooltip=tip, **enc)
        gate = alt.Chart(src).mark_rule(strokeDash=[4, 3], color="#777").encode(y="mean(gate_v):Q")
        chance = alt.Chart(src).mark_tick(color="#aaa", thickness=2, size=22).encode(x=x, y="mean(chance):Q")
        cols = max(1, d["data"].n_unique())
        return (alt.layer(ci, pt, gate, chance).properties(width=min(520, 900 // cols), height=150)
                .facet(column=alt.Column("data:N", title=None, header=alt.Header(labelFontWeight="bold")))
                .properties(title=f"{comp} · {metric}" + ("  (lower is better)" if lower_better else "")))

    pm = (df.filter(pl.col("gate").is_not_null())
          .filter(pl.struct("component", "method").map_elements(lambda r: r["method"] in PRIMARY.get(r["component"], []),
                                                                return_dtype=pl.Boolean))
          .with_columns((pl.col("component") + " · " + pl.col("metric") + " · " + pl.col("data") + " · " + pl.col("method")).alias("row"))
          .group_by("row", "tier").agg(pl.col("passed").all().alias("all"), pl.col("passed").any().alias("any"),
                                        pl.col("value").min().alias("worst"), pl.col("variant").unique().sort().str.join("; ").alias("variants"))
          .with_columns(pl.when(pl.col("all")).then(pl.lit("passes")).when(pl.col("any")).then(pl.lit("passes on some variants"))
                        .otherwise(pl.lit("fails")).alias("result")))
    heat = (alt.Chart(alt.Data(values=_clean(pm.with_columns(pl.col("worst").cast(pl.Float64).alias("value"),
                                                             pl.lit(None, pl.Float64).alias("lo"), pl.lit(None, pl.Float64).alias("hi"),
                                                             pl.lit(None, pl.Float64).alias("chance"))).to_dicts()))
            .mark_rect(stroke="white")
            .encode(x=alt.X("tier:O", title=None, axis=alt.Axis(orient="top", labelAngle=0)),
                    y=alt.Y("row:N", title=None, sort="ascending"),
                    color=alt.Color("result:N", scale=alt.Scale(domain=["passes", "passes on some variants", "fails"],
                                                                range=["#4c9a6a", "#d9b44a", "#c8553d"]),
                                    legend=alt.Legend(orient="bottom", title=None)),
                    tooltip=["row:N", "tier:N", "result:N", "variants:N"])
            .properties(width=300, title="Does the default method clear its gate? (lower CI bound; error rates: upper bound)"))
    panels = [c for c in (comp_chart(k, v) for k, v in HEADLINE.items()) if c is not None]
    panels += [c for c in (comp_chart(k, v, True) for k, v in ERRORS.items()) if c is not None]
    chart = alt.vconcat(heat, *panels).resolve_scale(color="independent").properties(title=alt.TitleParams("lblkit eval suite scoreboard", subtitle=[
        "T0 base (today's usage) · T1 surface noise · T2 wording · T3 structure · T4 adversarial · T5 held-out",
        "dot = score, line = 95% CI, dashed = gate, grey tick = chance"]))
    chart.save(str(path_html))
    if path_png is not None:
        try:
            chart.save(str(path_png), scale_factor=1.3)
        except Exception as e:  # vl-convert missing
            print(f"  (no png: {e})")


def main(argv=None):
    ap = argparse.ArgumentParser(description="lblkit eval suite")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="1 seed, skip the real-amendment replay")
    ap.add_argument("--only", nargs="*", choices=COMPONENTS, default=list(COMPONENTS))
    ap.add_argument("--cfpb", help="path to a clone of github.com/cfpb/regulations-xml (else $CFPB_REGML)")
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--include-local", action="store_true", help="keep rows from local-only data in the outputs")
    ap.add_argument("--no-png", action="store_true")
    a = ap.parse_args(argv)
    if a.cfpb:
        os.environ["CFPB_REGML"] = a.cfpb
    seeds = 1 if a.quick else a.seeds
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"lblkit eval suite: seeds={seeds}, components={' '.join(a.only)}")
    if D.cfpb_root() is None:
        print("  CFPB_REGML not set: conflict, direction, redline and split are skipped")
    df = run_all(seeds, set(a.only), a.quick)

    local = df.filter(pl.col("dataset").str.contains("local only"))
    if local.height:
        local.write_csv(out / "results_local.csv")
        if not a.include_local:
            df = df.filter(~pl.col("dataset").str.contains("local only"))
    df.write_csv(out / "results.csv")
    df.write_parquet(out / "results.parquet")
    deltas(df).write_csv(out / "deltas.csv")
    rep = reproduction(df)
    rep.write_csv(out / "reproduction.csv")

    import altair
    import numpy

    cf = D.cfpb_root()
    manifest = {
        "when": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seeds": seeds, "quick": a.quick,
        "components": a.only, "rows": df.height, "local_rows_held_back": 0 if a.include_local else local.height,
        "python": platform.python_version(), "polars": pl.__version__, "numpy": numpy.__version__,
        "altair": altair.__version__, "bootstrap": stats.N_BOOT, "gates": {f"{k[0]}.{k[1]}": v for k, v in stats.GATES.items()},
        "inputs": {
            "nist_171_53": {p.name: _sha(p) for p in sorted((ROOT / "benchmarks" / "nist_171_53" / "data").glob("*.csv"))},
            "cftc_eu_margin": {p.name: _sha(ROOT / "benchmarks" / "cftc_eu_margin" / p.name)
                               for p in (Path("gold_mapping.csv"), Path("gold_mapping_units.csv"))},
            "recovery_synthetic": {p.name: _sha(p) for p in sorted((ROOT / "tests" / "data" / "recovery").glob("plan_v*"))},
            "cfpb_regulations_xml": None if cf is None else {
                reg: sorted(p.name for p in (cf / "regulation" / reg).glob("*.xml"))[-1:] for reg in ("1002", "1005")},
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    if not a.no_png:
        scoreboard(df, out / "scoreboard.html", out / "scoreboard.png")
    else:
        scoreboard(df, out / "scoreboard.html")

    gated = df.filter(pl.col("passed").is_not_null())
    print(f"\n{df.height} scores; {gated.filter(pl.col('passed')).height}/{gated.height} gated cells pass")
    print(gated.group_by("tier").agg(pl.col("passed").mean().round(2).alias("share_passing"), pl.len().alias("cells")).sort("tier"))
    print("\nreproduction of published numbers:")
    with pl.Config(tbl_rows=40, tbl_width_chars=200, fmt_str_lengths=40):
        print(rep.select("component", "dataset", "tier", "metric", "published", pl.col("now").round(3),
                         pl.col("lo").round(3), pl.col("hi").round(3), "inside_ci"))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
