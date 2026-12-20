"""Merge the parts written by run.py / suite.py into one results folder and build the leaderboard.

    python benchmarks/cross_domain/summarize.py [results_dir]     # default: benchmarks/cross_domain/results

results.csv       every scored row (board schema)
headline.csv      today's default on each pair and tier, next to NIST and EU-CFTC (the familiar pairs)
vs_default.csv    every other method against today's default in the same cell: difference (signed so
                  that positive is better) and whether the two 95% intervals are apart
leaderboard.csv   one row per (task, tier group, method): mean over the new pairs' cells, with a 95%
                  bootstrap interval over cells, wins and losses against the default, and run time
leaderboard.html  the same, as a page
ot.csv, gw.csv, recapture.csv   the harnesses of the "other" kind, as their own summaries
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# today's default for each component, and its headline metric
DEFAULT = {"retrieve": ("tfidf_word", "hit@3"), "verify": ("lblkit_weak+context", "auc"),
           "uncovered": ("lblkit_conformal", "auc")}
FAMILIAR = ("nist", "cftc_units")
ORDER = ["nist", "cftc_units", "attack_nist", "kev_attack", "ics_mitigation", "dfars_far", "dfars_far_hard", "cuad"]
# leaderboard tasks: (component, metric, check, label, higher is better)
TASKS = [
    ("retrieve", "hit@3", None, "find the right target (hit@3)", True),
    ("verify", "auc", "flag wrong links", "flag wrong links (AUC)", True),
    ("uncovered", "auc", "gap vs missing link", "tell real gaps from missing links (AUC)", True),
    ("verify", "ece", "calibrated wrong-link probability", "calibrated probability (ECE, lower is better)", False),
]
GROUPS = {"T0": "base", "T1": "meaning kept", "T2": "meaning kept", "T3": "meaning kept", "T4": "adversarial",
          "R1": "real hard cases", "R2": "real hard cases", "T5": "other corpus"}
GROUP_ORDER = ["base", "meaning kept", "adversarial", "real hard cases", "other corpus"]
DEFAULT_ECE = "venn_abers(fit on nist) +context"  # what a user gets today: calibration fitted on NIST


def _variant(v: str) -> str:
    """score.py labels verify rows 'T4p: lookalike'; links.verify labels the same cell in words."""
    from eval.suite import links as L

    m = re.fullmatch(r"(T\w+): (\w+)", v or "")
    if not m:
        return v
    return L.VARIANT[m[2]] + (" + paraphrased target" if m[1] == "T4p" else "")


def load(parts: Path) -> pl.DataFrame:
    sys.path.insert(0, str(ROOT))
    fs = sorted(parts.glob("core_*.parquet")) + sorted(parts.glob("method_*.parquet"))
    df = pl.concat([pl.read_parquet(f) for f in fs], how="vertical_relaxed")
    df = df.with_columns(pl.col("variant").fill_null("").map_elements(_variant, return_dtype=pl.String))
    # method runs repeat the default's rows for their own cards: keep one copy of each cell
    return df.unique(["component", "check", "dataset", "tier", "variant", "method", "metric"], keep="first", maintain_order=True)


def headline(df: pl.DataFrame) -> pl.DataFrame:
    suite = pl.read_csv(ROOT / "eval" / "suite" / "results" / "results.csv").with_columns(pl.col("variant").fill_null(""))
    rows = []
    for comp, (m, metric) in DEFAULT.items():
        for src, frame in (("suite", suite.filter(pl.col("dataset").is_in(FAMILIAR))), ("new", df)):
            f = frame.filter((pl.col("component") == comp) & (pl.col("method") == m) & (pl.col("metric") == metric))
            if comp == "verify":  # one row per tier: the base variant of each tier
                f = f.filter(~pl.col("variant").str.contains("thinned|paraphrased target|neighbours"))
            if comp == "uncovered":
                f = f.filter(pl.col("check") == "gap vs missing link")
            for r in f.iter_rows(named=True):
                rows.append({"component": comp, "metric": metric, "method": m, "dataset": r["dataset"], "tier": r["tier"],
                             "variant": r["variant"] or "", "value": r["value"], "lo": r["lo"], "hi": r["hi"],
                             "chance": r["chance"], "n": r["n"], "familiar": src == "suite"})
    out = pl.DataFrame(rows).unique(["component", "dataset", "tier", "variant"], keep="first")
    return out.sort("component", pl.col("dataset").replace_strict({d: i for i, d in enumerate(ORDER)}, default=99), "tier")


def vs_default(df: pl.DataFrame) -> pl.DataFrame:
    keys = ["component", "check", "dataset", "tier", "variant", "metric"]
    base = pl.concat([df.filter((pl.col("component") == c) & (pl.col("method") == m)) for c, (m, _) in DEFAULT.items()])
    base = base.select(*keys, pl.col("value").alias("default"), pl.col("lo").alias("d_lo"), pl.col("hi").alias("d_hi"))
    j = df.join(base, on=keys, how="inner").filter(~pl.col("method").is_in([v[0] for v in DEFAULT.values()]))
    sign = pl.when(pl.col("metric").is_in(["ece", "fdp"])).then(-1.0).otherwise(1.0)
    j = j.with_columns(((pl.col("value") - pl.col("default")) * sign).alias("diff"),
                       ((pl.col("lo") > pl.col("d_hi")) | (pl.col("hi") < pl.col("d_lo"))).alias("separated"))
    return j.select(*keys, "method", "value", "lo", "hi", "default", "d_lo", "d_hi", "diff", "separated", "n") \
        .sort("component", "dataset", "tier", "diff", descending=[False, False, False, True])


def _boot_mean(x: np.ndarray, rng, n=2000) -> tuple[float, float, float]:
    if len(x) == 1:
        return float(x[0]), float("nan"), float("nan")
    b = rng.choice(x, (n, len(x))).mean(1)
    return float(x.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def leaderboard(df: pl.DataFrame, jobs: pl.DataFrame | None) -> pl.DataFrame:
    """Macro average over the new pairs' cells. A cell is one (pair, tier, variant); a method is
    scored only on the cells it ran on, and 'cells' and 'pairs' say how many that was."""
    rng = np.random.default_rng(0)
    new = df.filter(~pl.col("dataset").is_in(list(FAMILIAR)) & pl.col("value").is_not_nan() & (pl.col("n") > 0))
    rows = []
    for comp, metric, check, label, hib in TASKS:
        f = new.filter((pl.col("component") == comp) & (pl.col("metric") == metric))
        if check:
            f = f.filter(pl.col("check") == check)
        if metric == "ece":  # the leaderboard asks how calibration travels: drop in-domain contrasts
            f = f.filter(~pl.col("variant").str.contains("in-domain") & (~pl.col("method").str.contains("fit on") | pl.col("method").str.contains("fit on nist")))
        f = f.with_columns(pl.col("tier").replace_strict(GROUPS, default="other").alias("group"))
        dm = DEFAULT_ECE if metric == "ece" else DEFAULT[comp][0]
        for (method,), g in f.group_by("method"):
            for grp in GROUP_ORDER:
                c = g.filter(pl.col("group") == grp)
                if c.height == 0:
                    continue
                v, lo, hi = _boot_mean(c["value"].to_numpy(), rng)
                win = loss = None
                if method != dm:
                    k = ["check", "dataset", "tier", "variant"]
                    b = f.filter((pl.col("method") == dm) & (pl.col("group") == grp)).select(*k, pl.col("lo").alias("blo"), pl.col("hi").alias("bhi"))
                    jj = c.join(b, on=k)
                    if jj.height:
                        up, down = int((jj["lo"] > jj["bhi"]).sum()), int((jj["hi"] < jj["blo"]).sum())
                        win, loss = (up, down) if hib else (down, up)
                rows.append({"task": label, "group": grp, "method": method, "score": v, "lo": lo, "hi": hi,
                             "cells": c.height, "pairs": c["dataset"].n_unique(), "is_default": method == dm,
                             "beats_default": win, "loses_to_default": loss, "higher_is_better": hib})
    lb = pl.DataFrame(rows)
    if jobs is not None and jobs.height:
        t = jobs.filter(pl.col("part") == "methods").group_by("method").agg(
            pl.col("seconds").sum().alias("seconds"), (pl.col("status") == "over budget").sum().alias("over_budget"))
        lb = lb.join(t, on="method", how="left")
    order = {g: i for i, g in enumerate(GROUP_ORDER)}
    tasks = {t[3]: i for i, t in enumerate(TASKS)}
    return lb.with_columns(pl.col("group").replace_strict(order).alias("_g"), pl.col("task").replace_strict(tasks).alias("_t"),
                           pl.when(pl.col("higher_is_better")).then(-pl.col("score")).otherwise(pl.col("score")).alias("_s")) \
        .sort("_t", "_g", "_s").drop("_t", "_g", "_s")


def page(lb: pl.DataFrame, jobs: pl.DataFrame | None) -> str:
    def cell(r):
        ci = "" if r["lo"] != r["lo"] else f' <span class="ci">[{r["lo"]:.2f}, {r["hi"]:.2f}]</span>'
        return f'<b>{r["score"]:.2f}</b>{ci}'

    out = ['<!doctype html><meta charset="utf-8"><title>lblkit cross-domain leaderboard</title>',
           "<style>body{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#1c150d}"
           "table{border-collapse:collapse;margin:.4rem 0 1.6rem;font-size:.9rem}td,th{border-bottom:1px solid #ddd;padding:.3rem .6rem;text-align:left}"
           "tr.def{background:#fbe5c8}.ci{color:#777;font-size:.8rem}.w{color:#2a7a1d}.l{color:#b23a20}</style>",
           "<h1>lblkit cross-domain leaderboard</h1><p>Mean over the held-out pairs' cells in each tier group, with a 95% "
           "bootstrap interval over cells. Amber is today's default. Better and worse count cells where the two 95% intervals "
           "are apart. A method is scored only on the cells it ran on.</p>"]
    for task in lb["task"].unique(maintain_order=True):
        t = lb.filter(pl.col("task") == task)
        out.append(f"<h2>{html.escape(task)}</h2>")
        for grp in GROUP_ORDER:
            g = t.filter(pl.col("group") == grp)
            if g.height == 0:
                continue
            out.append(f"<h3>{grp}</h3><table><tr><th>method</th><th>score</th><th>cells</th><th>pairs</th><th>vs default</th></tr>")
            for r in g.iter_rows(named=True):
                vs = "" if r["beats_default"] is None else f'<span class="w">{r["beats_default"]} better</span> · <span class="l">{r["loses_to_default"]} worse</span>'
                out.append(f'<tr class="{"def" if r["is_default"] else ""}"><td>{html.escape(r["method"])}</td><td>{cell(r)}</td>'
                           f'<td>{r["cells"]}</td><td>{r["pairs"]}</td><td>{vs}</td></tr>')
            out.append("</table>")
    if jobs is not None and jobs.height:
        out.append("<h2>Run time</h2><table><tr><th>job</th><th>pair</th><th>minutes</th><th>status</th></tr>")
        for r in jobs.sort("seconds", descending=True).iter_rows(named=True):
            out.append(f'<tr><td>{html.escape(str(r["method"]))}</td><td>{r["pair"]}</td><td>{r["seconds"] / 60:.1f}</td><td>{r["status"]}</td></tr>')
        out.append("</table>")
    return "\n".join(out)


def main(res: Path | str | None = None):
    res = Path(res) if res else HERE / "results"
    parts = res / "parts"
    df = load(parts)
    df.write_csv(res / "results.csv")
    headline(df).write_csv(res / "headline.csv")
    vs_default(df).write_csv(res / "vs_default.csv")
    jobs = pl.read_csv(res / "jobs.csv") if (res / "jobs.csv").exists() else None
    lb = leaderboard(df, jobs)
    lb.write_csv(res / "leaderboard.csv")
    (res / "leaderboard.html").write_text(page(lb, jobs), encoding="utf-8")
    for kind in ("ot", "gw", "recapture"):
        fs = sorted(parts.glob(f"{kind}*.parquet"))
        if fs:
            pl.concat([pl.read_parquet(f) for f in fs], how="diagonal_relaxed").write_csv(res / f"{kind}.csv")
    with pl.Config(tbl_rows=200, tbl_width_chars=200, fmt_str_lengths=50):
        print(lb.select("task", "group", "method", "score", "lo", "hi", "cells", "pairs", "beats_default", "loses_to_default"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
