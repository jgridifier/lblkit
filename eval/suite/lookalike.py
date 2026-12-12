"""Look-alike wrong links: does mapping context fix what text similarity gets backwards?

The verify component found that on the EU-CFTC margin pair a link swapped to the most similar
wrong target scores as *more* right than the real links (AUC 0.13 to 0.15). This study scores
the fix (lblkit.gaps.context) on data it was not tuned on:

  dev    the context score's design and its one weight (W_TEXT = 0.3) were chosen on seeds 0-4,
         using NIST and the EU articles in DEV_ARTICLES only.
  test   seeds 100+ (fresh rewires), and only links whose EU article is NOT in DEV_ARTICLES
         (the rest of the mapping is still there as context; its labels are never read).
  extra  cftc_clause (the clause-level mapping) was never looked at during development.

Every verify variant is scored (T0 random, T1 noise, T2 wording, T3 same-family, T4 look-alike,
T4p look-alike + paraphrase, T0s/T4s thinned mapping, T4b look-alike drawn from the mapping's
own neighbourhood), with a stratified bootstrap 95% CI over pooled links and the spread of the
per-seed AUCs. Chance is 0.5.

    python -m eval.suite.lookalike --seeds 10        # writes results/lookalike.csv and .html/.png
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from lblkit.gaps.calibrate import auc as _auc  # noqa: E402

from eval.suite import data as D  # noqa: E402
from eval.suite import links as L  # noqa: E402
from eval.suite import stats  # noqa: E402
from eval.suite.methods import similarity  # noqa: E402

# the half of the EU articles used while developing the context score (random.Random(2026))
def dev_articles(d: D.LinkData) -> set[str]:
    arts = sorted(set(d.gold["source_id"]))
    return set(random.Random(2026).sample(arts, len(arts) // 2))


METHODS = ("lblkit_weak", "lblkit_weak+context", "lblkit_weak[char]", "lblkit_weak[char]+context", "context:colink",
           "context:ppr", "round_trip_rank", "natlog_mismatch", "1-sim:tfidf_word", "1-sim:bm25", "random")


def study(datasets: list[D.LinkData], seeds: int, seed0: int = 100, tiers=None, log=print) -> pl.DataFrame:
    rows = []
    tiers = tiers or list(L.VERIFY_TIERS)
    for d in datasets:
        held = None
        if d.name == "cftc_units":
            dev = dev_articles(d)
            held = lambda s: s not in dev  # noqa: E731
        for tk in tiers:
            surf, mode = L.VERIFY_TIERS[tk]
            pooled: dict[str, tuple[list, list]] = {}
            per_seed: dict[str, list[float]] = {}
            for seed in range(seed0, seed0 + seeds):
                rng = random.Random(seed * 17 + 1)
                src, tgt = L.surface(d, surf, seed)
                a, b = src["text"].to_list(), tgt["text"].to_list()
                Ss = {s: similarity(s, a, b) for s in ("tfidf_word", "tfidf_char", "bm25")}
                sidx = {c: i for i, c in enumerate(src["clause_id"].to_list())}
                gold = L.thin(d.gold, random.Random(seed + 99)) if tk.endswith("s") else d.gold
                mc = L._rewire(gold, tgt, d.family, rng, mode, Ss["tfidf_word"], sidx)
                keep = np.array([held(s) for s in mc["source_id"]]) if held else np.ones(mc.height, bool)
                y = (~mc["correct"]).to_numpy()[keep]
                for m, sc in L.score_links(src, tgt, mc, Ss, seed).items():
                    if m not in METHODS:
                        continue
                    sc = np.asarray(sc, float)[keep]
                    c = pooled.setdefault(m, ([], []))
                    c[0].extend(sc.tolist())
                    c[1].extend(y.tolist())
                    if y.any() and not y.all():
                        per_seed.setdefault(m, []).append(_auc(sc, y))
            for m, (sc, yy) in pooled.items():
                v, lo, hi = stats.auc_ci(sc, yy)
                ps = per_seed.get(m, [])
                rows.append({"dataset": d.name, "split": "held-out articles" if held else "all links", "tier": tk,
                             "variant": L.VARIANT[mode] + (" + paraphrase" if tk == "T4p" else "") + (" (thinned mapping)" if tk.endswith("s") else ""),
                             "method": m, "auc": v, "lo": lo, "hi": hi, "seed_sd": float(np.std(ps)) if ps else None,
                             "seeds": seeds, "n_links": len(yy), "n_wrong": int(np.sum(yy)), "chance": 0.5})
            log(f"  {d.name:<11} {tk:<4} " + "  ".join(f"{r['method']}={r['auc']:.2f}" for r in rows[-len(pooled):]
                                                   if r["method"] in ("lblkit_weak", "lblkit_weak+context")))
    return pl.DataFrame(rows)


TIER_ORDER = ["T0", "T1", "T2", "T3", "T0s", "T4", "T4p", "T4s", "T4b"]
LABELS = {"lblkit_weak": "text only (before)", "lblkit_weak+context": "text + context (after)",
          "context:colink": "context alone: co-links", "round_trip_rank": "tried: round-trip rank",
          "natlog_mismatch": "tried: natural-logic scope"}


def chart(df: pl.DataFrame, html: Path, png: Path | None = None):
    """One row per dataset: AUC by tier, before vs after, with the other signals faint behind."""
    import altair as alt

    order = list(LABELS.values())
    d = (df.filter(pl.col("method").is_in(list(LABELS)))
         .with_columns(pl.col("method").replace(LABELS).alias("signal"),
                       pl.col("dataset").replace({"nist": "NIST 171 -> 53 (one-to-one)",
                                                  "cftc_units": "EU -> CFTC articles (held-out articles)",
                                                  "cftc_clause": "EU -> CFTC clauses (one target each)"}))
         .to_pandas())
    color = alt.Color("signal:N", sort=order, title=None, legend=alt.Legend(orient="top"),
                      scale=alt.Scale(domain=order, range=["#9aa0a6", "#1a73e8", "#8ab4f8", "#e2b36b", "#d49a9a"]))
    x = alt.X("tier:N", sort=TIER_ORDER, title=None, axis=alt.Axis(labelAngle=0))
    xo = alt.XOffset("signal:N", sort=order)
    bars = alt.Chart().mark_rule(strokeWidth=2).encode(x=x, xOffset=xo, y=alt.Y("lo:Q", scale=alt.Scale(domain=[0, 1]),
                                                       title="AUC wrong vs right links"), y2="hi:Q", color=color)
    pts = alt.Chart().mark_circle(size=55, opacity=1).encode(
        x=x, xOffset=xo, y="auc:Q", color=color,
        tooltip=["dataset", "tier", "variant", "signal", alt.Tooltip("auc:Q", format=".2f"), alt.Tooltip("lo:Q", format=".2f"),
                 alt.Tooltip("hi:Q", format=".2f"), alt.Tooltip("seed_sd:Q", format=".3f"), "n_wrong", "seeds"])
    half = alt.Chart().mark_rule(strokeDash=[4, 4], color="grey").encode(y=alt.datum(0.5))
    c = (alt.layer(half, bars, pts, data=d).properties(width=620, height=150)
         .facet(row=alt.Row("dataset:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left", labelOrient="top")))
         .properties(title=alt.TitleParams("Look-alike wrong links: text similarity vs mapping context", subtitle=[
             "T0 random wrong target · T1 noise · T2 wording · T3 same section · T0s thinned mapping",
             "T4 most similar wrong target · T4p + paraphrase · T4s in a thinned mapping · T4b drawn from the mapping's neighbours",
             "dot = AUC (0.5 = chance, dashed), line = 95% CI; held-out seeds; EU articles: only those not used in development"])))
    c.save(str(html))
    if png:
        try:
            c.save(str(png), scale_factor=1.5)
        except Exception as e:  # vl-convert missing
            print(f"  (no png: {e})")


def main(argv=None):
    ap = argparse.ArgumentParser(description="held-out look-alike study")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--datasets", nargs="*", default=["nist", "cftc_units", "cftc_clause"])
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--chart-only", action="store_true", help="redraw the chart from lookalike.csv")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.chart_only:
        chart(pl.read_csv(out / "lookalike.csv"), out / "lookalike.html", out / "lookalike.png")
        return
    df = study(D.link_datasets(tuple(a.datasets)), a.seeds)
    df.write_csv(out / "lookalike.csv")
    chart(df, out / "lookalike.html", out / "lookalike.png")
    print(f"wrote {out / 'lookalike.csv'}")


if __name__ == "__main__":
    main()
