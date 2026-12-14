"""Before/after charts for the recovery false-alarm work (Altair + Polars).

Writes eval/recovery/false_alarms.html (and .png when vl-convert is installed):
  left:  false alarms per 10,000 words on unchanged-but-disturbed copies, by eval tier
  right: the run-once held-out sentence pairs, wrongly flagged vs real changes caught
Run: python3 eval/recovery/charts.py
"""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import polars as pl

HERE = Path(__file__).resolve().parent
BEFORE, AFTER = "#9b8a6f", "#1f9e8e"

# false alarms per 10k words, lblkit_recovery, before = main 8dd27d7, after = this branch
# (from eval/suite/results/results.csv before and after this change)
TIERS = pl.DataFrame({
    "tier": ["T1 OCR noise", "T2 reworded", "T3 shuffled", "T4 figures restated"] * 2,
    "when": ["before"] * 4 + ["after"] * 4,
    "per_10k": [61.2, 315.0, 0.0, 157.5, 17.5, 26.2, 0.0, 0.0],
})


def heldout() -> pl.DataFrame:
    d = json.loads((HERE / "heldout_results.json").read_text())["set2_run_once"]
    rows = []
    for when in ("before", "after"):
        r = d[when]
        rows += [{"what": "same meaning, wrongly flagged", "when": when, "share": r["same_flagged"] / r["same_n"],
                  "label": f"{r['same_flagged']}/{r['same_n']}"},
                 {"what": "real change, caught", "when": when, "share": r["changed_caught"] / r["changed_n"],
                  "label": f"{r['changed_caught']}/{r['changed_n']}"}]
    return pl.DataFrame(rows)


def chart() -> alt.VConcatChart:
    color = alt.Color("when:N", scale=alt.Scale(domain=["before", "after"], range=[BEFORE, AFTER]), title=None)
    left = alt.Chart(TIERS).mark_bar().encode(
        y=alt.Y("tier:N", title=None, sort=None), yOffset=alt.YOffset("when:N", sort=["before", "after"]),
        x=alt.X("per_10k:Q", title="false alarms per 10,000 words (lower is better)"), color=color,
        tooltip=["tier", "when", "per_10k"],
    ).properties(width=380, height=200, title="Unchanged plan, disturbed copy")
    h = heldout()
    base = alt.Chart(h).encode(
        y=alt.Y("what:N", title=None, sort=None), yOffset=alt.YOffset("when:N", sort=["before", "after"]),
        x=alt.X("share:Q", title="share of held-out pairs", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
    )
    right = (base.mark_bar().encode(color=color, tooltip=["what", "when", "label"])
             + base.mark_text(align="left", dx=4).encode(text="label:N")).properties(
        width=380, height=120, title="Held-out sentence pairs (frozen first, run once)")
    return alt.vconcat(left, right).configure_view(stroke=None).configure_axis(grid=False)


if __name__ == "__main__":
    c = chart()
    c.save(HERE / "false_alarms.html")
    try:
        c.save(HERE / "false_alarms.png", scale_factor=2)
    except Exception as e:  # vl-convert not installed
        print("png skipped:", type(e).__name__)
    print("wrote", HERE / "false_alarms.html")
