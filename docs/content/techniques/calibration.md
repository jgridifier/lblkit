---
title: Calibration
kicker: technique · Venn–Abers
order: 6
tool: lblkit gaps · labelled=
answers: When the tool says 70% likely wrong, is it right about 70% of the time?
status: tested
color: green
plugins: venn_abers
dek: The wrong-link score is good at ranking but is not a probability. Given some links you have already checked, Venn–Abers turns it into one, with a range that says how much the evidence allows.
---

## The idea

A score of 0.8 means "worse than a 0.4", not "80% likely wrong". To turn scores into probabilities you need examples: links someone checked, each marked right or wrong. Then you can ask, among checked links that scored about 0.8, what share were wrong?

Venn–Abers does that carefully. For a new link, it fits the score-to-probability curve twice: once pretending the new link is wrong, once pretending it is right. You get two probabilities. Their gap is honest about how much your examples can tell you; with few examples near that score, the gap is wide.

[[fig venn]]

[[ref calibration]]

[[ref isotonic]]

<details class="math" markdown="1">
<summary>The maths, if you want it</summary>

Given labelled scores (s₁, y₁) … (sₙ, yₙ) and a new score s, fit isotonic regression on the n+1 points with the new label set to 0, read off p₀ at s; refit with it set to 1, read off p₁. The interval [p₀, p₁] contains a calibrated probability under the assumption that the new link is exchangeable with the labelled ones. A single estimate is p₁ / (1 − p₀ + p₁).

The guarantee rests on that exchangeability: the new links must come from the same process as the labelled ones.

</details>

## How we know it works, and where it does not

We fit on labelled links and measure calibration error (ECE) on new ones. The held-out tier (T5) asks the real question: fit on one pair of documents, use on another.

[[evidence component=verify metric=ece tiers=T5 variants=all]]

[[ref ece]]

What the chart says:

- **Fitted on the same pair, it is well calibrated.** Fitted on EU–US labels and scored on other EU–US links, the error is [[num verify cftc_units T5 "venn_abers(fit on cftc_units)" ece variant="other draws"]].
- **Fitted on another pair, it is badly off.** Fitted on NIST and used on EU–US, the error is [[num verify cftc_units T5 "venn_abers(fit on nist)" ece variant="calibrated on nist"]], several times the 0.10 gate and close to using no calibration at all ([[num verify cftc_units T5 "raw weak score" ece variant="no calibration"]]). The two pairs have different score distributions, so "a 0.8 on NIST" and "a 0.8 on EU–US" mean different things.
- **Mapping context does not fix this.** The rows marked "+context" are no better across pairs.

## What this means for you

Fit on 30 to 50 checked links from the pair you are auditing. Do not reuse a fit from another pair. We are working on methods that carry over between pairs; they will appear as new rows on this chart.

## Use it

```python
import polars as pl

result = audit("eu.md", "us.md", "mapping.csv", labelled="checked_links.csv")
# checked_links.csv: source_id, target_id, correct (true/false)
result.to_frame().filter(pl.col("calibrated"))
```
