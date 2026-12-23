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

## What's ours

- **No labels needed.** Textbook calibration (Venn–Abers, isotonic, Platt) needs checked links from the pair you are auditing, and a fit from another pair does not carry over (below). `calibrate` makes known-wrong decoy links inside your own pair, scores them like your links, and reads P(wrong) from how decoy-like each link looks (a two-groups model).
- **The same learned score as the wrong-link check.** Calibrating the decoy-trained combiner instead of fixed weights cuts calibration error on four of five cross-domain pairs (CVE → ATT&CK 0.21 → 0.10 at random errors, 0.25 → 0.07 at look-alikes). It is worse on ICS random errors (0.18 → 0.26); the table below has every cell.
- **"Confirmed right" means it beat a look-alike.** The confirmation test compares each link with the hardest wrong links lblkit can make, not random ones. Planted look-alike errors labelled "confirmed right" fall from 97% to 31% on CUAD and from 86% to 22% on ICS, at the cost of fewer right links confirmed.
- **Labels, when you have them, sharpen it.** A few checked links bend the probability to them and give the mapping's error rate a prediction-powered confidence interval (`metrics["error_rate_ppi"]`).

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

## Without labels: decoys from your own mapping

`lblkit.calib.calibrate` needs no checked links. It makes known-wrong decoy links inside the pair you are auditing, scores them the way it scores your links, and reads P(wrong) from how decoy-like each link looks (a two-groups model). Since the probability is built on the pair itself, nothing has to carry over from another pair.

By default it now uses the same learned combiner as the wrong-link score (`combine="auto"`): where the combiner tells decoys from your links clearly better than the fixed weights, links and decoys are scored with it. Calibration error (ECE, lower is better; the gate is 0.10), with 10% of links made wrong at random (T0) or swapped for look-alikes (T4), held-out seeds:

| pair | T0 before → now | T4 before → now |
|---|---|---|
| ATT&CK → 800-53 | 0.040 → **0.016** | 0.062 → **0.032** |
| CVE (KEV) → ATT&CK | 0.208 → **0.095** | 0.254 → **0.069** |
| contract clauses → CUAD | 0.185 → **0.104** | 0.210 → **0.178** |
| ICS attacks → mitigations | 0.182 → 0.260 (worse) | 0.173 → **0.069** |
| DFARS → FAR (no titles) | 0.018 → **0.010** | 0.100 → 0.100 |
| NIST, EU–US | unchanged (the fixed weights are kept) | unchanged |

The ICS random-error cell gets worse: it overestimates the share of wrong links there (38% against a true 10%). Look-alike probabilities on DFARS and NIST stay poor because neither score separates those look-alikes well. Rows: `benchmarks/explain/calib_results.csv`.

```python
from lblkit.calib import calibrate

res = calibrate("eu.md", "us.md", "mapping.csv")     # P(wrong) per link, no labels
res.summary["estimated_wrong_share"], res.params["combine_used"]
calibrate("eu.md", "us.md", "mapping.csv", confirm_against="random")  # the old, looser "confirmed right"
```

### What "confirmed right" means

Each link also gets a label: `confirmed right`, `likely wrong` or `unsure`. "Confirmed right" is a test: the link scores lower than wrong links do, after a Benjamini–Hochberg step at 10%. The question is *which* wrong links. Tested against random decoys, a look-alike wrong link (the most similar wrong target) easily scores lower than a random one, so it was confirmed: on EU–US and NIST look-alikes, every planted wrong link came back "confirmed right".

So by default (`confirm_against="near"`), lblkit now tests each link against look-alike decoys, the hardest wrong links it can make, whatever decoys the probability itself was fitted on. A confirmation then means "this beats a plausible wrong target", not just "this beats a random one". `confirm_against="random"` gives the old label. Held out (seeds 100–102, 10% of links planted wrong; `benchmarks/calib_confirm/results.csv`):

| pair | wrong links labelled "confirmed right", random → look-alike decoys | right links confirmed |
|---|---|---|
| NIST, random errors | 44% → **0%** | 100% → 86% |
| EU–US, random errors | 20% → **7%** | 100% → 97% |
| CUAD, random / look-alike errors | 39% → **3%** / 97% → **31%** | 97% → 63% / 99% → 57% |
| CVE (KEV), random / look-alike | 14% → **3%** / 67% → **18%** | 88% → 72% / 93% → 70% |
| ICS, random / look-alike | 45% → **6%** / 86% → **22%** | 92% → 57% / 97% → 57% |
| NIST, EU–US look-alikes | 100% → 87% / 100% → 89% | 100% → 92% / 100% → 100% |
| ATT&CK → 800-53 | unchanged (12% / 68%) | unchanged |

The cost is fewer confirmations: more right links come back `unsure` rather than confirmed. On NIST and EU–US look-alikes the label still confirms most planted errors: there the score ranks a look-alike wrong target close to the right one, so no choice of decoys can separate them. Read `confirmed right` on those pairs as "no sign of a problem", not as proof.

## What this means for you

If you can, fit on 30 to 50 checked links from the pair you are auditing. Do not reuse a fit from another pair. Without checked links, use `calibrate`, and treat its estimated share of wrong links as a rough figure.

## Use it

```python
import polars as pl

result = audit("eu.md", "us.md", "mapping.csv", labelled="checked_links.csv")
# checked_links.csv: source_id, target_id, correct (true/false)
result.to_frame().filter(pl.col("calibrated"))
```
