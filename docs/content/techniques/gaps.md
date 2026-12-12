---
title: Gaps
kicker: technique · uncovered
order: 3
tool: lblkit gaps · uncovered
answers: Which clauses have no real partner on the other side, and how sure can we be?
status: tested
color: amber
plugins: tfidf_word
dek: A clause with no link might be a real gap, or a link someone forgot to draw. lblkit tells the two apart by comparing it with clauses we know are covered, and it keeps its false alarms to a rate you choose.
---

## The idea

Look at every clause that does have a right link, and note how alike it is to its partner. That gives you a picture of what "a real match looks like" in this pair of documents.

Now take a clause with no link, find the closest thing on the other side, and ask: does that look like a real match? If it is about as close as real matches usually are, someone probably forgot to draw the link (`missing_link`, with the candidate named). If it is far less close than almost any real match, the other side probably has nothing for it (`likely_gap`).

[[chart conformal]]

[[ref pvalue]]

## Keeping false alarms in check

Test fifty clauses and some will look strange by luck. The Benjamini–Hochberg step sorts the p-values and draws a rising line; only clauses under the line are flagged. That keeps the share of false flags near the rate you set (10% by default).

[[chart bh]]

[[ref fdp]]

## On the toy example

Articles 11(6) and 11(9) have no link. lblkit flags both as uncovered, but labels them `undetermined`: with only six known matches to compare against, the smallest possible p-value is 1/7, which can never clear a 10% bar. It says so in the finding rather than guessing.

<details class="math" markdown="1">
<summary>The maths, if you want it</summary>

Let c₁ … cₙ be the best similarity of each covered source clause to its linked targets (the calibration set). For an unlinked clause with best similarity b to any target:

p = (1 + #{cᵢ ≤ b}) / (n + 1)

Under the hypothesis "this clause has a real match that looks like the others", p is at least as likely to be large as small, whatever the distribution of similarities. This is split-conformal prediction.

Benjamini–Hochberg: sort the m p-values p₍₁₎ ≤ … ≤ p₍ₘ₎, find the largest k with p₍ₖ₎ ≤ k·α/m, and flag the k smallest. With α = 0.1 the expected share of false flags is at most 10%.

Because p ≥ 1/(n+1), nothing can be flagged when 1/(n+1) > α, that is, with fewer than 9 known matches at α = 0.1.

</details>

## How we know it works

We delete the links of some clauses that really were covered, and also delete the targets of others so they become real gaps. A good method ranks the real gaps above the clauses that only lost their link (AUC), and when it flags, few flags are false (FDP). At T4 the deleted targets are replaced with decoys that read alike but mean the opposite.

[[evidence component=uncovered metric=auc methods=lblkit_conformal,1-max_sim:tfidf_word]]

[[evidence component=uncovered metric=fdp methods=lblkit_conformal]]

What the charts say:

- **On NIST it ranks gaps well**, [[num uncovered nist T0 lblkit_conformal auc]] at the base tier, and keeps false flags at [[num uncovered nist T0 lblkit_conformal fdp]].
- **Decoys hurt.** At T4 the AUC drops to [[num uncovered nist T4 lblkit_conformal auc]] and the false-flag share rises to [[num uncovered nist T4 lblkit_conformal fdp]], above the 10% target, because a decoy looks like a match to a word-based similarity.
- **On the EU–US articles it ranks but does not flag.** AUC is [[num uncovered cftc_units T0 lblkit_conformal auc]], but the words differ so much between the two rulebooks that no clause clears the bar for `likely_gap`. Every unlinked clause comes back as `missing_link` or `undetermined`.

## Limits

- Needs at least 9 known matches at the default 10% rate, and works better with dozens.
- Only as good as the similarity under it. A decoy that shares the words fools it.
- The false-alarm promise holds when the covered clauses are a fair sample of the pair. If the drafted links are only the easy ones, real matches look closer than they should, and more clauses get flagged.

## Use it

```python
import polars as pl

result = audit("eu.md", "us.md", "mapping.csv", alpha=0.05)    # stricter: fewer, surer gaps
result.to_frame().filter(pl.col("kind") == "uncovered")
```
