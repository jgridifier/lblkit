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

## What's ours

- **Adaptive false-alarm control (default, `gap_fdr="adaptive"`).** Plain Benjamini–Hochberg assumes every unlinked clause might be a forgotten link, so it spends only part of the false-alarm budget when many of them are real gaps. lblkit estimates that share (Storey's method, with the cut-off set where the proof needs it for conformal p-values) and relaxes the line by it. The 10% promise still holds (Bates et al. 2023, Theorem 3). Held out on NIST, paraphrased gaps found go from 23% to 61%, with false flags at 8% against 10.5% before.

- **When words don't help, ask the neighbours (default, `gap_statistic="auto"`).** Across domains a real partner often shares few words, so a gap and a forgotten link look the same by similarity. lblkit rehearses on your own mapping: it hides each linked clause's links in turn, scores it as a forgotten link and as a gap, and keeps whichever number tells the two apart better: similarity, or how strongly the clauses that read most like it vote for a target. Held out, contract clauses (CUAD) go from no gap calls to 65% of planted gaps found, with 1.7% of calls false; ATT&CK → 800-53 from none to 23%, with 2.4% false. NIST, ICS and DFARS keep similarity and do not move.

## The idea

Look at every clause that does have a right link, and note how alike it is to its partner. That gives you a picture of what "a real match looks like" in this pair of documents.

Now take a clause with no link, find the closest thing on the other side, and ask: does that look like a real match? If it is about as close as real matches usually are, someone probably forgot to draw the link (`missing_link`, with the candidate named). If it is far less close than almost any real match, the other side probably has nothing for it (`likely_gap`).

[[chart conformal]]

[[ref pvalue]]

## Keeping false alarms in check

Test fifty clauses and some will look strange by luck. The Benjamini–Hochberg step sorts the p-values and draws a rising line; only clauses under the line are flagged. That keeps the share of false flags near the rate you set (10% by default).

[[chart bh]]

[[ref fdp]]

### Spending the whole budget

That promise is "at most 10%", and plain Benjamini–Hochberg in fact keeps false flags at 10% times the share of tested clauses that are *not* gaps. When half the unlinked clauses really are gaps, it is holding false flags near 5% and missing gaps it could afford to call. lblkit estimates that share from the p-values themselves (Storey's estimator: a clause with a large p-value is very likely not a gap, and there are about as many of those above any cut-off as uniform p-values would give) and draws the line that much higher. The estimate is in `result.metrics["gap_null_share"]` and each finding's `evidence["null_share"]`; `gap_fdr="bh"` switches it off.

[[chart bh-adaptive]]

Held out (seeds 100–104, NIST 800-171 → 800-53, 15 planted gaps and 15 forgotten links per run):

| Wording | Gaps found (BH → adaptive) | False flags (BH → adaptive) |
|---|---|---|
| Same text | 68% → 89% | 7.3% → 6.9% |
| Paraphrased | 23% → 61% | 10.5% → 8.0% |
| Meaning-flipped decoys | 12% → 23% | 18% → 10.5% |

The estimated share of non-gaps came out at 0.52–0.56 on the plain and paraphrased runs, against a true 0.5; with decoys it was 0.80, so the method relaxes less exactly where it is less sure. Rows: `benchmarks/gap_fdr/results.csv`.

On the scoreboard's own seeds the false-flag share rises from 5–9% to 9–13%, inside its intervals, which is what spending the whole budget looks like. On the cross-domain pairs neither version calls any gap: there, a gap's closest target is as close as real matches are.

### Headings are not partners

Rulebooks are full of clauses whose content sits in their sub-clauses: a heading ("(a) Initial margin."), a lead-in ("(2) The covered swap entity has:", '"Major currencies" means:'), an empty list item ("(e) other.") or a skipped table. A short heading can share one key word with almost anything, so it used to show up as a clause's closest target, as a suggested link and as the "closer" rival that made a correct link look weak.

lblkit now marks these as stubs from the structure alone: a clause with sub-clauses whose own text is a bare title of at most six words (one phrase: "Incident Monitoring. Track and document incidents." has a sentence of its own and is not a stub), or a lead-in ending in ":" of at most twelve words, a list item with no key word of its own, and placeholders. Stubs stay linkable, but they are never a candidate, a rival or a suggestion, and they don't count when ranking a link's target. A list of short titles with no sub-clauses (a checklist's categories) has no stubs. On the EU–US paraphrased rules, 45 of 404 US clauses are stubs. NIST has no stubs. On the scoreboard, NIST look-alike detection (T4) moves down by 0.002 to 0.003 AUC, from the few words now treated as general ("has", "other", "following", "means"), and nothing else moves.
### When words don't help: asking the neighbours

On NIST 800-171 → 800-53 a forgotten link's clause still shares words with its target. On contract clauses → CUAD categories, or vulnerabilities → attack techniques, it often does not, and similarity cannot tell a gap from a forgotten link (AUC 0.45 to 0.77). The mapping itself knows more: the clauses that read most like an unlinked clause are filed somewhere, and a forgotten link's look-alikes usually point at its target.

So before testing, lblkit rehearses on your mapping. It hides the links of each credibly linked clause in turn (leave-one-out) and scores it two ways: as a forgotten link (its targets still there) and as a gap (its targets taken away). For each, it records the best similarity and the strongest vote from the ten most similar linked clauses (each vote weighted by how alike they are). Whichever number separates the two rehearsals better, by a margin of 0.02 in favour of plain similarity, is used, and the forgotten-link rehearsal scores become the reference for the p-values. The choice is in `result.metrics["gap_statistic"]` and each finding's `evidence["statistic"]`; `gap_statistic="similarity"` keeps the old test.

Held out (seeds 100–102, 3 planted runs per pair, adaptive false-alarm control in both; `benchmarks/gap_fdr/statistic.csv`):

| Pair | Chosen | Gaps found | False calls | AUC (similarity → chosen) |
|---|---|---|---|---|
| Contract clauses → CUAD | votes | 0% → 65% | – → 1.7% | 0.77 → 0.72 |
| ATT&CK → NIST 800-53 | votes | 0% → 23% | – → 2.4% | 0.45 → 0.74 |
| CVE (KEV) → ATT&CK | votes | none either way | – | 0.47 → 0.59 |
| ICS attacks → mitigations | similarity | none either way | – | 0.65 |
| DFARS → FAR | similarity | none either way | – | 0.56 |
| NIST 800-171 → 800-53 | similarity | unchanged | unchanged | unchanged |

CUAD's ranking gets slightly worse even as calls appear: the votes separate the clearest gaps sharply and the rest less well. On KEV the votes rank gaps better but not yet strongly enough to call one. The choice uses the same mapping that supplies the reference, so the 10% promise is approximate when votes are chosen; the false-call shares above are how it held.

## On the toy example

Articles 11(6) and 11(9) have no link. lblkit flags both as uncovered, but labels them `undetermined`: with only six known matches to compare against, the smallest possible p-value is 1/7, which can never clear a 10% bar. It says so in the finding rather than guessing.

<details class="math" markdown="1">
<summary>The maths, if you want it</summary>

Let c₁ … cₙ be the best similarity of each covered source clause to its linked targets (the calibration set). For an unlinked clause with best similarity b to any target:

p = (1 + #{cᵢ ≤ b}) / (n + 1)

Under the hypothesis "this clause has a real match that looks like the others", p is at least as likely to be large as small, whatever the distribution of similarities. This is split-conformal prediction.

Benjamini–Hochberg: sort the m p-values p₍₁₎ ≤ … ≤ p₍ₘ₎, find the largest k with p₍ₖ₎ ≤ k·α/m, and flag the k smallest. With α = 0.1 the expected share of false flags is at most 10% (in fact at most 10% × π₀, the share of tested clauses that are not gaps; conformal p-values are PRDS, Bates et al. 2023, Theorem 2).

Adaptive (the default): with λ = K/(n+1) for the K closest to (n+1)/2, estimate π̂₀ = (1 + #{pᵢ > λ}) / (m(1 − λ)), capped at 1, and run Benjamini–Hochberg at α/π̂₀. Bates, Candès, Lei, Romano and Sesia (Annals of Statistics, 2023, Theorem 3) show this keeps the expected share of false flags at most α for conformal p-values, given that λ is on the K/(n+1) grid.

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
- Only as good as the similarity (or the votes) under it. A decoy that shares the words fools it.
- On most cross-domain pairs it still calls no gaps: the votes rank them better, but not enough to clear the bar.
- The false-alarm promise holds when the covered clauses are a fair sample of the pair. If the drafted links are only the easy ones, real matches look closer than they should, and more clauses get flagged.

## Use it

```python
import polars as pl

result = audit("eu.md", "us.md", "mapping.csv", alpha=0.05)    # stricter: fewer, surer gaps
result.to_frame().filter(pl.col("kind") == "uncovered")
```
