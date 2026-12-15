---
title: Gaps nobody found
kicker: technique · coverage
order: 13
tool: lblkit.judges · estimate, estimate_missed
answers: After several agents and reviewers have hunted for gaps in a mapping, how many gaps are still out there that none of them found?
status: tested
color: green
plugins: capture_recapture
dek: Borrowed from ecology, where it counts fish nobody caught. How much the finders' lists overlap says how many gaps are left. lblkit models finders that share blind spots instead of assuming they are independent, and checks itself on gaps you plant.
---

## The question

Every other check in lblkit tells you about the gaps it found. None of them tells you how many it missed. That is the number a reviewer actually wants before signing off: "we found 40 gaps, and there are probably 6 to 15 more" is a different conversation from "we found 40 gaps".

Ecologists have answered this question for a century. To count fish in a pond you cannot see, net some, tag them, net again, and count how many of the second catch are tagged. If half of them are, the first net caught about half the pond.

[[fig cr-ponds]]

In a mapping review the nets are whatever hunts for gaps: several AI agents, a similarity score, a human reviewer. Each one hands in a list. Nothing else is needed.

## Why the textbook version fails here

The fish formula assumes the nets are independent: being caught once does not change your odds of being caught again. Gap finders break that in two ways you already met on the [judges page](judges.html):

- **Echo families.** Agents built on the same model miss the same subtle gaps. They agree a lot, so the overlap looks high and the estimate comes out too low.
- **Some gaps are just harder.** A gap hidden in a cross-reference is missed by everyone. That too inflates the overlap.

[[fig cr-echo]]

An estimate that is too low is the dangerous direction: it tells you the review is done when it is not.

## How lblkit counts them

Three ideas, all old, put together:

1. **Model who finds what, with dependence built in.** For k finders there are 2<sup>k</sup> patterns of found/not found. A log-linear model (Fienberg 1972) fits how often each pattern occurs, with a term for every pair of finders that lean on each other and a term for gaps that are hard for everyone (Darroch 1993). The pattern "found by nobody" is the one cell you cannot see, and the model predicts it.
2. **Plant gaps you know about** (Mills 1972, from software testing). Delete a few targets the mapping relies on and let the finders loose. You know how many planted gaps there are, so you can see how many each finder misses, and which finders catch the same ones far more often than chance (a Fisher test with Benjamini–Hochberg, as for judges).
3. **Do not pick one model.** Several models fit the patterns about equally well and disagree about the hidden cell. lblkit fits them all, weights them by AIC and reports an interval wide enough to cover the ones that fit (Buckland 1997).

[[fig cr-seeds]]

<details class="math" markdown="1">
<summary>The maths, if you want it</summary>

Finders j = 1…k. Each found gap has a history ω ∈ {0,1}<sup>k</sup>, and n<sub>ω</sub> counts gaps with history ω. The unseen count is n<sub>0</sub>.

**Log-linear model.** log E[n<sub>ω</sub>] = μ + Σ<sub>j</sub> β<sub>j</sub> ω<sub>j</sub> + Σ<sub>(j,l) ∈ P</sub> γ<sub>jl</sub> ω<sub>j</sub> ω<sub>l</sub> + δ<sub>2</sub> C(|ω|, 2) + δ<sub>3</sub> C(|ω|, 3)

fitted by Poisson IRLS on the observed cells. P is the set of dependent pairs; the δ terms are Darroch's heterogeneity terms (gaps vary in how hard they are). The estimate of the missed gaps is n̂<sub>0</sub> = exp(μ̂).

**Planted gaps.** The planted histories are fitted jointly with the natural ones. The pair and heterogeneity terms are shared, the intercepts are separate, and the finders' main effects are shared or separate as AIC prefers. For the planted gaps the unseen cell is known, so it is fitted rather than predicted: that is what pins down γ and δ, which are otherwise barely identified.

**Which pairs.** Pairs flagged by the co-detection test on planted gaps, plus any you name, plus forward selection by AIC (each added pair must lower AIC by 2).

**Interval.** For each candidate model, a profile-likelihood interval for n<sub>0</sub> (Cormack 1992). The reported interval is the AIC-weighted 2.5% and 97.5% quantiles of the candidates' bounds, so it covers model uncertainty as well as sampling noise.

Baselines on this page: Chapman (two finders), Chao2 (a lower bound for incidence data, bias-corrected, log-normal interval), the independence model M<sub>t</sub>, and Mills' seed ratio (missed natural ÷ found natural = missed seeds ÷ found seeds).

</details>

## What we measured

Two kinds of test. Every number is from test seeds; nothing was tuned on them.

**Simulated finder panels**, where the true number of gaps is known: 120 gaps, five finders, and six ways for the finders to behave, from all independent to a mix of echo families and rubber stamps. Each runs with no planted gaps, 30 planted gaps, and 30 planted gaps that are easier to find than the real ones (the realistic failure: what you plant is never quite like what you missed).

[[chart cr-coverage]]

**Real rulebooks.** In NIST 800-171 → 800-53 and the CFTC → EU margin pairs, a share of sources lose their targets (real gaps), and five text scores act as the finders: two TF-IDF variants, BM25, compression distance and transport. Each flags the 40% of unlinked sources it likes least.

[[chart cr-error]]

- **On simulated panels its interval holds where the textbook ones slip.** With 30 planted gaps, lblkit's 95% interval held the truth in [[crnum coverage capture_recapture mixed "30 seeds" ci=no]] of mixed panels and [[crnum coverage capture_recapture specialists "30 seeds" ci=no]] of specialist panels, against [[crnum coverage Chao2 mixed "30 seeds" ci=no]] and [[crnum coverage Chao2 specialists "30 seeds" ci=no]] for Chao2. The independence model held it in [[crnum coverage "Mt (independent finders)" mixed "30 seeds" ci=no]] of mixed panels: assuming independence is not a small error.
- **It beats Mills' seed ratio when the planted gaps are easier than the real ones.** That is the realistic case. On echo-family panels with easier seeds, lblkit held [[crnum coverage capture_recapture agent_family "30 easier seeds" ci=no]] and Mills [[crnum coverage "Mills (seed ratio)" agent_family "30 easier seeds" ci=no]]. When planted gaps look exactly like real ones, Mills is about as good and simpler.
- **The price is width.** lblkit's intervals are wider than Chao2's (on mixed panels with seeds, [[crnum width capture_recapture mixed "30 seeds" ci=no]] of the true total against [[crnum width Chao2 mixed "30 seeds" ci=no]]). Chao2 is narrow partly because it is wrong more often.
- **On real rulebooks, plant gaps.** On the CFTC → EU clauses with planted gaps, lblkit's interval held in [[crnum coverage capture_recapture cftc_clause "T0, seeded" kind=documents ci=no]] of runs with an error of [[crnum rel_error capture_recapture cftc_clause "T0, seeded" kind=documents ci=no]] of the total; Chao2 held in [[crnum coverage Chao2 cftc_clause "T0, seeded" kind=documents ci=no]], because five text scores share their blind spots. Without planted gaps lblkit held in only [[crnum coverage capture_recapture cftc_clause "T0, no seeds" kind=documents ci=no]], and on NIST look-alikes [[crnum coverage capture_recapture nist "T4, no seeds" kind=documents ci=no]].
- **Small counts defeat it.** On the CFTC → EU units only about five gaps are planted per run, and every estimate is poor: lblkit held in [[crnum coverage capture_recapture cftc_units "T0, seeded" kind=documents ci=no]] of runs and was off by [[crnum rel_error capture_recapture cftc_units "T0, seeded" kind=documents ci=no]] on average. It now says so in its notes whenever fewer than 20 gaps were found.
- These document results use 10 seeds each, so a single run moves a coverage figure by 10 points.

## Where it breaks

- **Planted gaps must look like real ones.** If they are easier to find, every method that leans on them, this one included, overstates how much the finders catch. lblkit's interval widens with model disagreement, which helps, but it cannot see a difference it was never shown. Plant gaps the way gaps really happen in your corpus.
- **Without planted gaps, dependence is barely identified.** With five finders and no seeds, the pair terms are fitted from the same counts they are meant to correct. The interval is honest about it (it gets wide), but the point estimate is no better than Chao2's.
- **Few finders, few gaps.** Below about three finders or twenty found gaps there is not enough overlap to say anything. The upper bound can be unbounded; lblkit caps it and says so in the notes.
- **It counts gaps the finders could in principle find.** A kind of gap no finder looks for at all (every finder reads only text, and the gap is in a cross-reference) is invisible to all of them, and so to the count.

## Use it

```python
from lblkit.judges import estimate

# one row per (item, finder): did this finder flag this item? is_decoy marks planted gaps
est = estimate(detections)        # columns: item_id, judge_id (or finder_id), vote (or found), is_decoy
est.found, est.missed             # gaps found, and the estimate of gaps nobody found
est.lo, est.hi                    # 95% interval for the missed count
est.dependent                     # finder pairs modelled as dependent
est.models                        # each candidate model with its AIC weight and bounds
est.notes                         # warnings: too few planted gaps, upper bound capped
```

Pass `dependent_judges=detect(...)` to reuse the dependence the judges module already found.

## Reproduce

```bash
python -m eval.suite.recapture            # test seeds; writes eval/scores/capture_recapture.json
python -m eval.suite.recapture --dev      # tuning seeds 100-111, kept apart
```
