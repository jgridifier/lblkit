---
title: How we test
kicker: evidence
dek: Every number on this site comes from one eval harness. It runs each method on real mappings, then on harder and harder versions of them, and reports an interval, the score of a random guess, and whether a pre-set bar was cleared.
---

## The idea in one picture

We take a mapping where we know the right answers, break it on purpose in a known way, and check whether each method notices. Because we did the breaking, we know exactly what should be found.

[[fig harness]]

[[fig eval-steps]]

## Six tiers, from easy to hostile

The base tier (T0) is the yardstick: today's documents as they are. Every later tier changes one thing. A good method should hold its score through T1 to T3, because those changes do not alter meaning. T4 is built to fool it. T5 asks whether it works on documents it has never seen.

[[fig tiers]]

## How to read a result

Each chart on this site shows the same four things:

- **a dot**: the average over several random seeds,
- **a bar**: the 95% interval around it,
- **a grey tick**: what a random guess would score,
- **a red dashed line**: the gate, the bar we set before looking.

A check *passes* only if the low end of its interval clears the gate. A score above the gate whose interval dips below it does not pass. We set several gates above where methods sit today on purpose, so the board shows what is not good enough yet.

[[ref interval]]

[[ref auc]]

[[chart auc]]

[[ref chance]]

## Metrics by component

| Component | What it does | Main metric | Plain meaning |
|---|---|---|---|
| retrieve | find the right target for a source | hit@3 | the right target is in the top 3 suggestions |
| verify | score links for being wrong | AUC | how often a wrong link outscores a right one |
| uncovered | flag clauses with no partner | AUC, FDP | ranking quality; share of flags that were false |
| conflict | spot opposite duties | balanced accuracy | accuracy averaged over conflict and no-conflict cases |
| direction | label narrower, broader, equivalent | accuracy | share of links labelled right |
| redline | find meaning changes between versions | recall | share of real changes found |
| recovery | find changes between plan versions | recall, false alarms | changes found; noise per 10,000 words |
| split | cut text into clauses with stable ids | id stability | the same clause keeps the same id after the text is messed up |

[[ref fdp]]

[[ref balanced]]

[[ref ece]]

## The pass map

[[passmap]]

The full [scoreboard](scoreboard.html) has every component, dataset, tier and baseline.

## Held-out pairs from other fields

The [cross-domain benchmark](cross-domain.html) runs the same tiers on six corpus pairs from cyber security, industrial control systems and contracting, with answer keys someone else published, plus real gaps and real retracted links. It shows where the defaults stop working.

## What is not on the board yet

Some techniques run in `audit` but have no eval rows: partial coverage, combination gaps, rough-set and JSM gap patterns, and the cycle checks. Their pages say so at the top. Treat their output as leads for a reviewer, not as tested claims.

## Rerun it yourself

```bash
pip install -e ".[dev]"
python -m eval.suite.run --seeds 3          # writes eval/suite/results/results.csv
python -m eval.suite.score tfidf_word       # one plug-in's score card
python docs/build.py                        # rebuild these pages from the new numbers
```
