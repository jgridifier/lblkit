---
title: Why was this link flagged?
kicker: technique · explain
order: 2.5
tool: lblkit.explain · audit(combine=)
answers: Which clue made the score, what would have to change for the link to pass, and which clues can this mapping be trusted on?
status: tested
color: red
dek: Every wrong-link score splits exactly into one push per clue, the way an explainable boosting machine explains a prediction. Two new clues come with it: reading order, and a combiner that learns from decoys how much to trust each clue on your pair of documents.
---

## What's ours

- **Exact explanations, not estimates.** The wrong-link score is already a sum of one curve per clue (a generalised additive model, the shape InterpretML's EBM learns). `lblkit.explain` writes that sum out: a typical link's score plus one push per clue equals the link's score to the last decimal. Those pushes are the link's Shapley values against the average link, with no sampling. Tested: the identity holds to 1e-12 on every link.
- **Which words carry the match.** For the default tf-idf similarity the score splits exactly over shared words and phrases. A deletion test checks the split is faithful: removing the top three words lowers the similarity more than removing three others.
- **Gaps explained too.** For an unlinked clause, `ex.gap()` shows where its closest target falls among real matches (the uncovered check's own p-value, tested equal), the similarity at which the verdict would flip, the words each candidate shares and lacks, and whether the clause still counts as a gap once every unlinked clause is tested together (`label`, `q`).
- **What would make it pass.** For every flagged link: the similarity, rank, missing words, co-link overlap or reading-order distance that would bring it under the threshold, one clue at a time.
- **Reading order, a new clue (on by default).** Rulebooks are mostly mapped in reading order, so a link whose target jumps away from its neighbours' targets is suspect, even in a one-to-one mapping where co-links say nothing. It is weighted by how ordered the mapping is beyond chance, so it switches itself off on shuffled mappings. Held out, DFARS → FAR look-alikes (titles and numbers stripped) go from 0.35 to 0.62 AUC on this clue alone, NIST look-alikes from 0.78 to 0.82, and EU–US false alarms halve.
- **Cohort, a new clue for category-style targets.** When many source clauses are filed under each target (CUAD's checklist categories, ATT&CK mitigations), a wrong link usually puts a clause under a category whose other clauses read nothing like it. For each link lblkit asks: does the clause read more like the clauses already filed under its target, or like those filed under another target? It is a leave-one-out nearest-neighbour check against the mapping itself. The learned combiner weighs it per pair. Held out, CUAD look-alikes go from 0.46 to 0.69 AUC, with the share of right links flagged by mistake down from 21% to 8%. ICS look-alikes go from 0.70 to 0.75, and no other cell moves by more than 0.015.
- **Bendable shapes, an EBM upgrade with a safety rule (opt-in, `shapes="monotone"`).** The learned combiner can give each clue its own curve instead of one weight, as InterpretML's EBM does, but every curve is forced to be non-decreasing (non-negative weights on quartile ramps), so more evidence of an error never makes a link look safer and every push is still exact. Held out, the hardest look-alikes rank better (DFARS → FAR 0.65 → 0.72, CUAD 0.69 → 0.73); ICS look-alikes lose 0.02, and more right links are flagged at the default threshold, which is why it is not the default.
- **A learned combiner, picked per pair (`combine="auto"`, the default).** lblkit swaps decoy targets into your own mapping (random, look-alike and next-door clauses), fits a non-negative additive model that tells them from your links, and keeps it only if it separates held-out decoys clearly better than the fixed weights. No labels. Where words mislead it switches on by itself: ATT&CK → 800-53 look-alikes go from 0.41 to 0.96 AUC, CVE → ATT&CK from 0.03 to 0.85, ICS attacks → mitigations from 0.47 to 0.73, and on both the share of right links flagged by mistake drops from 80–99% to 10–23%. Where words are reliable (NIST, EU–US) it stays off. It costs one to five points on same-section errors; the chart below shows every cell.

## The idea

A doctor who says "high risk" should be able to say why: blood pressure added this much, age that much. The wrong-link score works the same way. Six clues each add a push:

1. **Similarity no better than chance.** Plenty of random clause pairs are this alike.
2. **Rank.** The target is far down the source's list of closest clauses.
3. **Missing key terms.** The source names things the target never mentions.
4. **No co-links.** Sources that link to this source's other targets never link here.
5. **No two-step paths.** A random walk through the rest of the mapping rarely reaches this target from this source.
6. **Out of reading order.** The neighbouring source clauses all point near each other; this one points far away.

Start from a typical link in the mapping. Each clue raises or lowers the score from there. The bars always land exactly on the link's score.

[[chart explain-waterfall]]

The similarity itself splits over words. A flagged link that rests on two common words reads very differently from a solid link spread over a dozen specific ones:

[[chart explain-terms]]

```python
from lblkit.gaps import audit
from lblkit.explain import explain

res = audit("eu.md", "us.md", "mapping.csv")
ex = explain(res)
ex.local("eu:Art. 11(8)", "us:§ 45.3(a)")["sentence"]
# 'Scores 0.71 against 0.24 for a typical link in this mapping: raised by rank of the target ...'
ex.terms("eu:Art. 11(8)", "us:§ 45.3(a)")          # shared words and missing key terms
ex.counterfactual("eu:Art. 11(8)", "us:§ 45.3(a)")  # what would make it pass
ex.global_importance()                               # which clues move scores in this mapping
ex.chart("eu:Art. 11(8)", "us:§ 45.3(a)")            # the waterfall above (Altair)
ex.gap("eu:Article 11(6)")                           # an unlinked clause: real gap or missing link?
```

## Why is this clause called a gap?

An unlinked clause is either a real gap (nothing in the other document covers it) or a missing link (something does, nobody drew it). The [gaps check](gaps.html) decides by asking whether its closest target is as similar as real matches usually are. `ex.gap(clause)` shows that comparison: where the clause's closest target falls among the articles that do have credible links, the similarity at which the verdict would flip, the words each candidate shares and lacks, and whether the clause still counts as a gap once every unlinked clause is tested together (`label`, `q`). Its p-value is the check's own, to the last digit (tested).

[[chart explain-gap]]

Here we removed Article 11's links from the EU–US mapping. Its closest target, § 23.154(a), is one of its real targets, and it is more similar than most real matches, so lblkit calls it a missing link and names the candidate.

## Reading order

When two rulebooks are mapped clause by clause, the links mostly run in order: Article 30 to § 23.150, Article 31 to § 23.151. Sentence aligners for translated text (Gale and Church, 1993) and dynamic time warping rest on the same observation. lblkit uses it as a clue rather than a constraint: for each link, how far is the target from the nearest target of the three source clauses on either side, on a log scale? The clue is weighted by μ, the share of links that sit close to a neighbour's target beyond what the same mapping with its targets shuffled would give (a kappa-style correction). A short target list, like CUAD's 37 checklist categories, makes every target look close, so μ is near zero there and the clue stays out.

<details class="math" markdown="1">
<summary>The maths, if you want it</summary>

For link (s, t) with target position j, let C be the target positions of the links from the 3 source clauses on each side of s and of s's other links. order_gap = log(1 + min |j − c|) / log(1 + n_targets), in [0, 1].

μ = (p − p₀) / (1 − p₀), floored at 0, where p is the share of links with order_gap < 0.25 and p₀ the same share averaged over 3 shuffles of the targets among the links.

weak_score = (1 − 0.4 μ) · weak_with_context + 0.4 μ · order_gap

The 0.4 was chosen on the dev seeds (0–4) and the dev half of the EU articles, then checked on seeds 100+ and the other half.

</details>

## Cohort: does the clause read like its target's other clauses?

Text similarity compares a clause with its target's *wording*. When the target is a category that many clauses share, it has a better witness than its wording: the clauses already filed under it. A clause filed under "Cap on liability" by mistake may share words with that label, but it will read like the clauses filed under "Liquidated damages", not like the ones under "Cap on liability".

For link (s, t), take the sources linked to each target, leave s out, and score s's fit to each target's cohort as its mean similarity to the k = 3 closest members. The clue is the share of the mapping's other targets whose cohort s fits better than t's. 0 means s reads most like its own cohort. A value near 1 means it reads like another target's. A target with no other source gives 0.5, no information. This is why the clue switches itself off on one-to-one mappings like NIST, where targets have no cohorts.

The fixed score leaves cohort out. The learned combiner gives it a weight per pair, from the decoys, so it counts only where it tells decoys from real links.

[[chart explain-cohort]]

On CUAD it lifts every kind of error: random 0.89 → 0.95, same section 0.75 → 0.81, look-alike 0.46 → 0.69. On ICS it lifts every kind by about 0.04–0.05. On CISA KEV → ATT&CK look-alikes it costs 0.015, inside the interval. NIST, EU–US and DFARS → FAR are unchanged. Rows: `benchmarks/cohort/results.csv`.

## The learned combiner

Fixed weights cannot be right everywhere. On NIST 800-171 → 800-53 the words decide; on ATT&CK → 800-53 a look-alike wrong control reads *more* like the technique than the right one, while the shape of the mapping still gives it away. `combine="learned"` lets each pair of documents choose:

1. **Decoys.** Copies of your mapping with a tenth of the links swapped to a wrong target: a third at random, a third to one of the source's three most similar unlinked targets (look-alikes), a third to a clause just next to the right target (same section). The swap happens inside the mapping, so a decoy's co-links, paths and order are measured as a real error's would be.
2. **Fit.** Logistic regression of decoy against real link on the six clues, every weight held at zero or above (more evidence of an error never makes a link look safer), lightly penalised, classes balanced. Your real links include your real errors; this is positive-unlabelled learning, and it only needs the errors to be a minority.
3. **Read it.** The weights are in `result.summary["combiner"]`, each with a 90% interval from refitting on resampled links and decoys (`ex.weights()`). They are a finding in themselves: which clues this mapping supports, and how sure the fit is. On NIST, for example, missing key terms weigh 4.1 (90%: 3.2 to 5.0), while the two-step path clue ranges from 0 to 40: it barely varies there, so the fit cannot pin it down.

[[chart explain-weights]]

## Bendable shapes (opt-in)

The learned combiner gives each clue one weight: twice the evidence, twice the push. An explainable boosting machine (InterpretML's EBM) instead learns one *curve* per clue, so a clue can stay quiet until it reaches a level that matters and then count a lot. `audit(..., combine="learned", shapes="monotone")` does the same with one rule added: every curve must be non-decreasing, so more evidence of an error can never make a link look safer.

How: each clue is cut at its quartiles into four ramps, and each ramp gets its own non-negative weight. The sum is a piecewise-linear curve that bends at the quartiles and never goes down. The fit is the same decoy-trained logistic regression, so explanations stay exact: a link's score is still the typical score plus one push per clue, and each push is now read off that clue's curve. The curves are in `result.summary["combiner"]["curves"]` and in `explain(result).shapes()`.

[[chart explain-shapes-curves]]

On three real pairs the curves say different things. On CUAD the cohort clue does almost all the work. On DFARS → FAR reading order and cohort lead, with similarity next. On CVE → ATT&CK the three word clues get no weight at all, and co-links, cohort and two-step paths carry it. Each pair learns its own; nothing about the curves was tuned.

[[chart explain-shapes-results]]

What the chart says (held out, seeds 100–102, `combine="auto"` both times):

- **The hardest look-alikes rank better.** DFARS → FAR with titles stripped: 0.65 → 0.72 AUC. CUAD look-alikes 0.69 → 0.73, CUAD same-section errors 0.81 → 0.84, EU → CFTC same-section 0.96 → 0.97.
- **ICS look-alikes lose 0.02** (0.75 → 0.73), and NIST same-section errors 0.01 (0.984 → 0.975). Every other cell moves by under 0.01.
- **It flags more links at the default threshold, right ones included.** Curves push harder once a clue passes its quartile, so more links cross 0.6. On CUAD the share of right links flagged goes from 5% to 12% (wrong links caught: 73% → 88%); on ICS, KEV and NIST it rises by 3 to 5 points. On DFARS → FAR look-alikes the straight-line version flagged none of the wrong links at the threshold; with shapes it flags 44%, at a 6% false-alarm rate.

That last trade is why shapes are opt-in rather than the default: the ranking is better where errors are hardest, but the default threshold sits in a different place. Raise `weak_threshold` if you switch them on and want the old flag rate. Rows: `benchmarks/shapes/results.csv`.

## How we know it works

Same test as the [wrong-links page](wrong-links.html): take a mapping with known answers, swap a tenth of its targets for wrong ones, and check that wrong links score above right ones (AUC; 0.5 is a coin). Everything here is held out: seeds the design never saw, the EU articles not used for tuning, and five cross-domain pairs from the [cross-domain benchmark](../cross-domain.html) that no method was built on. Dots are the pooled AUC, bars its 95% bootstrap interval. Hover for the share of wrong links each version actually flags at its threshold, and the share of right links it flags by mistake.

[[chart explain-results]]

What the chart says:

- **Where words mislead, the default used to be worse than a coin.** On CVE → ATT&CK the old score put look-alike wrong links *above* right ones almost every time (AUC 0.03). `auto` picks the learned combiner on every CVE, ICS and CUAD run, and lifts that to 0.85 (ICS: 0.47 → 0.73; random errors on CVE: 0.74 → 0.93).
- **It also stops flagging everything.** At the default threshold the old score flagged 99% of the right CVE → ATT&CK links and 80% of the ICS ones; with `auto`, 10% and 23%. It catches fewer wrong links there as a result (57% of CVE look-alikes against 100%), but a list that flags everything was telling the reviewer nothing.
- **ATT&CK → 800-53 goes from below a coin to near the top.** Look-alikes go from 0.41 to 0.96 (and 0.43 to 0.93 among the neighbours' targets), same-section errors from 0.88 to 0.95, random ones from 0.92 to 0.98. The share of right links flagged by mistake falls from 92% to 5–6%.
- **Reading order carries DFARS → FAR.** With titles and section numbers stripped, the old score put look-alikes above right links (0.35). Reading order alone lifts that to 0.62, and `auto` keeps the fixed weights there; the learned combiner would reach 0.72 but costs more on same-section errors, which is the trade `auto` weighs.
- **Where words work, nothing breaks.** NIST random errors stay at 0.996; `auto` keeps the fixed weights there. Reading order lifts NIST look-alikes from 0.78 to 0.82 and EU–US thinned look-alikes from 0.35 to 0.69 (with the combiner).
- **Same-section errors are the cost.** A wrong target in the same section as the right one is next door by construction, so the order clue and the next-door decoys partly vouch for it: NIST 0.994 → 0.984, EU–US 0.974 → 0.957, DFARS → FAR 0.82 → 0.76, CUAD 0.77 → 0.76.
- **Contract clauses were the hardest.** Before the cohort clue, CUAD look-alikes rose only from 0.43 to 0.47: 37 checklist categories give the mapping little reading-order or co-link shape to lean on. The cohort clue (above) takes them to 0.69.

## Limits

- **The learned combiner can only learn errors its decoys show.** It knows random, look-alike and next-door errors. A systematic error (every link shifted by one section) looks like none of them. One sign of this was in our own tests: a toy mapping whose wrong links were all shifted by the same 17 places.
- **It trades a little where words are reliable.** On NIST and the EU–US units, random and same-section errors are already caught near-perfectly by the fixed score; the learned one gives up up to a point or two of AUC there and flags more right links (about 4–9% against under 1%) in exchange for catching far more wrong ones at the threshold.
- **The next-door decoys were added after seeing a result.** The first version (random and look-alike decoys only) collapsed on DFARS → FAR same-section errors (AUC 0.51), because it learned to lean on reading order. Next-door decoys fix that by design; the DFARS number is therefore not a clean held-out test.
- **Reading order costs a little on same-section errors**, where the wrong target is next door by construction (DFARS → FAR, about −0.02).
- **Explanations explain the score, not the truth.** A large push says why lblkit scored a link high, not that the link is wrong.

## Use it

```python
res = audit(src, tgt, mapping)                       # reading order on by default (context=True)
res = audit(src, tgt, mapping, combine="learned")    # learned combiner; weights in res.summary["combiner"]
res = audit(src, tgt, mapping, shapes="monotone")    # a bendable curve per clue for the learned combiner
ex = explain(res)                                    # works for both
```

`python benchmarks/explain/run.py` reproduces the chart; `python benchmarks/explain/weights.py` the weights.
