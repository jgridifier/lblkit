---
title: Optimal transport gaps
kicker: technique · corpus to corpus
order: 12
tool: lblkit.ot · unbalanced and partial transport
answers: With no mapping at all, which clauses in one corpus have nothing to land on in the other?
status: tested
color: teal
dek: Treat each corpus as a pile of mass and move one onto the other as cheaply as possible. Relaxed versions of the problem let a clause keep its mass when every destination is too far away, and the mass it keeps is a gap score. We measured how much that adds over simply asking how close each clause's best match is.
---

## The question

Most of lblkit starts from a mapping that already exists and asks what is wrong with it. Sometimes there is no mapping yet, or you do not trust it, and the first question is simpler: which clauses on this side have no counterpart on the other side at all?

The obvious answer is to look at each clause's best match and call it a gap when even the best match is poor. Optimal transport adds one idea on top: clauses compete. If ten clauses all want the same target and it can only absorb so much, the weakest claimants are pushed elsewhere, and a clause with nowhere good to go is left holding its mass.

[[fig ot-mass]]

## Three versions of the problem

[[fig ot-knobs]]

- **Balanced** transport must move everything, so it has no way to say "no match". We keep it as a baseline: its gap score is how dissimilar a clause's forced partners are.
- **Unbalanced** transport lets mass stay behind at a price ρ per unit. Small ρ means clauses opt out easily.
- **Partial** transport moves a fixed share of the total and leaves the rest where it is cheapest to leave it.

For all three the gap score of a clause is the share of its mass that did not move (or, for balanced, how poor its destinations are). The plan itself is a soft mapping: the target that receives most of a clause's mass is its proposed link.

<details class="math" markdown="1">
<summary>The maths, if you want it</summary>

Source weights a, target weights b, cost C<sub>ij</sub> = 1 − similarity. Entropic unbalanced transport (Chizat, Peyré, Schmitzer & Vialard 2018) solves

min<sub>T ≥ 0</sub> ⟨C, T⟩ + ε KL(T ‖ a⊗b) + ρ KL(T1 ‖ a) + ρ<sub>b</sub> KL(Tᵀ1 ‖ b)

with Sinkhorn-like scaling in the log domain: f ← −ρ/(ρ+ε) · ε log Σ<sub>j</sub> b<sub>j</sub> exp((g<sub>j</sub> − C<sub>ij</sub>)/ε), and the same for g. The gap score of source i is 1 − (T1)<sub>i</sub>/a<sub>i</sub>.

Entropic partial transport (Benamou et al. 2015; Chapel, Alaya & Gasso 2020) minimises ⟨C, T⟩ + ε KL(T ‖ a⊗b) subject to T1 ≤ a, Tᵀ1 ≤ b and Σ T = s. The inequality constraints are not affine, so the Bregman projections need Dykstra's correction terms to land on the right answer.

The eval uses ε = 0.05, ρ = 0.1 on the source side, uniform weights and s = 0.9, chosen on ten tuning seeds kept apart from the test seeds.

</details>

## The enhancements we tried

The scout card for this technique listed several upgrades. Three are in the eval so far:

- **Breadth marginals.** Some targets genuinely cover many source clauses (a broad "policy and procedures" control). Uniform target weights make those targets look oversubscribed. We estimate each target's breadth without labels, from how many sources would pick it as their best match, and give it that much capacity.
- **Ontology mask.** When both corpora share a set of families or headings, moving mass across families costs extra.
- **Top-k sparse cost.** Only each clause's k best targets are edges. This is the path that scales to very large corpora, and it should score the same as the dense version.

[[fig ot-mask]]

The scrambled control is the kill test from the scout card. Each clause keeps its own similarities, but they are dealt to random targets, so clauses no longer compete for the same destinations. If transport works through competition, the control should do worse. If it scores the same, the gain is coming from each clause's own similarity spread, which nearest neighbour already sees.

## What we measured

We delete the linked targets of some source clauses, which turns those clauses into real gaps, and score how well each method ranks the gaps above everything else. A second population is the one lblkit's existing [uncovered check](gaps.html) faces: only the clauses with no link yet, where a gap must be told apart from a link that is merely missing. Data:

- **NIST 800-171 → 800-53**, the official links, as is, with the targets reworded, and with every deleted target replaced by a look-alike that says something else.
- **CFTC → EU margin units**, the same three ways (the texts are paraphrases, not the official wording).
- **Simulated corpora** with known structure: one target per topic, broad targets with popular topics, gaps with close siblings, and a target corpus three times larger than it needs to be.

Every number comes from ten test seeds that were not used for tuning, with 95% intervals.

[[ref auc]]

[[chart ot-gaps]]

What the chart says:

- **Unbalanced transport ranks gaps about as well as nearest neighbour, with small gains and losses.** On NIST as is, nearest neighbour scores [[onum "gap vs covered" auc "nearest neighbour (1 - max sim)" nist T0]] and unbalanced transport [[onum "gap vs covered" auc "unbalanced OT" nist T0]]. It is a little ahead on the paraphrased CFTC → EU pair ([[onum "gap vs covered" auc "unbalanced OT" cftc_units T0]] against [[onum "gap vs covered" auc "nearest neighbour (1 - max sim)" cftc_units T0]]) and on simulated gaps with close siblings ([[onum "gap vs covered" auc "unbalanced OT" sim lookalike]] against [[onum "gap vs covered" auc "nearest neighbour (1 - max sim)" sim lookalike]]), and a little behind when most targets are unrelated ([[onum "gap vs covered" auc "unbalanced OT" sim surplus]] against [[onum "gap vs covered" auc "nearest neighbour (1 - max sim)" sim surplus]]).
- **The scrambled control scores like the real thing** ([[onum "gap vs covered" auc "control: targets scrambled per source" cftc_units T0]] on CFTC → EU, [[onum "gap vs covered" auc "control: targets scrambled per source" sim lookalike]] on the sibling gaps). So the gains do not come from clauses competing for targets. They come from transport smoothing each clause's own similarities, roughly a softer version of "how far is the best match". The card's kill test fails.
- **Partial transport is worse than unbalanced** on NIST ([[onum "gap vs covered" auc "partial OT" nist T0]]). A fixed total pushes out clauses with many weak matches as readily as real gaps.
- **Breadth marginals mostly undo the loss with surplus targets** ([[onum "gap vs covered" auc "unbalanced + breadth marginals" sim surplus]]) and change little elsewhere. **The top-k sparse version gives about the same answers as the dense one,** which is the point: it is the version that scales.
- **The ontology mask is the enhancement with a real effect, in both directions.** On simulated corpora, where families are right by construction, it lifts gap ranking from [[onum "gap vs covered" auc "unbalanced OT" sim surplus]] to [[onum "gap vs covered" auc "unbalanced + ontology mask" sim surplus]] when most targets are unrelated. On NIST it hurts ([[onum "gap vs covered" auc "unbalanced + ontology mask" nist T0]]), because real 800-171 requirements map across 800-53 families.
- **Against lblkit's existing uncovered check** (gaps against missing links), transport is level on NIST and ahead on CFTC → EU: [[onum "gap vs missing link" auc "unbalanced OT" cftc_units T0]] against [[onum "gap vs missing link" auc "lblkit conformal (existing check)" cftc_units T0]].

### Where the mass goes

[[chart ot-links]]

The plan's biggest flow for each covered clause is a proposed link. It is right no more often than the nearest neighbour, and on CFTC → EU a little less often ([[onum "covered sources: top target" hit@1 "unbalanced OT" cftc_units T0]] against [[onum "covered sources: top target" hit@1 "nearest neighbour (1 - max sim)" cftc_units T0]]). With the ontology mask on simulated corpora, the right target rate jumps, because the mask removes most wrong candidates. The scrambled control falls to zero, as it should: its plan points at random targets.

### Flagging gaps with an error rate

[[chart ot-flags]]

To turn a score into decisions, each method's gap score is compared with the scores of clauses that are already mapped (conformal p-values), and the Benjamini–Hochberg procedure keeps the expected share of false flags at 10%. With only a few dozen mapped clauses to compare against, the smallest possible p-value is between 1 in 40 and 1 in 70, so almost nothing can be flagged at 10%, by transport or by nearest neighbour. Treat the ranking as the useful output and the flags as a conservative short list.

## Where it breaks

- **It does not beat a strong similarity.** When the similarity already separates gaps well (NIST), transport adds nothing. With noisy similarities it gains a few points, and even there the competition story is not what helps.
- **The ontology has to be right.** A mask built from families that real links cross makes things worse. Check how often your existing links cross families before you turn it on.
- **Partial transport needs the gap share.** The total to move should match the share of clauses that have a counterpart. A wrong guess moves the cut-off and hurts ranking.
- **Results here use a stand-in solver until the Rust core lands.** The NumPy stand-in agrees with POT to 1e-10; the numbers will be rerun on lblkit's own solvers.
- **Still to test:** learned structure costs (fused Gromov–Wasserstein with each corpus's hierarchy) and a permutation null for the gap threshold, both on the scout card.

## Use it

<!-- API section: filled in once lblkit.ot's public names are fixed. -->
