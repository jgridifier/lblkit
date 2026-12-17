---
title: Missing topics
kicker: technique · coverage holes
order: 16
tool: lblkit.holes · find_holes, hole_scores
answers: Is a whole topic of one rulebook missing from the other, where is it, and where on the other side would it belong?
status: experimental
color: amber
plugins: coverage_holes
dek: Single-clause gap checks ask one clause at a time. A missing topic is several neighbouring clauses that are each only a bit off, and no single one clears the bar. lblkit looks for connected patches of poorly covered clauses on the source side, tests each patch as one region, and names the covered clauses around it and the part of the other rulebook where the topic would sit. On NIST it names a missing topic in 8 of 10 held-out cases after the targets are reworded, where joining up today's per-clause flags manages 2. On EU → CFTC nothing here, ours included, beats chance, and it is marked experimental.
---

## What's ours

Inspired by sensor-network coverage (de Silva & Ghrist 2007) and the spatial scan statistic (Kulldorff 1997). Each point below is a change we made, with the held-out number that backs it (NIST 800-171 → 800-53, targets reworded, 10 held-out cases unless it says otherwise).

1. **Patches, not loops.** Sensors cannot see the middle of a hole, so de Silva and Ghrist look for a ring of sensors around it. We can see the middle: the uncovered clauses are right there. So we look for connected patches of poor coverage directly. Names the missing topic in [[hnum hole_found coverage_holes nist topic T2]] of cases, against [[hnum hole_found flags->components nist topic T2]] for today's per-clause flags joined along the same graph, [[hnum hole_found jsm_gap_pattern nist topic T2]] for JSM gap patterns and [[hnum hole_found mmd_thin_region nist topic T2]] for MMD thin regions.
2. **Coverage is calibrated, not a distance.** Each clause's coverage is its conformal p-value, measured against the pair's own linked clauses, so no threshold is set per corpus. With raw similarity in its place, [[hnum hole_found "field=raw" nist topic T2]].
3. **The search pays for itself.** Every patch the water-level picture produces is scored as one region, and its p-value is ranked against the best patch in simulated rulebooks with no hole, so the search is already corrected for. The simulations draw fresh conformal p-values rather than shuffling the observed ones; with shuffles, [[hnum hole_found "null=permute" nist topic T2]].
4. **Pooling catches what one clause cannot.** Of the missing topic's clauses, [[hnum member_recall coverage_holes nist topic T2]] sit inside a flagged hole (with [[hnum member_fdp coverage_holes nist topic T2]] of members not real gaps), against [[hnum recall conformal nist topic T2]] flagged one by one.
5. **Two layers, each with its own error rate.** Clause verdicts are left exactly as the per-clause test makes them, and holes sit beside them. Our first version let a hole lift its members; on practice pairs it pushed lone gaps down the list, so we dropped it. On lone gaps with no topic missing it raised [[hnum false_regions coverage_holes nist scattered T2 ci=no]] false regions per case, against [[hnum false_regions jsm_gap_pattern nist scattered T2 ci=no]] for JSM and [[hnum false_regions mmd_thin_region nist scattered T2 ci=no]] for MMD.
6. **It says where the topic would go.** The covered clauses around a hole are linked somewhere; those targets (the shore) point at the right part of the other rulebook in [[hnum shore_hit coverage_holes nist topic T2]] of cases.

One choice did not earn a clear win: Kulldorff's circles in place of the merge tree find the topic about as often ([[hnum hole_found "search=balls" nist topic T2 ci=no]] against our [[hnum hole_found coverage_holes nist topic T2 ci=no]]), though they catch less of it ([[hnum member_recall "search=balls" nist topic T2 ci=no]] against [[hnum member_recall coverage_holes nist topic T2 ci=no]]) and run about a third slower. Untested: corpora much larger than a few hundred clauses, and embeddings in place of TF-IDF.

## The picture

[[fig holes-map]]

Give every source clause a number for how badly it is covered. Then picture lowering a water level: the worst-covered clauses surface first as islands, the islands grow, and neighbours join up. Each island, at each level, is a candidate hole. "Neighbours" means the source graph: each clause's five closest clauses by wording, plus its section siblings read off the clause ids.

A hole comes with two things a reviewer can use straight away. The **ring** is the covered clauses next to it: the context the missing topic sits in. The **shore** is where the ring's own links land on the other side: the section of the other rulebook where the topic would most likely belong, if it were there.

## Why a region beats one clause at a time

[[fig holes-pool]]

A clause whose best match is only a bit worse than usual (p = 0.15) is nothing on its own; plenty of covered clauses look like that by chance. Five neighbouring clauses that all look like that is a different story. The region's score is the chance that that many unremarkable clauses would add up to this much doubt. Then the search is paid for: the best region in the real rulebook is ranked against the best region in many simulated rulebooks with no hole, so a reported hole's q-value already accounts for having looked everywhere.

[[fig holes-layers]]

<details class="math" markdown="1">
<summary>The math, for the curious</summary>

**Field.** S<sub>st</sub> is the similarity of source s to target t (TF-IDF by default). For each linked source, its best linked similarity is a calibration score. For an unlinked source i, p<sub>i</sub> is its split-conformal p-value: (1 + #{calibration scores ≤ max<sub>t</sub> S<sub>it</sub>}) / (n + 1). Write e<sub>i</sub> = −log p<sub>i</sub>; linked clauses get e = 0.

**Filtration.** Add unlinked clauses in decreasing e (union-find on the source graph). After each addition, the component holding the new clause is a candidate region R. These are the components of the superlevel sets of e (H<sub>0</sub> of the superlevel filtration), and the merge tree records how they join.

**Region score.** stat(R) = −log P(Γ(|R|, 1) ≥ Σ<sub>i∈R</sub> e<sub>i</sub>), the exact tail of Fisher's combination (under the null each e<sub>i</sub> is at most Exp(1)).

**Calibration.** Holes are the disjoint candidates of size ≥ 2, best score first. Each null draw keeps the graph and the set of unlinked clauses fixed and draws fresh conformal p-values (n + m uniforms, the m test ranks read against the n calibration ones), reruns the whole search and keeps the best region score: Kulldorff's maximum statistic. A hole's p-value is its rank among 199 draws; BH gives q.

**Ring and shore.** Ring = linked clauses adjacent to the hole, ordered by how many hole members they touch. Shore = the targets the ring is linked to, weighted the same way.

**Clause layer.** Per-clause flags are BH on p<sub>i</sub> at α = 0.1. Hole membership is reported beside them and never changes them.

</details>

## What we measured

Two kinds of case on each benchmark pair. **Missing topic:** a whole branch of the target rulebook is deleted (for NIST, a control and all its enhancements), chosen so that 3 or more source clauses lose every right target; a few other clauses also lose links whose targets are still there (forgotten links, not gaps). **Lone gaps:** single clauses lose their targets, others lose only their links, and no topic is missing. Each is run as is, with the targets reworded, and with look-alike decoys standing in for the deleted targets. Settings were fixed on practice seeds 100–104 (NIST only); everything here is held-out seeds 0–9. `python -m eval.suite.holes` reproduces it.

### Naming the missing topic

[[chart holes-found]]

- **NIST: it finds the topic where joined-up flags cannot.** As is, [[hnum hole_found coverage_holes nist topic T0]] against [[hnum hole_found flags->components nist topic T0]] for flags joined up. With the targets reworded, the per-clause flags mostly go quiet and joined-up flags find [[hnum hole_found flags->components nist topic T2]]; holes still find [[hnum hole_found coverage_holes nist topic T2]].
- **EU → CFTC (clause level): nobody finds it.** Every method is near chance at telling gaps from forgotten links on this pair (AUC [[hnum auc conformal cftc_clause topic T0]] for the default), because the two rulebooks were drafted separately and TF-IDF barely sees their matches. Holes flags nothing there, which at least means no false alarms; JSM gap patterns flag regions that are [[hnum region_fdp jsm_gap_pattern cftc_clause topic T0 ci=no]] wrong.
- **EU → CFTC (article level): not tested** for missing topics: no target branch has the right size, so there are no such cases.

### How much of the topic each layer catches

[[chart holes-members]]

Inside a hole is a place to look, not a verdict. In topic cases few members are not gaps ([[hnum member_fdp coverage_holes nist topic T0]] as is). In lone-gap cases, holes still form around clusters of unlinked clauses and [[hnum member_fdp coverage_holes nist scattered T0]] of their members are forgotten links, not gaps. That is why membership never changes a clause's verdict.

### Lone gaps

[[chart holes-lone]]

The clause layer is the conformal test, so on lone gaps it scores the same as today's default ([[hnum auc coverage_holes nist scattered T2]] against [[hnum auc conformal nist scattered T2]] on NIST with reworded targets). It is not a better single-clause detector, and it is not meant to be.

### Take a piece away

[[chart holes-kill]]

- **The graph carries real information.** Shuffle which clause is which on the same graph and the topic is found in [[hnum hole_found "kill: rewired graph" nist topic T2]] of cases, down from [[hnum hole_found coverage_holes nist topic T2]].
- **The fresh-draw null matters most.** Shuffling the observed values instead loses power when most unlinked clauses are the hole itself: [[hnum hole_found "null=permute" nist topic T2]].
- **The section tree alone is as good on topics** ([[hnum hole_found "graph=tree only" nist topic T2]]) but much weaker on lone-gap clusters; wording alone is a little worse on topics. The default uses both.

### Where it loses

- **Look-alike decoys.** When every deleted target comes back as a near-copy that says something else, the coverage field is fooled with everything else: the topic is found in [[hnum hole_found coverage_holes nist topic T4]] of NIST cases. The look-alike checks on the wrong-links and sheaf pages are the tools for that.
- **Separately drafted rulebooks.** On EU → CFTC the coverage field itself carries almost no signal with TF-IDF. Holes cannot pool evidence that is not there. A better similarity (pass `similarity=` with embeddings) is the first thing to try; untested here.
- **Small numbers.** Ten held-out cases per cell, and topics of 3 to 10 clauses, so the intervals are wide.

## Using it

```python
from lblkit.holes import find_holes, HolesConfig

r = find_holes(src, tgt, mapping)                 # src/tgt: clause_id, text; mapping: source_id, target_id
r.holes                                           # one row per hole: members, ring, shore, stat, p, q
r.clauses                                         # per clause: p, clause_q, flag (per-clause), hole, in_hole
r.to_result()                                     # lblkit Result: one coverage_hole finding per hole at q <= 0.1
```

As a plug-in it is `coverage_holes`, marked experimental. Pass `similarity=` (a callable or a source × target matrix) to use your own embeddings.

**When to reach for it:** when you suspect a whole area is missing (a new regime, a chapter one side never wrote), and especially when the per-clause check goes quiet because each clause is only a little off. **When not to:** to decide whether one particular clause is a gap. Use the per-clause check for that; it is the same test, without the region layer.
