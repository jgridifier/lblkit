---
title: Optimal transport
kicker: technique · corpus to corpus
order: 12
tool: lblkit.ot · unbalanced, partial and balanced transport
answers: Which links does the overall picture not support, and which clauses have nothing to land on in the other corpus?
status: tested
color: teal
dek: Treat each corpus as a pile of mass and move one onto the other as cheaply as possible, without overloading any one clause. A link the cheapest plan barely uses is doubtful, and mass that cannot find a home marks a gap. On NIST it beats lblkit's weak-link score on wrong links that look right, but dividing each similarity by the source's best match does just as well. On the CFTC and EU margin rules it loses to a simple popularity count.
---

## The question

Most checks in lblkit look at one link at a time: is this source clause similar enough to this target clause? Optimal transport looks at all of them at once. Every clause holds the same amount of mass, every target can absorb only so much, and the plan moves mass along the cheapest routes. Clauses compete: if ten sources want the same target, the weakest claimants are pushed elsewhere.

That competition gives two signals from one plan:

- **A weak link.** The mapping says source A links to target X, but the plan sends A's mass somewhere else. The link has little support from the overall picture.
- **A gap.** A clause whose every route is expensive keeps its mass at home. The share it keeps is its gap score, on either side.

[[fig ot-mass]]

## Three versions of the problem

[[fig ot-knobs]]

- **Unbalanced** transport (the default) lets mass stay behind at a price τ per unit, on both sides.
- **Partial** transport moves a fixed share of the total and leaves the rest where leaving it is cheapest.
- **Balanced** transport must move everything, so it has no way to say "no match". It is the plain-OT baseline.

<details class="math" markdown="1">
<summary>The maths, if you want it</summary>

Source weights a, target weights b, similarity S. The cost is C = (r − S) / s, where r is the median of the sources' best similarity and s the median spread between a source's best and median similarity. Both are read off S without labels, so one setting of ε and τ carries across corpus pairs with very different similarity levels.

Entropic unbalanced transport (Chizat, Peyré, Schmitzer & Vialard 2018) solves

min<sub>T ≥ 0</sub> ⟨C, T⟩ + ε KL(T ‖ a⊗b) + τ KL(T1 ‖ a) + τ KL(Tᵀ1 ‖ b)

by scaling iterations in the log domain. The KL is taken against a⊗b rather than the bare entropy, so the answer does not depend on how many clauses each side has. Partial transport (Benamou et al. 2015; Chapel, Alaya & Gasso 2020) minimises ⟨C, T⟩ + ε KL(T ‖ a⊗b) subject to T1 ≤ a, Tᵀ1 ≤ b and the total equal to a set share of the mass.

- **Gap score** of source i: 1 − (T1)<sub>i</sub> / a<sub>i</sub>, and the same for targets with Tᵀ1 and b.
- **Weak-link score** of a mapped link (i, j): 1 − T<sub>ij</sub> / (a<sub>i</sub> / k<sub>i</sub>), clipped to [0, 1], where k<sub>i</sub> is the number of links source i has. A source with three links should send each about a third of its mass.
- **Likely gaps:** each unlinked clause's gap score is compared with the gap scores of the clauses the mapping links (a conformal p-value), and Benjamini–Hochberg keeps the expected share of false calls under α.

The defaults are ε = 0.1 and τ = 0.3 in cost units, chosen on tuning seeds 100–104. Every number on this page comes from seeds 0–2, which were not used for tuning.

</details>

## The enhancements

Each one is a single switch on top of the default, and each is scored on its own.

- **Breadth marginals.** Some targets genuinely cover many sources, such as a broad "policies and procedures" control. With equal capacities they look oversubscribed. This switch gives each target as much capacity as the mapping already uses it (plus one), and each source as much mass as it has links. It is the version registered as the `unbalanced_ot` plug-in.
- **Co-cluster mask.** Spectral co-clustering of the similarity matrix (Dhillon 2001) finds concept groups shared by both corpora without any labels, and moving mass between groups costs extra. You can bring your own groups instead, such as EuroVoc or FIBO concepts.
- **Structure (fused Gromov–Wasserstein).** Clauses that sit close together in one corpus should land close together in the other. This adds that agreement to the cost, by a linearised approximation.
- **Top-k sparse.** Only each clause's 10 cheapest routes are kept. This is the path that scales to very large corpora.

[[fig ot-mask]]

## What we measured

The same tests the rest of lblkit faces, on two corpus pairs: **NIST 800-171 → 800-53** with the official links, and **CFTC → EU margin units** (the texts are paraphrases, not the official wording). Every score is set against simpler scores that use no transport at all:

- **Popularity prior:** a link to a target the mapping rarely uses is suspect. It knows nothing about the text.
- **Similarity × popularity:** the similarity of the link times its target's popularity. The scout card's drop rule was that transport is not worth keeping if it never beats this.
- **Similarity ÷ source's best:** each link's similarity divided by the best similarity its source has to any target. Transport's cost is scaled in a similar way, so this asks whether the plan adds anything beyond that rescaling.
- **The same plan with no competition:** targets may absorb any amount of mass, so sources stop crowding each other out. If competition is what helps, this should do worse.

[[ref auc]]

### Which links are wrong?

Ten percent of the mapping's links are moved to a wrong target: a random one, one from the same family, or the most similar wrong one (the hard cases). Pick the case from the menu.

[[chart ot-verify]]

- **On NIST, transport beats lblkit's weak-link score on wrong links that look right, but a simple rescaling does as well.** When the wrong target is the most similar one, the plug-in scores [[onum "flag wrong links" auc ot:unbalanced+breadth nist T4]], against [[onum "flag wrong links" auc lblkit_weak nist T4]] for lblkit's weak-link score and [[onum "flag wrong links" auc "judge x prior" nist T4]] for similarity × popularity. Dividing each similarity by the source's best match scores [[onum "flag wrong links" auc "relative similarity" nist T4]], and the plan with no competition [[onum "flag wrong links" auc "ot:unbalanced+breadth (no competition)" nist T4]]. Plans with more competition do worse here, not better: balanced transport scores [[onum "flag wrong links" auc ot:balanced nist T4]] and partial [[onum "flag wrong links" auc ot:partial nist T4]]. On the easier cases everything is near 1.
- **On CFTC → EU, transport loses to a popularity count.** The EU articles map onto a few heavily used CFR sections, so a link to a rarely used section is already suspect: the popularity prior alone scores [[onum "flag wrong links" auc "popularity prior" cftc_units T0]] on random wrong links, the plug-in [[onum "flag wrong links" auc ot:unbalanced+breadth cftc_units T0]]. With look-alike wrong links, transport falls below chance ([[onum "flag wrong links" auc ot:unbalanced+breadth cftc_units T4]]), as does every score that reads only the text, while lblkit's mapping-context check holds at [[onum "flag wrong links" auc mapping_context cftc_units T4]].
- **Of the switches, breadth marginals help most** (CFTC random wrong links: [[onum "flag wrong links" auc ot:unbalanced cftc_units T0]] without, [[onum "flag wrong links" auc ot:unbalanced+breadth cftc_units T0]] with). Top-10 sparse is level with the dense plan on NIST. The co-cluster mask and the structure term both lose some of the look-alike result on NIST.

### The kill tests

[[chart ot-kill]]

- **Does the plan beat similarity × popularity?** On NIST, yes, on the hard cases: by [[onum "plan minus judge x prior" auc_gain ot:unbalanced+breadth nist T4]] on look-alike wrong links. On CFTC → EU, no, at any tier: [[onum "plan minus judge x prior" auc_gain ot:unbalanced+breadth cftc_units T0]] on random wrong links. So the card's drop rule does not trigger.
- **Does competition for targets do the work?** No. On NIST look-alikes the plan is level with the same plan without competition ([[onum "plan minus no competition" auc_gain ot:unbalanced+breadth nist T4]]) and with similarity ÷ source's best ([[onum "plan minus relative similarity" auc_gain ot:unbalanced+breadth nist T4]]). The gain over lblkit's weak-link score comes from comparing each link with its source's best match, which a one-line score can do. The only place competition might help is CFTC look-alikes ([[onum "plan minus no competition" auc_gain ot:unbalanced+breadth cftc_units T4]], an interval that includes zero), where every text score is below chance anyway. This kill test fails.
- **Does the plan's signal come from the text?** Each source is given another source's similarity row, so only the mapping's shape is left. The plan should then do no better than the popularity prior. Its estimate falls below the popularity prior on every tier and both pairs (for example [[onum "rows shuffled minus popularity" auc_gain ot:unbalanced+breadth nist T4]] on NIST look-alikes), so this test passes: the plan is not quietly reading popularity off the mapping.

### A clause with no link: real gap or missing link?

Some sources lose their links but keep their targets (a link nobody made), others lose their targets too (a real gap). A useful gap score puts the real gaps first. This is the question lblkit's [uncovered check](gaps.html) answers today.

[[chart ot-gaps]]

- **On NIST, transport is level with the best similarity and with lblkit's check**: [[onum "gap vs missing link" auc ot:unbalanced+breadth nist T0]] against [[onum "gap vs missing link" auc "1-max_sim:tfidf_word" nist T0]] and [[onum "gap vs missing link" auc lblkit_conformal nist T0]]. It falls behind when the targets are reworded ([[onum "gap vs missing link" auc ot:unbalanced nist T2]] against [[onum "gap vs missing link" auc "1-max_sim:tfidf_word" nist T2]]).
- **Its likely-gap calls keep their promise on NIST.** At α = 0.1 the plug-in's false share is [[onum "likely-gap calls" fdp ot:unbalanced+breadth nist T0]] and it finds [[onum "likely-gap calls" recall ot:unbalanced+breadth nist T0]] of the real gaps, against [[onum "likely-gap calls" fdp lblkit_conformal nist T0]] and [[onum "likely-gap calls" recall lblkit_conformal nist T0]] for lblkit's check.
- **The CFTC numbers cannot be read.** The EU articles share their CFR sections, so deleting one article's targets orphans most of the others. Only 7 missing-link cases are left across three seeds, and the intervals span most of the scale. No method makes a likely-gap call there.
- **The structure term and top-10 sparsity hurt gap scores on NIST** ([[onum "gap vs missing link" auc ot:unbalanced+fgw0.3 nist T0]] and [[onum "gap vs missing link" auc ot:unbalanced+top10 nist T0]]): both move mass onto routes a gap clause should not have.

### Clauses the real mapping never cites

There is no planted gap here. The CFTC determination found every EU element comparable, so the card's kill test on real gaps cannot be run. The nearest stand-in is the clauses the mapping never cites: 10 of 44 EU articles and 43 of 79 US units, and 859 of 1,014 800-53 controls on NIST. The methods get no mapping.

[[chart ot-natural]]

- **NIST:** transport ranks uncited controls first as well as the best similarity does ([[onum "uncited vs cited (target)" auc ot:unbalanced nist T0 variant="no mapping;"]] against [[onum "uncited vs cited (target)" auc "1-max_sim:tfidf_word" nist T0]]).
- **CFTC → EU:** both are weak, around 0.6 to 0.7, with wide intervals. Never cited is not the same as no counterpart.
- Giving the plug-in the full mapping lifts NIST to [[onum "uncited vs cited (target)" auc ot:unbalanced+breadth nist T0 variant="full mapping"]], but that is partly circular: its capacities come from the same citations.

### Proposing links and speed

With no mapping, ranking each source's targets by where the plan sends its mass finds a right target in the top three as often as similarity does on NIST ([[onum "rank targets" hit@3 ot:unbalanced nist T0]]), and less often on CFTC → EU at the first place ([[onum "rank targets" hit@1 ot:unbalanced cftc_units T0]] against [[onum "rank targets" hit@1 tfidf_word cftc_units T0]]).

A solve on NIST (97 × 1,014 clauses) takes [[onum "seconds per solve" seconds ot:unbalanced nist -]] in NumPy, [[onum "seconds per solve" seconds ot:unbalanced+top10 nist -]] with top-10 sparsity and [[onum "seconds per solve" seconds ot:unbalanced+fgw0.3 nist -]] with the structure term. Every solve converged. The eval ran without the Rust core, which gives the same answers to 1e-15.

At larger sizes the Rust core (PyO3) is what makes this practical. On a 4-core machine (`benchmarks/ot_speed`):

- **Dense unbalanced:** 12 to 27 times faster than NumPy (8,000 × 8,000 in 4.5 s against 106 s). POT's scaling-domain solver is as fast at moderate ε; the log domain is what keeps the answer right at small ε.
- **Partial transport:** about 90 times faster than POT's log-domain version at 1,000 × 1,000, and 140 times at 2,000.
- **Top-k sparse:** a million clauses a side with 32 neighbours each solves in 13 s.

### Two follow-ups

**Structure from the mapping** (`lblkit.ot.mapstruct`, plug-in `ot_mapping_structure`). The fused Gromov–Wasserstein term takes each corpus's geometry from the mapping graph instead of the text: two targets are close when the same sources cite them, two sources when they link the same targets. Each link is scored with that link left out. Wrong-link AUC, 3 seeds (`benchmarks/ot_dev/mapstruct_eval.py`):

| | NIST, random | NIST, look-alike | CFTC → EU, random | CFTC → EU, look-alike |
|---|---|---|---|---|
| Structure from the mapping | 0.99 | 0.92 | 0.96 | **0.97** |
| lblkit's mapping-context check (default) | 1.00 | 0.78 | 1.00 | 0.93 |
| Nearest neighbour | 1.00 | 0.92 | 0.79 | 0.15 |
| Kill test: mapping rewired at random | 0.99 | 0.90 | 0.60 | 0.67 |
| Kill test: text geometry instead | 0.99 | 0.91 | 0.28 | 0.31 |

On CFTC → EU this is the best look-alike checker in lblkit, and both kill tests pass: scramble the mapping or swap in text geometry and the gain is gone. Leave-one-out matters (without it, about 0.65). It is behind the default on random wrong links. On NIST the mapping is close to one-to-one, so there is no structure to use and it falls back to text. Co-link support alone scores about the same on CFTC, so most of the gain is the mapping's structure; transport adds little on top.

### Why did the plan starve this link?

`lblkit.ot.explain.explain_links(src, tgt, mapping)` gives every link the plan's own reason, split exactly into three parts.

**The idea.** For each source clause, the plan is a vote over targets. Three things decide how the source's mass is shared out: how alike the wording is, whether the target sits where the rest of the mapping says it should (structure), and how many other sources are competing for that target. A link gets flagged when a rival target takes the mass that should have gone to it. The explanation says which of the three moved it there.

**Why it is exact.** An entropic plan is a softmax for each source. With the reference lblkit uses, the share of source *i*'s mass that goes to target *j* is softmax over *j* of

u_ij = − (1 − α) C_text[i, j] / ε − α Z[i, j] / ε + (g_j + ε log b_j) / ε

The source's own potential cancels out. That leaves three additive utilities: wording, structure, and the target's dual price *g_j*, which is low for a contested target. For a link and its strongest rival, log(share of the link / share of the rival) is exactly the sum of the three differences, so nothing is approximated. The score is 1 − k · share · sent (clipped), so the split carries straight over to it. This is the same idea as reading a multinomial logit's coefficients, applied to a transport plan.

An example from the CUAD pair, with a look-alike wrong target planted (seed 100): clause 0007 was moved to *license grant*. Its score is 1.0, with this reason: "The plan gives this link 0% of its fair share of the source's mass. competitive restriction exception takes over 1000x more; what tips it there: 95% the mapping's structure, 5% competition for the targets (the wording favours this link)." With the structure term dropped, the score is 0.0. The wording alone would have passed it.

**Does it name the right clue?** We planted wrong links two ways, swapping in a random target (T0) or the most similar target the source does not link (T4). Then we recorded which clue the explanation blames for each planted link the plan flags (`benchmarks/ot_explain`, seeds 100–102):

[[chart ot-explain]]

- **The explanation describes the method, not the world.** Where the mapping is redundant, the method gives structure almost all the weight: α is 0.85–0.99 on ATT&CK, KEV, ICS and CFTC. There, structure gets the blame for random swaps too, because it is what catches them. On NIST (α 0.03) the wording catches nearly everything.
- **Where both clues carry weight, the blame follows the plant.** On CUAD (α 0.42), the wording is blamed for 52% of flagged random swaps but only 31% of look-alikes. Structure and competition take over for the look-alikes.
- **Should the structure weight be capped? No.** At α near 0.99, `ot_mapping_structure` hardly reads the text, so we tried capping α at 0.5, 0.7 and 0.85 (`benchmarks/ot_explain/structure_cap.py`, same seeds). It is a trade, not a fix. A cap of 0.5 helps random and same-section swaps a little (ATT&CK same-section 0.83 → 0.86, ICS 0.76 → 0.79), but it costs look-alikes much more (ATT&CK 0.88 → 0.61, ICS 0.67 → 0.51, CFTC 0.96 → 0.89). The redundancy weight stays.

**Counterfactuals are approximate.** `score_without_structure` drops one clue but keeps the dual prices fixed. A fresh solve with the structure weight at 0 also moves the prices. Compared with a fresh solve, the two agree on the direction of the change for 55–92% of links (Spearman 0.51–0.73) on the five pairs where structure carries weight. On NIST the structure weight is near 0, so both changes are near 0 and the comparison means nothing. Use the counterfactual to see what a clue did inside this plan, not as a prediction of a rerun.

**Transport between concept clusters** (`lblkit.ot.hier`, plug-in `ot_concept_clusters`). Cluster each corpus, transport between clusters, then within matched pairs. It lifts CFTC → EU look-alikes from below chance to chance (0.50; random clusters of the same sizes 0.28). It never beats nearest neighbour on gaps, and on NIST it is worse (look-alikes 0.81).

## Where it breaks

- **When a rescaled similarity already says it.** As a weak-link check, the plan's advantage over lblkit's current score is matched by dividing each similarity by the source's best match. That rescaling is the cheaper fix for lblkit's weak-link score.
- **When popularity already says it.** If a few targets carry most of the mapping, a count of how often each target is used beats the plan at spotting random wrong links. Check how concentrated your mapping is first.
- **When the right link is not the most similar pair.** On the paraphrased CFTC texts every text-only score, transport included, ranks look-alike wrong links as right. Only the mapping's own context catches them (the default check, or the structure-from-the-mapping follow-up above).
- **Transductive.** The plan depends on the whole batch. Adding or removing clauses changes other clauses' scores.
- **Approximate error control.** The likely-gap calls compare against the clauses the mapping links, treated as covered. They are only roughly exchangeable with the clauses under test.
- **The structure term is a heuristic.** It linearises fused Gromov–Wasserstein; it is not the exact unbalanced version (Séjourné, Vialard & Peyré 2021), and in this eval it did not help.
- **Shared targets defeat planted gaps.** Where many sources share each target, deleting targets to plant a gap orphans other sources, so gap tests on such pairs need real, independently labelled gaps.

## Use it

```python
from lblkit.ot import OTConfig, align

res = align("eu.md", "us.md", "mapping.csv", OTConfig(marginals="breadth"))
res.findings                 # weak_link, uncovered and unmapped_target findings
res.alignment.source_gap     # one number per source clause
res.alignment.plan           # the soft many-to-many alignment
```

Each switch is one field of `OTConfig`:

| switch | what it does |
|---|---|
| `mode` | `"unbalanced"` (default), `"partial"` (with `mass`) or `"balanced"` |
| `marginals="breadth"` | target capacity from how often the mapping uses it; source mass from its link count |
| `mask="cocluster"` | label-free concept groups; pass `strata=` to `align` to use your own |
| `structure=0.3` | fused Gromov–Wasserstein weight; `structure_from="groups"` uses a clause hierarchy |
| `topk=10` | keep each clause's k cheapest routes (sparse solve) |
| `backend` | `"auto"` uses the Rust core when it is installed |

On a cost matrix directly: `lblkit.ot.unbalanced(C, a, b, ...)`, `partial(C, a, b, mass, ...)` and `balanced(C, a, b, ...)` return the plan. The Rust core is used when `lblkit-ot-rs` is installed (`pip install ./rust/lblkit-ot-rs`).

To rerun these numbers: `python -m eval.suite.ot --cards` (writes `eval/suite/results/ot.csv` and the plug-in's score card).
