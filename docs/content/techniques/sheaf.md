---
title: Do the links fit together?
kicker: technique · mapping consistency
order: 15
tool: lblkit.sheaf · score_links, consistency, suggest_targets
answers: Which links in a mapping do not fit with the rest of it, how consistent is the mapping as a whole, and where should an unmapped clause land?
status: experimental
color: amber
plugins: sheaf_consistency
dek: A mapping is a lot of local claims: this clause goes there. Sheaf thinking asks whether those claims glue together. Clauses that sit together in the source should land together in the target. lblkit scores every link by how badly it breaks that, using four readings of "together", weighted by the mapping itself with no labels. It is the strongest check for look-alike wrong links across both benchmark pairs (best or tied on five of six cells), gives one mapping-level number that rises with the share of wrong links where wording alone points the wrong way, and places unmapped clauses better when the wording is weak. It does not win every cell, and the page says where it loses.
---

## The question

Most link checks look at one link at a time: does this source clause read like that target clause? That misses the most expensive mistake, a **look-alike**: a target that reads very much like the source but is the wrong one. A wording check passes it, often with a higher score than the right link.

A person catches it a different way. They look at the neighbourhood: "the rest of Article 3 went to § A, why did this one go to § B?"

[[fig sheaf-glue]]

That is the sheaf picture (Hansen & Ghrist 2019, "Toward a spectral theory of cellular sheaves"). Put a small piece of data on every clause: where it lands. Put a rule on every edge between neighbouring clauses: their landing spots should agree. A mapping is consistent when the local pieces glue into one global picture. The places where they do not glue are the tears, and those are the links to look at.

## Four ways to be neighbours

"Land near each other" needs a meaning, and no single meaning works everywhere. lblkit uses four, all read from what you already have: the clause texts, the clause ids, and the mapping.

[[fig sheaf-vote]]

- **Wording.** How much the source reads like each target (TF-IDF by default; pass any similarity matrix).
- **Section tree.** Clause ids are paths ("AC-2(4)" is AC → 2 → 4, "Article 11(2)" is 11 → 2). A target close in the tree to the clause's *other* targets gets a vote.
- **Co-citation.** Targets that other sources cite together with this clause's other targets get a vote. This is the mapping's own memory of what belongs together.
- **Neighbours.** Where the clause's source-side neighbours (its tree siblings and clauses that share targets with it) land. A harmonic solve (Zhou et al. 2004) fills in landing spots for neighbours that have no links yet, which is what lets it place unmapped clauses.

Every vote for a link is computed with that link hidden, so a link never votes for itself.

**Who decides how much each channel counts?** The mapping does. lblkit fits one weight per channel so that the channels together predict the mapping's own links as well as possible (a conditional logit, McFadden 1974). No labels, no planted errors, nothing per corpus. A mapping whose authors followed the section structure gives the tree a big weight; one that follows co-citation gives that the weight.

[[chart sheaf-weights]]

NIST 800-171 reuses 800-53's wording, so wording carries almost everything there. The EU margin rules were drafted separately from the CFTC rules, so co-citation carries as much as wording there. The same code, fitted on each mapping's own links, found that.

<details class="math" markdown="1">
<summary>The math, for the curious</summary>

Source clauses s, target clauses t, links M (0/1). For link (s, t) the candidates are every target except s's other linked targets. Each channel k gives a score F<sub>k</sub>(s, ·) over the candidates, computed with row s of M hidden. The structural channels enter as log(ε + v / max v), ε = 0.05, so they act as multiplicative votes.

p(t | s) = exp(Σ<sub>k</sub> w<sub>k</sub> F<sub>k</sub>(s, t)) / Σ<sub>t′</sub> exp(Σ<sub>k</sub> w<sub>k</sub> F<sub>k</sub>(s, t′)),  w ≥ 0

The weights maximise Σ log p over the mapping's own links (projected Newton with backtracking, a small ridge). A link's discord is −log p(t | s). The per-channel breakdown w<sub>k</sub>(F<sub>k</sub>(s, best alternative) − F<sub>k</sub>(s, t)) says which channel objects.

**The sheaf part.** The neighbours channel is a harmonic extension. Let W be the source-side graph (tree kernel plus co-linking), D its degrees, L = D − W its Laplacian, and Y the landing distributions of mapped clauses. Z solves (D<sub>m</sub> + λL)Z = D<sub>m</sub>Y, with D<sub>m</sub> the degrees restricted to mapped clauses: the smoothest assignment of landing spots that agrees with the known ones. With an identity restriction map this is the sheaf Laplacian's harmonic extension; L's quadratic form, Σ W<sub>ij</sub>‖z<sub>i</sub> − z<sub>j</sub>‖², is the sheaf's energy, and a high-energy edge is a tear.

**Tree kernel.** Each clause is the set of its id prefixes, weighted by idf (a prefix every clause shares carries no information); kernel = cosine. Flat ids ("Article 7") give a zero kernel and the tree channel simply drops out.

**Mapping index.** consistency() averages discord over links and reports it next to the same average with wording alone, so you can see how much of the inconsistency the structure explains.

</details>

## What we measured

The same benchmark cells as the rest of lblkit: the NIST 800-171 → 800-53 official mapping, and EU margin RTS → CFTC rules (paraphrased texts, see the benchmark notes). Wrong links are planted in 10% of the mapping, at random, in the same section, or at the most similar wrong target (look-alikes). All settings were chosen on tuning seeds 100–104; everything below is on held-out seeds 0–2 that nothing was tuned on. `python benchmarks/sheaf_dev/eval.py test` reproduces it.

### Flagging wrong links

[[chart sheaf-links]]

- **Look-alikes on NIST: best of every method here.** [[snum link sheaf_consistency nist T4]], against [[snum link "nearest neighbour" nist T4]] for wording alone, [[snum link ot_mapping_structure nist T4]] for transport on the mapping graph, and [[snum link "mapping_context (default)" nist T4]] for today's default.
- **Look-alikes on EU → CFTC: level with the best.** [[snum link sheaf_consistency cftc_units T4]], against [[snum link "co-link only (gaps.context)" cftc_units T4]] for co-link support and [[snum link ot_mapping_structure cftc_units T4]] for mapping-graph transport. Wording alone scores [[snum link "nearest neighbour" cftc_units T4]] there: it prefers the look-alike to the right link.
- **One method for both pairs.** Wording checks fail on EU → CFTC, and structure-only checks fail on NIST (co-link [[snum link "co-link only (gaps.context)" nist T4]]). Today's default is weak on NIST look-alikes. Transport on the mapping graph is the closest all-rounder, and this method is ahead of it on five of the six look-alike cells, by the most on NIST (look-alikes with the wording paraphrased: [[snum link sheaf_consistency nist T4p]] against [[snum link ot_mapping_structure nist T4p]]). It fits its weights to each mapping, so nothing was set per corpus.
- **Where it loses.** Look-alikes drawn from the neighbours' own targets on EU → CFTC: [[snum link sheaf_consistency cftc_units T4b]], against [[snum link ot_mapping_structure cftc_units T4b]] for mapping-graph transport and [[snum link "co-link only (gaps.context)" cftc_units T4b]] for co-link support. Those wrong targets sit inside the very neighbourhood the method trusts, so its structural votes partly back them.

### Where the gain comes from: kill tests

If structure does the work, breaking the structure should remove the gain. Two kills: shuffle the clause ids (the section tree becomes noise), and rewire everyone else's links at random (co-citation and neighbours become noise).

[[chart sheaf-kill]]

- **EU → CFTC: the mapping structure is the whole story.** Rewire the other links and look-alike AUC falls from [[snum link sheaf_consistency cftc_units T4]] to [[snum link "KILL mapping rewired" cftc_units T4]]. Drop the co-citation channel alone and it falls to [[snum link "ablation: no cocite channel" cftc_units T4]].
- **NIST: most of the gain is the scoring rule, a little is structure.** The same scoring with wording only (each link judged against the other candidates, with the clause's other targets set aside) already scores [[snum link "text channel only" nist T4]] on look-alikes, against [[snum link "nearest neighbour" nist T4]] for plain nearest-neighbour. The structural channels add the rest, up to [[snum link sheaf_consistency nist T4]]. Shuffled ids cost little ([[snum link "KILL tree ids shuffled" nist T4]]): the method falls back on wording, as it should.
- **Honest note.** On NIST look-alikes drawn from neighbours' targets, wording alone ([[snum link "text channel only" nist T4b]]) edges out the full method ([[snum link sheaf_consistency nist T4b]]), for the same reason as above.
- **The harmonic solve adds nothing to link checks here** ([[snum link "ablation: section without harmonic solve" cftc_units T4]] without it), because nearly every source clause in these mappings already has links. It earns its keep when placing unmapped clauses, below.

### One number for a whole mapping

`consistency(...)["index"]` is the mean discord over all links. It should rise as a mapping gets worse. We corrupted 0–30% of each mapping and checked the rank correlation of the index with the corrupted share (1.0 = perfectly ordered).

[[chart sheaf-mapping]]

- **It rises in all four settings:** [[snum mapping sheaf_index nist random]] and [[snum mapping sheaf_index nist lookalike]] on NIST (random and look-alike corruption), [[snum mapping sheaf_index cftc_units random]] and [[snum mapping sheaf_index cftc_units lookalike]] on EU → CFTC.
- **The mean wording score points the wrong way** on EU → CFTC look-alikes ([[snum mapping nn_mean cftc_units lookalike]]): a mapping full of look-alikes *reads* better than the true one. Anyone gating a mapping on average similarity would approve it.

### Placing unmapped clauses

`suggest_targets(...)` ranks targets for clauses with no links, from their neighbours' landing spots. We hid all links of 20% of source clauses, with the wording paraphrased so it is weaker, and asked for the right target in the top three.

- **EU → CFTC: better than wording.** Right target in the top three for [[snum suggest sheaf cftc_units hit3]] of hidden clauses, against [[snum suggest "nearest neighbour" cftc_units hit3]] for nearest neighbour. Top one is level ([[snum suggest sheaf cftc_units hit1]] for both). Only 21 hidden clauses per run, so the intervals are wide.
- **NIST: nothing to gain.** Wording already finds the right target in the top three every time.

## Using it

```python
from lblkit.sheaf import score_links, consistency, suggest_targets

flags = score_links(src, tgt, mapping)          # one row per link: score, p, best_alternative, disagree_<channel>
report = consistency(src, tgt, mapping)          # index, text_index, excess, fitted weights, per-source table
ideas = suggest_targets(src, tgt, mapping, k=5)  # ranked targets for clauses with no links
```

`disagree_cocite` and friends say which channel objects to a link, so a reviewer sees "the rest of Article 3 went to § A" rather than a bare number. As a plug-in it is `sheaf_consistency`, a link scorer, marked experimental.

**When to reach for it:** whenever look-alikes are the worry, and especially when you do not know in advance whether wording or structure carries your mapping. **When not to:** on a mapping with very few links per clause and flat ids, there is no structure to read, and it is just a careful wording check.
