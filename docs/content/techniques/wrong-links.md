---
title: Wrong links
kicker: technique · verify
order: 2
tool: lblkit gaps · weak_link
answers: Which of the links someone drew are most likely wrong?
status: tested
color: red
plugins: mapping_context, venn_abers
dek: Every link gets a score for how likely it is to be wrong. The score mixes three text clues with one clue from the shape of the mapping itself, which is what catches wrong links that read just like right ones.
---

## The idea

A wrong link usually gives itself away in one of three ways:

1. **It is no more alike than a random pair.** If plenty of random clause pairs are this similar, the link has no support from the text.
2. **A better partner exists.** If the chosen target is only the 6th closest, someone probably picked the wrong one.
3. **Key words are missing.** If the source talks about "reconciliation" and the target never does, the target probably does not cover it.

[[chart toy-weak]]

On the toy example, the link from Article 11(8) (portfolio reconciliation) to § 45.3(a) (swap data reporting) is high on all three. lblkit flags it and suggests § 23.502(a), which is about reconciliation.

## The hard case: look-alikes

Those three clues all read text. They fail when a wrong target reads *more* like the source than the right one does. That happens a lot between two rulebooks: the clause next door often uses the same words for a different duty.

[[fig lookalike]]

The fix uses a clue that does not read text at all. When two documents are mapped piece by piece, a source clause's targets come in groups that other source clauses also link to. A link whose target nobody else links alongside the source's other targets is out of place, however well it reads. That is the [[link mapping_context]] plug-in, and it is on by default.

Two more clues that do not read text came later: **reading order** (a link whose target jumps away from where the neighbouring links point) and **two-step paths** through the mapping. By default lblkit also learns, from decoy links swapped into your own mapping, how much to trust each clue on your pair of documents. Both are explained on [Why was this link flagged?](explain.html), with held-out numbers on seven corpus pairs.

It only helps when the mapping has that kind of structure. lblkit measures how much structure there is (the share of links whose source has other targets and whose target has other sources) and leans on the context clue only that much. On a one-to-one mapping the score is the text-only score.

<details class="math" markdown="1">
<summary>The maths, if you want it</summary>

**Text-only weak score** for a link with similarity s, rank r among the source's candidates, and share m of the source's key terms missing from the target:

weak = 0.45 · chance + 0.35 · min(1, log(1+r) / log(51)) + 0.20 · m

where chance = P(a random pair of clauses is at least as similar as s), estimated from 20,000 random pairs. If the mapping gives its own score for the link, it is blended in at 20%.

**Context.** For link (s, t), co-link support is the average Jaccard overlap between the set of sources that link t and the set of sources that link each of s's other targets (s itself left out). Redundancy λ is the share of links whose source has another target and whose target has another source.

weak_with_context = (1 − λ) · weak + λ · (0.3 · weak + 0.7 · (1 − support))

The 0.3 was fitted on one half of the look-alike runs and checked on the other half.

</details>

[[ref jaccard]]

## How we know it works

We take a mapping with known right answers, swap some targets for wrong ones, and see whether the wrong links get higher scores than the right ones (AUC). The wrong targets get harder tier by tier: random at T0, same section at T3, the most similar wrong target at T4.

[[evidence component=verify metric=auc methods=lblkit_weak+context,lblkit_weak,context:colink,1-sim:tfidf_word,random tiers=T0,T1,T2,T3,T4]]

[[ref auc]]

The look-alike tier in detail, with each of its four versions:

[[evidence component=verify metric=auc methods=lblkit_weak+context,lblkit_weak,context:colink tiers=T4 variants=all]]

What the charts say:

- **Easy wrong links are caught.** At the base tier the default score reaches [[num verify nist T0 lblkit_weak+context auc]] on NIST and [[num verify cftc_units T0 lblkit_weak+context auc]] on the EU–US articles.
- **On EU–US, text alone is fooled by look-alikes.** The text-only score falls to [[num verify cftc_units T4 lblkit_weak auc]]: worse than a coin flip, so it trusts the wrong links more. With mapping context it recovers to [[num verify cftc_units T4 lblkit_weak+context auc]].
- **On NIST, context adds nothing**, because NIST's mapping has little of the structure it needs. Context alone scores [[num verify nist T4 context:colink auc]] there.
- **Thinned mappings undo the fix.** When half the EU–US links are removed, there is too little structure left, and the default score falls to [[num verify cftc_units T4 lblkit_weak+context auc variant=thinned]].

## Limits

- Context needs a mapping where sources have several targets and targets several sources. One-to-one mappings get no help.
- It cannot fix a look-alike when the whole block of links was drawn wrong together.
- The score is a ranking, not a probability. To get a probability, fit [[link venn_abers]] on labelled links from the same pair of documents; see [calibration](calibration.html).

## Use it

```python
result = audit("eu.md", "us.md", "mapping.csv")          # context on by default
result.link_table.sort("weak_score", descending=True).head(10)
```
