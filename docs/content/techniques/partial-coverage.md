---
title: Partial coverage and missing topics
kicker: technique · partial, combination, rough sets, JSM
order: 4
tool: lblkit gaps · partial_coverage, combination_gap, inconsistent_coverage, gap_pattern
answers: Which links cover only part of a clause, and is a whole topic missing?
status: untested
color: blue
plugins: tfidf_word
dek: Four older methods that reason about sets of terms rather than scores. They point a reviewer at half-covered clauses and at topics nobody mapped. They run in every audit, but none of them is on the eval board yet.
---

<p><span class="status untested">not on the eval board yet</span> Read their findings as leads for a reviewer, not as tested claims.</p>

## The idea

A clause can be linked and still only half covered. "Exchange initial margin *and segregate it*" linked to a target that only says "exchange initial margin" is covered on paper and missing the second duty. These methods look at which key terms each clause has, and at which combinations of terms the other side ever puts together.

## Partial coverage: the element check

List the source clause's key terms. If none of its linked targets mention some of them, the link is partial, and the finding names the missing terms.

## Combination gaps: formal concept analysis

The target may mention every term somewhere, just never together. Formal concept analysis builds the lattice of term groups that appear together in some target clause. If the source's full set of terms is not in that lattice, the target holds pieces of the duty in different places but never the whole thing.

[[fig fca]]

[[ref lattice]]

## Inconsistent coverage: rough sets

Group source clauses that read alike. If most of a group is mapped and one member is not, that member is suspicious, and the targets of its neighbours are good candidates. Rough-set theory gives the words for this: the group is "roughly" mapped.

[[fig rough]]

[[ref rough]]

## Missing topics: the JSM method

This one comes from Soviet-era work on learning from examples. Compare the unmapped clauses with the mapped ones. A combination of terms that several unmapped clauses share and no mapped clause has is a hypothesis: a whole topic the mapping skipped. A "dead-end" test then throws out hypotheses that a single counter-example breaks.

[[fig jsm]]

[[fig deadend]]

[[ref deadend]]

On the toy example, JSM finds that both unmapped clauses (11(6) and 11(9)) and none of the mapped ones share a pattern around *portfolio* and *perform*. The real missing topic is portfolio compression, so the lead points the reviewer at the right place, but the evidence is two clauses.

[[ref sets]]

## Why they are not on the board

Each needs labelled cases of partial coverage or missing topics, and our benchmarks label links, not halves of links. Building those labels is on the list. Until then, treat these as a reviewer's pointer.

## Use it

```python
result = audit("eu.md", "us.md", "mapping.csv",
               checks=("partial", "combination", "rough", "jsm"))
```
