---
title: Cycles
kicker: technique · round trip, triangle
order: 7
tool: lblkit gaps · cycle_inconsistency
answers: Do several mappings between the same documents agree with each other?
status: untested
color: blue
plugins:
dek: When you have more than one mapping, A to B and B to A, or A to B to C and A to C, they should agree. Where they do not, at least one of them has a mistake, and the disagreement tells you where to look.
---

<p><span class="status untested">not on the eval board yet</span> The checks are exact set logic, so they do what they say; what is untested is how many real mistakes they catch.</p>

## The idea

[[fig cycles]]

- **Round trip.** If the EU-to-US mapping links Article 11(1) to § 23.152(a), the US-to-EU mapping should link § 23.152(a) back to Article 11(1). If it sends it somewhere else, one of the two is wrong.
- **Triangle.** If you have EU to US, US to a third framework, and EU to that framework directly, the direct link should match some path through the middle. A direct link with no path, or a path with no direct link, is a lead.
- **Synchronisation across many mappings.** With three or more documents mapped one to one, a spectral method finds the most consistent set of maps and shows which individual links disagree with it.

These need no text at all: only the links. That makes them a good cross-check on any similarity-based finding.

<details class="math" markdown="1">
<summary>The maths, if you want it</summary>

Round trip: for each link (a, b) in A→B, if B→A maps b at all and does not map it to a, report it.

Triangle: compose A→B and B→C as relations; compare the composition with A→C in both directions.

Synchronisation (Pachauri, Kondor and Singh, 2013): stack all pairwise one-to-one maps as permutation matrices in one big block matrix; its top eigenvectors give a consistent set of maps, which are then rounded back to permutations. It needs one-to-one maps among at least three corpora.

</details>

## Use it

```python
result = audit("eu.md", "us.md", "eu_to_us.csv",
               reverse="us_to_eu.csv",                       # round trip
               via=("eu_to_basel.csv", "basel_to_us.csv"))   # triangle through a third document
```
