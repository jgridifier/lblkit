---
title: Finding candidates
kicker: technique · retrieve
order: 1
tool: lblkit gaps · similarity plug-ins
answers: For this clause, which clauses on the other side are worth reading?
status: tested
color: teal
plugins: tfidf_word, tfidf_char, bm25, ncd
dek: Every other check starts from one number per pair of clauses, how alike they read. This page is about that number, and how good it is at putting the right partner near the top.
---

## What's ours

- **Conformal candidate sets.** Every suggestion list comes with a set that holds the right target about 90% of the time when a link was forgotten (exactly, with `set_exact=True`), calibrated on your own mapping, small when the match is clear and long when it isn't. Held out, it keeps the promise, and picks per pair how to measure "unclear" so the sets stay short (KEV mean 48 → 8 targets).
- **A word bridge, neighbour votes and reading order learned from the mapping**, blended by cross-validation (below). Reading order lifts DFARS → FAR with titles stripped from 54% to 77% right target in the top 3, and its 90% shortlists from 127 targets to 23 on average.

## The idea

If two clauses share rare words, they are probably about the same thing. "Variation margin" is rare in a rulebook; "shall" is everywhere. So shared rare words count for a lot and shared common words count for almost nothing. That one idea, called TF-IDF, ranks the other side's clauses for each clause, best first.

lblkit uses this ranking in three places: to suggest a better target for a weak link, to offer candidates for a clause with no link, and as the "rank" part of the [wrong-link score](wrong-links.html).

## See it on the toy example

Each row is a source clause, each column a target clause. Darker means more alike. The drafted links are outlined.

[[picture tfidf_word]]

## When the two sides use different words: learn them from your mapping

TF-IDF needs shared words. An ATT&CK technique says "spearphishing attachment"; the 800-53 control that stops it says "security awareness training". They share almost nothing, so on the new cross-domain pairs plain similarity finds the right control in the top 3 for only about a third of techniques.

But if you are auditing a mapping, someone has already drawn most of the links, and every link is an example of which words on one side go with which words on the other. `lblkit.gaps.suggest` learns that word bridge from your own links (the way statistical translation learns word pairs from parallel text, IBM Model 1, 1993) and uses it to rank targets for the clauses nobody has linked yet.

- **It explains itself.** `sug.why(source, target)` lists the word pairs behind each suggestion and how many of your links taught each one: on the EU–US margin rules, Article 11 is pointed to § 23.154 because "model" on the EU side went with "model" and "approved" on the US side in 13 and 9 links.
- **It decides for itself how much to trust the bridge.** It hides a fifth of your linked clauses, learns from the rest, and checks which blend of bridge and plain similarity finds their real targets best; repeated five times. Where the two sides already share words (NIST 800-171 and 800-53) the blend falls to zero and nothing changes.

**Ask the neighbours too.** Clauses that read alike tend to be filed under the same targets: a sub-technique and its siblings, a contract clause and the other clauses of its category. So each unlinked clause also asks its ten most similar *linked* clauses where they were filed, each vote weighted by how alike the two read. This is nearest-neighbour collaborative filtering, the method behind "people who bought this also bought", with the mapping as the purchase history. Cross-validation picks its weight next to the bridge's. On one-to-one mappings like NIST, a look-alike's target is never yours, so the weight falls to zero. `sug.neighbours(source, target)` names the look-alikes behind a suggestion.

**Read in order too.** Rulebooks are mostly mapped in reading order. A clause's right target tends to sit as far along the other document from its neighbours' targets as the clause sits from its neighbours: if § 5 links to 52.205 and § 7 to 52.207, § 6 probably belongs near 52.206. So the two linked clauses on either side of an unlinked one vote for that spot, closer ones louder. Its weight is picked by cross-validation like the others (`order_weight`, 0 or 0.3; `sug.order_weight` says which).

The catch is a section nobody has mapped yet: its clauses have no linked neighbours close by, and a vote from far away is a guess. Two things keep it honest. A clause's reading-order vote counts for less the further away its nearest linked clause is. And the rehearsal that picks the weights, and that calibrates the candidate sets below, hides linked clauses in stretches shaped like the clauses you are asking about. Ask about scattered clauses and it hides scattered ones; ask about a whole section and it hides whole stretches, where reading order earns no credit it would not earn for real.

```python
from lblkit.gaps import suggest

sug = suggest("attack.md", "800-53.md", "mapping.csv")   # every source clause with no link
sug.candidates                                           # source_id, target_id, rank, score, tfidf, bridge, neighbours
sug.weight, sug.neighbour_weight, sug.cv_grid            # the blend it chose, and each blend's cross-validated hit rate
sug.why("T1566.001", "AT-2")                             # word pairs behind the suggestion
sug.neighbours("T1566.001", "AT-2")                      # linked look-alikes that link AT-2
```

`audit()` uses it too: every unlinked clause's finding carries the suggestions in `evidence["suggested"]` with the word pairs and linked look-alikes behind each. Its reason names the suggestion when it differs from the closest target by plain similarity (`bridge=False` turns this off).

**Held out:** for each pair, a fifth of the linked clauses lose their links; suggest learns from the rest and ranks targets for them. Five seeds that no choice was made on (seeds 100-104; the neighbour count of 10 and the weight grid were set before the first run).

[[chart bridge-results]]

- **Where clauses come in families, the neighbours find almost everything.** ATT&CK → 800-53: right control in the top 3 for 96% of hidden techniques, against 48% with the bridge alone and 37% with plain similarity (ranked first: 83% against 30% and 14%). CVE → ATT&CK: 72% against 32% and 8%. ICS attacks → mitigations: 88% against 75% and 60%. Contract clauses → CUAD checklist: 86% against 82% and 69%.
- **Where the two sides already share words, it stays out.** NIST is unchanged (both weights picked 0 on every run). DFARS → FAR with titles stripped is the same as the bridge alone (top 3: 54% against 55% for plain similarity). On the EU–US units, top 3 goes from 87% with the bridge alone to 83% with the neighbours: cross-validation picked a small neighbour weight that did not carry over on a pair with 30 hidden clauses (about six per seed).
- **Where the two documents run in parallel, reading order helps most.** DFARS → FAR with titles stripped: right target in the top 3 for 77% of hidden clauses, against 54% without it (ranked first: 56% against 34%; top 10: 87% against 68%). CVE → ATT&CK 72% → 74%, ICS 88% → 89%. Cross-validation leaves it out on NIST and CUAD. It costs a little elsewhere: EU–US units 83% → 80% (30 hidden clauses in all), ATT&CK 96.6% → 95.9%, and ranked first on ICS 56% → 52%.
- **A whole unmapped section gets nothing from it, and loses little.** With one stretch of a seventh of the linked clauses hidden instead of scattered ones (`benchmarks/bridge/order_block.csv`, seeds 100–102), top 3 is unchanged on DFARS (49% against 49%), ATT&CK, ICS and CUAD, a point lower on KEV (72% → 71%) and higher on the EU–US units (67% → 73%, on 15 clauses). Candidate-set coverage is the same on five pairs; on the EU–US units it falls from 93% to 80% (15 clauses). A hidden section is harder for every channel: DFARS sets held 86% there with or without reading order.
- **It needs a mapping to learn from.** With fewer than ten linked clauses it falls back to plain similarity. It learns word pairs seen in at least two links, so a topic the mapping never links teaches it nothing.

## A shortlist with a promise: conformal candidate sets

A top-3 list reads the same whether the right target is obvious or a guess. `suggest()` now also gives every clause a **candidate set**, learned from your mapping. lblkit hides each fifth of the linked clauses in turn, scores them as if their links had been forgotten, and measures how far down each one's right target sits. The set's cut-off is the 90th percentile of those measurements, with the usual small-sample correction (split-conformal prediction).

What that buys: if an unlinked clause's right target is in the other document and its link was forgotten the way the hidden ones were, the set holds it about 90% of the time. A clause with a clear match gets a short set; a muddled one gets a longer list, and the length is itself the warning. `set_alpha=0.2` trades the promise down to 80% for shorter sets.

**Exact or nearly exact.** With plain similarity the 90% is exact (split-conformal). Once the word bridge or the neighbours learn from your links, each hidden clause is scored by a model that never saw its links, just as a forgotten link would be. That shortcut keeps every link for learning but has no finite-sample proof (the proved version, CV+, only promises 80% for a 90% set). `set_exact=True` buys the proof: a fifth of the linked clauses never train the model the sets come from and only set the cut-off. Sets get longer, since the model learns from fewer links and the cut-off from fewer clauses. Held out, both keep the promise; the default is the shortcut. With fewer than 20 linked clauses there is nothing to set aside, and `sug.set_exact` comes back False.

**How far down, measured three ways.** Any measurement keeps the promise; they differ in how long the sets get.

| `set_rule` | Measures | The set is | Suits |
|---|---|---|---|
| `"margin"` | score gap between the top target and the right one | every target within that gap of the best | pairs where scores mean the same thing from clause to clause |
| `"scaled"` | the same gap, divided by how spread out the clause's top 20 scores are | a wider net where many targets are near-tied, a narrow one where one stands out | most cross-domain pairs |
| `"rank"` | how many targets outscore the right one | a fixed top-k | pairs where scores are flat and only order means anything |

With `"auto"` (the default) lblkit rehearses all three: it sets each cut-off on half the linked clauses, measures the sets on the other half, swaps, and keeps the rule with the shortest sets. The choice is in `sug.set_rule`, and each rule's rehearsed size in `sug.set_rule_sizes`.

[[chart conformal-sets]]

Held out (seeds 100–104, 15% of linked clauses hidden per run; `benchmarks/conformal_sets/results.csv`):

- **The promise holds.** At 90%, default sets (with reading order): NIST 100% (always a single target), ICS 95%, CUAD 92%, ATT&CK → 800-53 92%, DFARS → FAR 91%, CVE (KEV) → ATT&CK 88%, EU–US 88%. KEV and EU–US swing on five seeds: on 40 seeds, before reading order was added (`results_40seeds.csv`), KEV held 90.3% (`set_exact` 90.1%) and EU–US 92% (89%). KEV has many clauses with identical text, and EU–US hides about 5 clauses per seed, so a five-seed sample swings more than the clause count suggests.
- **Picking the rule per pair keeps sets short.** Mean set size at 90%, one rule for every pair (`"margin"`) against `"auto"`: KEV 46 → 8.8, DFARS → FAR 80 → 23, ICS 10.8 → 7.1, EU–US 11.6 → 10.2, CUAD 3.7 → 3.5, ATT&CK 2.0 → 1.9, NIST 1 → 1. The margin rule's long tail comes from clauses with flat scores, where a fixed gap takes in most of the corpus.
- **The exact version costs length.** `set_exact=True` at 90%: coverage 90% to 100% on six pairs (KEV 82% on five seeds, 90.1% on forty before reading order), with mean sets about as long or shorter on NIST, CUAD, ATT&CK and KEV and longer elsewhere (ICS 7 → 17, EU–US 10 → 24, DFARS 23 → 33). On small mappings the held-out fifth costs the most: EU–US has about 30 linked clauses.
- **Set sizes say how sure it is.** Median one target on NIST, two on ATT&CK, three on CUAD, seven on ICS, nine on KEV, ten on EU–US. On DFARS → FAR with titles stripped the median set is 24 of 2,965 sections, down from about 120 before reading order.

`audit()` puts each unlinked clause's set in `evidence["candidate_set"]` (first ten, best first, with `candidate_set_size`), and names it in the reason when it has three targets or fewer. `explain(result).gap(clause_id)` gives the set too, with a sentence saying how often it is calibrated to hold the right target.

```python
sug = suggest("eu.md", "us.md", "mapping.csv", set_alpha=0.1)
sug.sets[clause_id]            # the set, best first
sug.set_rule, sug.set_margin   # the rule picked and its cut-off
sug.set_rule_sizes             # each rule's rehearsed mean set size
suggest(..., set_exact=True)   # the split version, with a finite-sample proof
```

## Four ways to measure "alike"

| Plug-in | Reads | Good at | Weak at |
|---|---|---|---|
| [[link tfidf_word]] (default) | stemmed words and word pairs | rare shared terms | synonyms ("swap" vs "derivative") |
| [[link tfidf_char]] | 4-letter chunks | spelling variants, OCR noise | long-range meaning |
| [[link bm25]] | words, with diminishing returns | long clauses that repeat a term | very short clauses |
| [[link ncd]] | raw bytes, via a compressor | needs no word list at all | slow, and noisy on short text |

The compression one is an old idea from information theory: if one text helps a compressor shrink the other, they share content.

[[fig ncd]]

<details class="math" markdown="1">
<summary>The maths, if you want it</summary>

Each clause becomes a vector with one entry per term. A term's weight is how often it appears in the clause (tf) times how rare it is across all clauses: idf = log(N / number of clauses containing it). Similarity is the cosine of the angle between two vectors: 1 when they point the same way, 0 when they share no terms.

Compression distance: NCD(x, y) = (C(xy) − min(C(x), C(y))) / max(C(x), C(y)), where C is the compressed length. lblkit reports 1 − NCD so higher means more alike.

</details>

## How we know it works

We hide the known links, rank every target for every source, and check whether the right target lands in the top 3 (hit@3).

[[evidence component=retrieve metric=hit@3 methods=tfidf_word,tfidf_char,bm25,ncd,random]]

[[ref chance]]

What the chart says:

- **On NIST, ranking is close to solved.** The right control is in the top 3 almost every time, at every tier: [[num retrieve nist T0 tfidf_word hit@3]] at the base tier and [[num retrieve nist T4 tfidf_word hit@3]] on the adversarial one.
- **On the EU–US margin texts, it is far from solved.** The right US paragraph is in the top 3 for [[num retrieve cftc_units T0 tfidf_word hit@3]] of EU articles. That is well above chance, but below the gate of 0.8. The two rulebooks use different words for the same duties, and words are all these methods read.

## Limits

- **Word methods miss synonyms.** You can pass `synonyms={"swap": "derivative"}` to `audit`, but the real fix is a meaning-based similarity, such as an embedding model, plugged in as a new similarity method.
- **The EU–US texts are paraphrases**, not the official wording. Rerun on the official text before quoting those numbers.

## Use it

```python
from lblkit.gaps import audit
from lblkit.methods import get

result = audit("eu.md", "us.md", "mapping.csv", similarity=get("bm25").fn)
result.link_table.select("source_id", "target_id", "sim", "rank_target", "weak_score")
```
