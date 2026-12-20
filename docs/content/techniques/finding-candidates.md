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

```python
from lblkit.gaps import suggest

sug = suggest("attack.md", "800-53.md", "mapping.csv")   # every source clause with no link
sug.candidates                                           # source_id, target_id, rank, score, tfidf, bridge
sug.weight, sug.cv                                       # the blend it chose, and each blend's cross-validated hit rate
sug.why("T1566.001", "AT-2")                             # word pairs behind the suggestion
```

`audit()` uses it too: every unlinked clause's finding carries the bridge's suggestions in `evidence["suggested"]` with the word pairs behind each, and its reason names the suggestion when it differs from the closest target by plain similarity (`bridge=False` turns this off).

**Held out:** for each pair, a fifth of the linked clauses lose their links; the bridge learns from the rest and ranks targets for them. Five seeds that no choice was made on.

[[chart bridge-results]]

- **Where the two sides speak different languages, it finds far more.** CVE → ATT&CK: right technique in the top 3 for 32% of hidden vulnerabilities against 8%. ATT&CK → 800-53: right control ranked first for 30% against 14%. Contract clauses → CUAD checklist: top 3 for 82% against 69%. ICS attacks → mitigations: 75% against 60%.
- **Where they already share words, it stays out.** NIST is unchanged (the blend picked 0 on every run). DFARS → FAR with titles stripped loses about one point (top 3: 53% against 55%), where the cross-validation sometimes picked a small blend that did not carry over.
- **It needs a mapping to learn from.** With fewer than ten linked clauses it falls back to plain similarity. It learns word pairs seen in at least two links, so a topic the mapping never links teaches it nothing.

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
