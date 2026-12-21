---
title: Do two rulebooks cover the same ground?
kicker: technique · kernel two-sample tests (MMD witness, ME test)
order: 11
tool: lblkit.twosample · compare, remainder, gap_ledger
answers: Taken as a whole, do two corpora cover the same ground, and which concept is thinner on which side?
status: partial
color: blue
plugins: kernel_two_sample
dek: Treat each rulebook as a cloud of clauses and ask whether the two clouds could come from the same place. The test per shared concept, the search for the missing part inside a flagged concept, and the check on unmapped leftovers earn their place. With a few mapped pairs, a style map stops rewording from reading as a gap.
---

<p><span class="status partial">partly tested</span> On the eval board with its own harness. The per-concept test, the search inside flagged concepts, the style map and the remainder check work. The first eval left five failures; four fixes held up and one did not, and this page says which.</p>

## The idea in one picture

Put every clause of both rulebooks into the same space, so clauses about the same thing sit near each other. Each rulebook is now a cloud of points. If the two cover the same ground, the clouds lie on top of each other. If one side has a topic the other lacks, its cloud has a bump the other does not.

The **witness** is a landscape drawn over that space: at each spot, how many of B's clauses are close by, minus how many of A's. It rises where B has more and dips where A has more. Here is the scout card's toy, in one dimension so you can see it: five US clauses, five EU clauses, two of the EU ones far off on their own.

[[chart ts-clouds]]

The size of the landscape, squared and summed, is the **MMD** (maximum mean discrepancy). On the toy it is 0.300.

## Is the difference real? Shuffle the labels

Any two samples differ a bit. To know whether 0.300 is a lot, shuffle which clauses are "US" and which are "EU", recompute, and do it many times. If the real labels give a bigger number than almost all shuffles, the difference is real. On the toy, 96 of the 252 possible shuffles do at least as well, so p = 0.38: five clauses a side is too few to call it.

[[chart ts-null]]

The **ME test** (mean embeddings at a few chosen points) asks the same question differently. It uses half the clauses to pick J spots where the two sides differ most, then tests only those spots on the other half. Those J spots are a short list for a reviewer to read.

## The enhancements, and what happened to each

The scout card proposed four ways to make this useful on rulebooks. Each is a switch in `Options`, off in the base method.

| Switch | What it adds | Verdict on the eval |
|---|---|---|
| `stratified` | one test per shared concept (tags, or clusters), BH across concepts | **Works with real tags.** Names the right concept and side; ties a plain count of shares, edges it when clauses are reworded |
| `two_sided` | witness peaks on both sides, each with its own null | **Better pointer, not a finder.** Lifts the witness from chance to the level of a nearest-match check; peaks rarely pass the significance bar |
| `blocked` | permutations within concepts only | **Fast, fragile.** Half the time of the full test, but split and merged clauses look like a difference |
| weighted BH (`gap_ledger`) | the witness weights gaps.audit's uncovered p-values | **Failed its kill test.** Lower recall than plain BH; replaced by concept weights (fix 5 below) |
| `remainder()` | unmapped clauses vs mapped ones | **Works.** Says whether the leftovers are one skipped theme or scattered misses |

## One test per concept

The global test answers "are these different?" with one number. A reviewer wants "*what* is different?". So lblkit runs the same test once per concept both sides share (from tags you supply, such as a taxonomy, or from clusters of the pooled clauses), then keeps the concepts that survive Benjamini–Hochberg at 10%. A concept counts as thinner on the side where it takes a smaller share.

[[chart ts-concepts]]

## How we know: the eval

The eval needs cases where we know the answer exactly. So it splits one rulebook into two random halves (which cover the same ground by construction), then deletes all of one concept from half B and another from half A ("gone"), or 75% of each ("thinned"). Concepts are the rulebook's own families (NIST 800-53) or the determination elements of the EU margin clauses. The EU clauses were never used to choose a setting: they are the held-out tier. Tiers then make side B harder: OCR noise (T1), rewording (T2), split and merged clauses (T3), and deleted duties brought back as look-alikes that say the opposite (T4). Real rulebook pairs (NIST 171 vs 53, EU vs US margin) are scored too. Three seeds, six cases each per cell; `python -m eval.suite.twosample`.

**Nothing missing.** At T0 and T1 the global tests almost never cry wolf. Reworded, every test says "different" every time, though nothing is missing. That is the card's first kill test, and the method fails it.

[[chart ts-size]]

**Two concepts gone.** The global tests mostly miss it: removing two families of a large rulebook barely moves the whole cloud. This is why the concept test matters.

[[chart ts-power]]

**Which concept, which side.** With real tags, the concept test names the deleted concept on the right side in 90% of NIST cases and 64% of held-out EU ones (tiers T0 to T3). A plain count of each concept's share does as well (92%, 63%); the kernel test edges it when a concept is only thinned (58% vs 53% on NIST, 44% vs 43% held out). Clusters in place of tags do not work: they flag regions, but rarely the deleted one. Look-alikes (T4) hide the gap from both.

[[chart ts-concepts-ev]]

False flags are above the 10% target in many cells (up to 36%). Part of that is real: delete one concept and every other concept's share grows a little.

[[chart ts-concepts-fdp]]

**Pointing at the gap clauses.** The plain witness is at chance (AUC 0.49 on NIST and held out). Two-sided, it rises to 0.62 and 0.63 across all tiers, level with "how unlike is this clause's best match on the other side" (0.62, 0.63), and a little ahead of it when a concept is thinned rather than gone (0.60 vs 0.58). On real rulebook pairs it falls behind: 0.66 vs 0.98 on NIST, 0.54 vs 0.68 on EU vs US articles, and both near chance on held-out EU vs US clauses. With the style map of fix 2 it passes the nearest-match check on EU vs US articles (0.74 vs 0.68). The card's second kill test asked whether witness peaks are closer to known gaps than random clauses: two-sided, yes on half-splits; on real pairs, barely.

[[chart ts-witness]]

[[chart ts-witness-real]]

**On real pairs: remainder and ledger.** When the mapping skips one concept's clauses, comparing unmapped with mapped clauses flags it in 100% of NIST cases, 83% of EU vs US article cases and 100% of held-out clause cases. When the same number of links are missing at random, it flags 22%, 11% and 0% (a separate run of 100 random draws gave 6%, the 5% expected). The witness-weighted gap ledger found fewer real gaps than plain BH on NIST (74% vs 84%) and none on the EU vs US pairs, where plain BH found none either.

[[chart ts-real]]

**Speed.** 10,000 permutations of 3,000 clauses take 2.8 seconds in NumPy on four cores (1.5 s blocked), so the Rust kernel the card suggested is not needed yet.

## Closing the gaps

The first eval left five failures. Each got a fix, each fix is a switch, and each was scored on the same eval, with two new tiers: a sub-theme of a concept deleted ("part"), and look-alikes worded outside any fixed word list (T4b). Here is what held up.

| # | Failure | Fix (switch) | Result |
|---|---|---|---|
| 3 | Reported clauses were mostly not the missing ones | look inside each flagged concept (`peaks="concepts"`, **on**) | **Works.** Precision from under 0.25 to 0.85–1.0 |
| 2 | Rewording alone reads as a difference | style map fitted on mapped pairs (`align="cca"`, needs a mapping) | **Works.** False alarms from 100% to 11% |
| 4 | Look-alikes hide gaps | polarity and modality kernel (`polarity=True`, off) | **Works on the usual wording, costs false flags.** Recall at T4 from 0 to 0.56 on NIST |
| 5 | Witness-weighted gap ledger lost recall | weight by how concentrated a concept's misses are (`gap_ledger`, **on**) | **Works.** NIST recall 0.84 to 0.96 with tags, fewer wrong flags |
| 1 | Split and merged clauses make false concept flags | count shares by text, not clauses (`share_by="text"`, off) | **Did not carry over.** Fewer false flags on NIST, more on the held-out clauses |

**Fix 3: find the missing part inside the concept.** Searching the whole corpus for single clauses that clear a family-wise bar asks too much: thousands of clauses, few survivors, mostly wrong. Once the concept test has said *which* concept is thinner, lblkit runs the witness again on that concept's clauses alone, against a shuffle of that concept alone. If the thin side has almost none of the concept left, the whole concept is the gap and all its clauses are reported. Precision rises from below 0.25 to between 0.85 and 1.0 in every cell where a concept was flagged. When a concept is gone, recall is 0.95 to 0.99 on NIST and 0.85 to 0.94 held out (T0 to T3); when only a sub-theme is gone, 0.23 to 0.45 on NIST and 0.67 to 0.69 held out. When a concept is thinned at random, there is no "missing part" to find, and recall stays between 0.1 and 0.2.

[[chart ts-fix3]]

[[chart ts-fix3-recall]]

**Fix 2: learn the drafting style from pairs you already have.** If some clauses are already mapped (by an analyst, an agent or gaps.audit), those pairs show how the same requirement is written on each side. CCA (Hotelling 1936) finds the directions along which mapped pairs agree, and the test runs in that space. The eval splits a rulebook in three: part 1 and its reworded copy are the training pairs, A is part 2, B is part 3 reworded. Reworded with nothing missing, plain TF-IDF said "different" in 100% of runs; after CCA, 11% on NIST and 11% held out. With two concepts gone, the test still finds them in 33% and 39% of runs, about what plain TF-IDF manages on text that was never reworded (28%), and the witness ranks gap clauses better (AUC 0.59 to 0.72 on NIST, 0.59 to 0.64 held out). Procrustes, which only rotates, removes less of the style (50% and 17% false alarms). On text that was not reworded, CCA changes nothing (no false alarms either way). On a real EU vs US pair with its gold mapping, CCA lifts the witness from 0.54 to 0.74, past the nearest-match check (0.68). On NIST 171 vs 53, where the two texts share most of their words, it does not help (0.66 to 0.62; nearest match 0.98).

[[chart ts-fix2]]

**Fix 4: tell "shall" from "shall not".** A second kernel compares how often each clause uses negation, prohibition, permission and obligation cues, and multiplies into the text kernel, so two clauses with the same words and opposite force are no longer neighbours. At T4 (look-alikes in the usual wording), the concept test's recall goes from 0 to 0.56 on NIST when a concept is gone (0.06 to 0.33 when thinned), and from 0.56 to 0.67 held out. At T4b, where the decoys say "is exempt from having to" or "abstain from", it does nothing: a word list only knows its words. It also adds false flags when B is reworded, because rewording changes the cue words: on NIST with nothing missing, 0.56 false flags per run against 0.17. So it stays off unless look-alikes are the worry.

[[chart ts-fix4]]

**Fix 5: weight the gap ledger by where the misses cluster.** A real coverage hole is many uncovered clauses in one concept; scattered misses are noise. So each uncovered clause's p-value gets a weight from how much more often its concept is uncovered than the corpus as a whole, and weighted BH runs on that. With NIST control families as concepts, recall goes from 0.84 to 0.96 and wrong flags from 7% to 2%; with clusters in place of tags, 0.84 recall and 4% wrong. On the EU vs US pairs no method finds any gap, the same as before.

[[chart ts-fix5]]

**Fix 1: count by text, not clauses.** A concept's share was its number of clauses. Split one clause in two and its concept looks bigger. Counting characters instead (each clause's length clipped to the 10th–90th percentile, so one huge clause does not dominate) helped in a 30-case development run on NIST: false flags on split and merged text fell from 23% to 7%. On the full eval it is mixed: on NIST split and merged text, wrong flags fall (false flags per null run 0.17 to 0.06), but on the held-out EU clauses reworded with nothing missing they rise (0.06 to 0.17), and recall moves up in some cells and down in others. Step-down testing did not help either. Both stay as switches, off by default.

[[chart ts-fix1-fdp]]

## Reading a flagged topic

A flagged concept used to come back as "Concept 1: 9.9% of A and 2.5% of B", which nobody can check. Each one now says what the topic is and where to look:

- **Its words.** The words that set the concept apart from the rest of both corpora (how much more often they appear inside it than outside, times how rare they are), so "Concept 7" reads as "quality, step, credit, irb".
- **What the thinner side hardly says.** Words a quarter of the thicker side's clauses in the topic use and almost none of the thinner side's do.
- **The clauses to read.** The clauses nearest the topic's centre on each side, as the finding's source and target ids.
- **A style check.** Whether the thinner side has the topic in other words. Each word one side uses often and the other almost never ("swap" against "derivative") is set aside, and the topic's clauses are matched to the thinner side on the words both sides use. If most of them have a match there as close as a typical clause does, the topic is probably there in other words. The finding then says it may be drafting style and drops to medium.

- **What the mapping already links.** Given a mapping (`compare(..., mapping=...)`, or `compare_corpora` with a mapping), each flagged topic also says how many of its clauses on the thicker side the mapping links to the other side, as `linked_in_mapping`. A topic whose clauses are mostly linked is probably covered there in fewer or broader clauses; one with none linked is where to look for a gap. This is shown, not used to change severity.

### What's ours

- **The style check on shared words.** Kernel tests cannot tell content from drafting style; the usual fix needs mapped pairs to fit a style map. This check needs no pairs: it asks the question again on the vocabulary both corpora share, one flagged topic at a time.
- **Topic words by lift, not frequency.** A cluster's most frequent words are the corpus's most frequent words. Lift against the rest, times rarity, gives the words a reader recognises the topic by.

### How well the style check works

Half-split cases from the eval harness (`python -m eval.suite.twosample_style`, test seeds 0 to 4, concepts as clusters). In T2, side B is paraphrased into another rulebook's vocabulary, so most flags are false and come from style. The thresholds were written before the run.

| corpus | tier | flags | called "may be style" | 95% interval |
|---|---|---|---|---|
| NIST 800-53 | T2, false flags | 33 | 42% | 27% to 59% |
| CFTC/EU clauses (held out) | T2, false flags | 15 | 40% | 20% to 64% |
| both | planted gaps (real) | 3 | 0% | 0% to 56% |
| CFTC/EU clauses | T0, false flags | 1 | 1 of 1 | |

It catches about four in ten of the false flags that style causes and has not yet demoted a real gap, but only three real gaps were flagged in these runs, so that second number is weak evidence. On the real EU–US margin pair it marks the segregation topic as possible style (the US covers it as custodian rules in other words) and keeps credit-quality assessment as a high finding. The gold mapping links those EU clauses to the US eligible-collateral rules, which judge credit quality with a different test (no rating steps), so the finding points at a real difference in approach rather than a missing rule.

On that same pair the style check and the gold mapping do not agree topic by topic: the five topics called possible style have on average half of their thicker-side clauses linked, the same as the eight high ones. Thirteen topics is too few to say much either way, which is one reason `linked_in_mapping` is reported beside the style check rather than folded into it.

## What still does not work

<ul class="limits">
<li><strong>Drafting style reads as content, without a mapping.</strong> Reword one half and every global test rejects, every time. With mapped pairs, the CCA style map brings that to 11%; without any, a "they differ" verdict between two drafting traditions says almost nothing, and lblkit says so in every result that rejects. The style check on flagged topics catches about four in ten of the false flags; the rest still read as gaps, and a topic reworded so fully that it keeps no shared content words is not caught.</li>
<li><strong>The style map can hide a gap that looks like style.</strong> It is fitted to make pairs agree, so a difference that runs along the same directions as drafting style is removed with it: with two concepts gone and B reworded, the test finds them in only a third of runs. It did nothing on NIST 171 vs 53, where the texts already share their words.</li>
<li><strong>The witness is a pointer, not a gap finder.</strong> On the whole corpus it never beat the nearest-match check on a real pair unless CCA was used. Inside a flagged concept it is the right tool (fix 3).</li>
<li><strong>A thinned concept has no "missing part".</strong> When clauses go at random, the search inside the concept reports few of them (recall near 0.1), correctly: there is no one place to point at.</li>
<li><strong>Look-alikes outside the word list still hide gaps.</strong> The polarity kernel catches "shall not" and "is prohibited from", not "is exempt from having to" (T4b). Natural logic, on the wrong-links page, is the tool for that.</li>
<li><strong>Clusters are not concepts.</strong> Without shared tags the concept test flags regions that are not the missing concept. A sentence-embedding model is the likeliest fix (below).</li>
<li><strong>Counting by text did not carry over.</strong> It helped on NIST and hurt on the held-out clauses (fix 1).</li>
<li><strong>False concept flags sit above 10% in many cells.</strong> BH at q = 0.10 aims at about 10% on average, and deleting one concept makes every other concept's share grow a little.</li>
<li><strong>Small samples.</strong> Six cases per cell and three seeds: intervals on the rates are wide (about ±0.2).</li>
</ul>

## Where it fits

Run it **after** pair matching, not instead of it. Two places pay off:

1. **The remainder check.** When an agent or analyst has mapped most clauses, ask whether the unmapped ones are one coherent theme (a real coverage hole, worth a section in the report) or scattered leftovers (missing links, worth a second pass).
2. **The concept test with tags, then the search inside each flagged concept.** If both sides carry the same taxonomy (a regulatory ontology, a control family, a product line), it tells you which concept is thinner on which side, with a false discovery rate, in seconds, and then which clauses on the thick side are the missing part. If you already have some mapped pairs, add `align="cca"` so rewording does not read as a gap. It works on any corpus-to-corpus pair: code to policy, policy to regulation, regulation to regulation.

## Room for an embedding model

Everything above runs on TF-IDF, which only sees which words a clause uses. A sentence-embedding model places clauses by meaning instead. It is one optional install and one option away; the base install does not change:

```bash
pip install "lblkit[embeddings]"
```

```python
r = compare(eu, us, embed="sentence-transformers", mapping=mapping, align="cca")   # or "sentence-transformers:<model>"
r = compare(eu, us, embed=my_encoder)                                              # any texts -> (n, d) function
```

Without the extra, asking for it stops with a message that says what to install.

This is **not on the eval yet**. Our honest guess, by fix:

| Where | Expected gain | Why |
|---|---|---|
| Drafting style (fix 2) | **large** | These models are trained to put paraphrases together, which is exactly the rewording that makes TF-IDF reject. CCA on mapped pairs can still sit on top for what is left. |
| Clusters in place of tags | **large** | Clusters on TF-IDF group shared wording, not shared topics. Meaning-based clusters should land much closer to real concepts, which matters when no taxonomy exists. |
| Finding gap clauses (witness) | moderate | A better space helps every distance-based score, the nearest-match baseline included, so the gap between them may not move much. |
| Look-alikes (fix 4) | **small** | General sentence models are known to place "shall" and "shall not" close together. The polarity kernel stays. For real look-alike checking, a cross-encoder trained on entailment, run on candidate pairs, is the right tool, and it is a different step from this test. |

What it costs:

- **Install**: `sentence-transformers` brings PyTorch, a large dependency, so it is an optional extra (`pip install "lblkit[embeddings]"`), never required.
- **Model size**: about 90 MB for a small model (MiniLM), about 420 MB for a stronger one (mpnet).
- **Offline**: works offline after a one-time download; nothing is sent anywhere when it runs.
- **Speed**: a few thousand clauses embed in well under a minute on a laptop CPU; `cached()` keeps them for reruns.
- **Explainability**: the witness and the concept test stay the same, but "why are these two clauses close?" no longer has a word-level answer.

A natural next step is one eval run with a small model on the style and cluster checks.

<details class="math" markdown="1">
<summary>The maths, if you want it</summary>

Kernel k(x, y) = exp(−‖x − y‖² / 2σ²) on TF-IDF vectors, σ the median distance between clauses. With weights s = +1/m on B's clauses and −1/n on A's, MMD² = sᵀKs (the biased V-statistic), and the witness at clause i is (Ks)ᵢ, computed leaving clause i out. The permutation null draws random relabellings in batches: S·K gives every permuted witness at once.

Two-sided peaks: for each side, the null distribution of the most extreme witness value on that side; a clause's adjusted p is its rank in that maximum, which controls the family-wise error per side.

Per-concept test: the block of the Gram matrix for concept g with the global weights, so it sees both the concept's share and its shape; the same global permutations give every concept's null at once; then BH at q. Blocked test: permute labels only within concepts and sum the within-concept terms.

ME test (Jitkrittum et al. 2016): features f(x) = k(x, vⱼ) at J locations chosen greedily from training clauses to maximise Hotelling's λ = n·d̄ᵀ(Σ + γI)⁻¹d̄; tested on held-out clauses with a permutation null (or χ²_J).

Weighted BH (Genovese, Roeder and Wasserman 2006): reject p₍ᵢ₎ / wᵢ ≤ iq / m with weights normalised to mean 1. The card's weights were wᵢ = exp(c·zᵢ), z the standardised witness; fix 5 uses wᵢ = (uncovered rate of i's concept / overall uncovered rate)^c.

Peaks inside a concept (fix 3): for a flagged concept g, restrict the Gram matrix to g's clauses, recompute the witness with weights over g alone, and take the max-statistic permutation null over the thick side's clauses within g. If the thin side has fewer than three of g's clauses, report all of the thick side's.

Style map (fix 2): on mapped pairs (xᵢ, yᵢ) in a dense embedding (LSA, 128 dimensions), regularised CCA: whiten each side with (Σ + λI)^(−1/2), take the SVD of the whitened cross-covariance, keep the top 32 directions, and project each side with its own map. λ = 0.1.

Polarity kernel (fix 4): f(x) = log(1 + counts of negation, prohibition, permission and obligation cues); k_pol(x, y) = exp(−‖f(x) − f(y)‖² / 2τ²) with τ = 0.5, multiplied into the text kernel (a product of kernels is a kernel).

Text shares (fix 1): weights s use each clause's length, clipped to the 10th–90th percentile, over its side's total, in place of 1/n.

</details>

## Use it

```python
from lblkit.twosample import compare, remainder, gap_ledger

r = compare("eu.md", "us.md", a_name="EU", b_name="US", strata_a=eu_tags, strata_b=us_tags)
r = remainder("eu.md", "mapping.csv")         # unmapped vs mapped clauses of the source
r = compare(eu, us, two_sided=False, stratified=False)   # the plain method, for comparison
r = compare(eu, us, mapping=mapping, align="cca")        # learn the drafting style from mapped pairs first
r = compare(eu, us, polarity=True)                       # when look-alike duties are the worry
r = gap_ledger(eu, us, mapping)                          # uncovered clauses, BH weighted by concept
```

`python -m lblkit.twosample eu.md us.md --tags-a eu_tags.csv --tags-b us_tags.csv [--mapping m.csv --align cca] [--polarity]`
