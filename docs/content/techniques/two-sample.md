---
title: Do two rulebooks cover the same ground?
kicker: technique · kernel two-sample tests (MMD witness, ME test)
order: 11
tool: lblkit.twosample · compare, remainder, gap_ledger
answers: Taken as a whole, do two corpora cover the same ground, and which concept is thinner on which side?
status: partial
color: blue
plugins: kernel_two_sample
dek: Treat each rulebook as a cloud of clauses and ask whether the two clouds could come from the same place. The test per shared concept and the check on unmapped leftovers earn their place. The clause-level witness is a pointer at best, and the global test cannot tell drafting style from content.
---

<p><span class="status partial">partly tested</span> On the eval board with its own harness. The per-concept test and the remainder check work; three of the enhancements did not, and this page says which.</p>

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
| weighted BH (`gap_ledger`) | the witness weights gaps.audit's uncovered p-values | **Failed its kill test.** Lower recall than plain BH |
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

**Which concept, which side.** With real tags, the concept test names the deleted concept on the right side in 92% of NIST cases and 61% of held-out EU ones. A plain count of each concept's share does almost as well (92%, 64%); the kernel test pulls ahead when B is reworded and the concept only thinned (44% vs 28% on the held-out clauses). Clusters in place of tags do not work: they flag regions, but rarely the deleted one. Look-alikes (T4) hide the gap from both.

[[chart ts-concepts-ev]]

False flags are above the 10% target in several cells (up to 22%). Part of that is real: delete one concept and every other concept's share grows a little.

[[chart ts-concepts-fdp]]

**Pointing at the gap clauses.** The plain witness is at chance (AUC 0.49 on NIST, 0.44 held out). Two-sided, it rises to 0.72 and 0.69, level with "how unlike is this clause's best match on the other side" (0.69, 0.70), and ahead of it when a concept is thinned rather than gone (0.73 vs 0.59). On real rulebook pairs it falls behind: 0.66 vs 0.98 on NIST, 0.54 vs 0.68 on EU vs US articles, and both at chance on held-out EU vs US clauses. The card's second kill test asked whether witness peaks are closer to known gaps than random clauses: two-sided, yes on half-splits; on real pairs, barely.

[[chart ts-witness]]

[[chart ts-witness-real]]

**On real pairs: remainder and ledger.** When the mapping skips one concept's clauses, comparing unmapped with mapped clauses flags it in 100% of NIST cases, 83% of EU vs US article cases and 100% of held-out clause cases. When the same number of links are missing at random, it flags 22%, 11% and 0% (a separate run of 100 random draws gave 6%, the 5% expected). The witness-weighted gap ledger found fewer real gaps than plain BH on NIST (74% vs 84%) and none on the EU vs US pairs, where plain BH found none either.

[[chart ts-real]]

**Speed.** 10,000 permutations of 3,000 clauses take 2.7 seconds in NumPy on four cores (1.4 s blocked), so the Rust kernel the card suggested is not needed yet.

## What did not work

<ul class="limits">
<li><strong>Drafting style reads as content.</strong> Reword one half and every global test rejects, every time. Between two rulebooks from different drafting traditions, a "they differ" verdict says almost nothing. lblkit says so in every result that rejects.</li>
<li><strong>The witness is not a gap finder.</strong> It never beat the nearest-match check on a real pair. Use it to rank where to read first within a flagged concept.</li>
<li><strong>Significant peaks are rare and mostly wrong.</strong> The family-wise correction is strict, and with thousands of clauses few single clauses clear it; precision was mostly below 0.25.</li>
<li><strong>Look-alikes hide gaps.</strong> A dropped duty replaced by a clause with the same words and the opposite meaning is invisible to any bag-of-words kernel (T4). Natural logic, on the wrong-links page, is the tool for that.</li>
<li><strong>Clusters are not concepts.</strong> Without shared tags the concept test flags regions that are not the missing concept.</li>
<li><strong>Weighted BH lost power.</strong> The scout card's gap-ledger idea failed its own kill test.</li>
<li><strong>Small samples.</strong> Six cases per cell and three seeds: intervals on the rates are wide (about ±0.2).</li>
</ul>

## Where it fits

Run it **after** pair matching, not instead of it. Two places pay off:

1. **The remainder check.** When an agent or analyst has mapped most clauses, ask whether the unmapped ones are one coherent theme (a real coverage hole, worth a section in the report) or scattered leftovers (missing links, worth a second pass).
2. **The concept test with tags.** If both sides carry the same taxonomy (a regulatory ontology, a control family, a product line), it tells you which concept is thinner on which side, with a false discovery rate, in seconds. It works on any corpus-to-corpus pair: code to policy, policy to regulation, regulation to regulation.

<details class="math" markdown="1">
<summary>The maths, if you want it</summary>

Kernel k(x, y) = exp(−‖x − y‖² / 2σ²) on TF-IDF vectors, σ the median distance between clauses. With weights s = +1/m on B's clauses and −1/n on A's, MMD² = sᵀKs (the biased V-statistic), and the witness at clause i is (Ks)ᵢ, computed leaving clause i out. The permutation null draws random relabellings in batches: S·K gives every permuted witness at once.

Two-sided peaks: for each side, the null distribution of the most extreme witness value on that side; a clause's adjusted p is its rank in that maximum, which controls the family-wise error per side.

Per-concept test: the block of the Gram matrix for concept g with the global weights, so it sees both the concept's share and its shape; the same global permutations give every concept's null at once; then BH at q. Blocked test: permute labels only within concepts and sum the within-concept terms.

ME test (Jitkrittum et al. 2016): features f(x) = k(x, vⱼ) at J locations chosen greedily from training clauses to maximise Hotelling's λ = n·d̄ᵀ(Σ + γI)⁻¹d̄; tested on held-out clauses with a permutation null (or χ²_J).

Weighted BH (Genovese, Roeder and Wasserman 2006): reject p₍ᵢ₎ / wᵢ ≤ iq / m with weights wᵢ = exp(c·zᵢ) normalised to mean 1, z the standardised witness.

</details>

## Use it

```python
from lblkit.twosample import compare, remainder

r = compare("eu.md", "us.md", a_name="EU", b_name="US", strata_a=eu_tags, strata_b=us_tags)
r = remainder("eu.md", "mapping.csv")         # unmapped vs mapped clauses of the source
r = compare(eu, us, two_sided=False, stratified=False)   # the plain method, for comparison
```

`python -m lblkit.twosample eu.md us.md --tags-a eu_tags.csv --tags-b us_tags.csv`
