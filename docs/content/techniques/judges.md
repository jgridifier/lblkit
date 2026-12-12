---
title: Correlated judges
kicker: technique · judge panels
order: 11
tool: lblkit.judges · detect, fuse
answers: When several AI agents and people vote on each link, which of them are really one voice, and what is the verdict once you count them fairly?
status: tested
color: amber
plugins: decoy_coaccept, copy_detection, bvr_residual, dependency_structure, dependence_aware_fusion
dek: Combining judges with Dawid–Skene assumes they make mistakes independently. Agents built on the same model, and reviewers who accept what an agent proposed, break that assumption. Four tests find them, and a fusion step counts each group once.
---

## The problem

When a link is checked by several judges, you combine their votes. The standard way to do that without knowing the answers is Dawid–Skene: it learns how reliable each judge is from how they agree with each other, then weights their votes.

[[ref dawid-skene]]

Agreement is the whole signal. So anything that makes judges agree for a reason other than the truth fools it.

[[fig judges-echo]]

This happens in two common ways:

- **Echo families.** Several agents share a base model, a prompt or a retrieval step. They fail on the same hard links, so their votes are one opinion counted several times.
- **Rubber stamps.** An analyst reviews the agent's proposal and mostly accepts it. Their vote copies the agent's, mistakes included.

Both look like extra agreement, and Dawid–Skene reads extra agreement as extra reliability. When the echo family is the majority, the model can learn the family's mistakes as the truth and become confidently wrong.

## Four ways to spot it

Each test looks at pairs of judges and asks whether they agree more than independent judges would. They differ in what they need.

### 1. Decoys both judges fell for

Mix in some links you know are wrong (lblkit already makes these for [calibration](calibration.html)). On a decoy, any acceptance is a mistake, so two judges who accept the same decoys share a blind spot. This test needs no model of the truth, which makes it the safest of the four.

[[fig judges-decoy]]

[[ref fisher]]

### 2. Who copied whom

Shared mistakes are much stronger evidence of copying than shared right answers, because everyone who is right agrees on right answers. Copy detection weighs each kind of agreement by how unlikely it is between independent judges. It also gives a direction: the judge whose errors look like a subset of the other's, plus a few of its own, is the copier.

[[fig judges-stamp]]

### 3. Leftover agreement after the model

Fit Dawid–Skene, then compare each pair's actual agreement with the agreement the model predicts. A pair that agrees well beyond the prediction is dependent. This is the classic bivariate residual check from latent class analysis.

### 4. Learned structure

Without decoys, you can still look at the whole panel at once. If judges were independent given the truth, the pattern of who agrees with whom would follow a simple shape. Pairs that stand out from that shape are dependent. This is the idea behind Snorkel's learned dependency structure, reimplemented here.

<details class="math" markdown="1">
<summary>The maths, if you want it</summary>

**Decoy test.** For judges a and b on n known-wrong items, let k_a and k_b be their acceptances and k the number both accepted. Under independence k is hypergeometric, so the one-sided Fisher p-value is P(K ≥ k). With checked items of both kinds we compute it within each truth stratum and combine with a Cochran–Mantel–Haenszel statistic. Flags are Benjamini–Hochberg at 10%.

**Copy detection** (Dong, Berti-Equille & Srivastava, VLDB 2009). For each shared item, the probability of the observed pair of votes under independence uses each judge's error rate; under dependence, the copier repeats the source with probability c. The log Bayes factor sums over shared items, with right agreements, wrong agreements and disagreements contributing very differently. We use the class-conditional version, average c over a grid instead of fixing it, use a truth posterior that leaves the pair out, and flag at a posterior of 0.99 with a prior of 0.1. Direction follows the paper's accuracy rule: the judge with more errors outside the shared ones is the source.

**Leftover agreement** (Magidson & Vermunt 2004). For each pair, the signed Pearson residual of the observed 2×2 table against the table implied by the fitted model. Its reference distribution is poorly approximated by χ²(1) (Oberski et al. 2013), so p-values come from a parametric bootstrap with a refit.

**Learned structure** (Varma et al., ICML 2019). With one latent truth, the inverse covariance of the votes is a sparse matrix plus a rank-one term: Σ⁻¹ = K − zzᵀ, where the sparse K holds the dependencies. We split the inverse sample covariance into sparse and low-rank parts with robust PCA (inexact ALM, λ = 1/√m) and read pair strength from the normalised off-diagonal of the sparse part.

**Fusion.** Flagged pairs join into groups (connected components). Each group becomes one judge whose vote is the joint pattern of its members (up to four members; beyond that, the count of approvals), and Dawid–Skene fits a confusion table for each pattern. The alternative strategy keeps members separate with weight 1/size. Detection repeats for three rounds, each using the previous round's fused truth, because a majority block distorts the first fit.

</details>

## Counting them fairly

Once groups are found, the fix is to stop counting a group as several witnesses.

[[fig judges-fuse]]

`fuse()` does this in rounds. It starts with the decoy test alone, because that test does not depend on a fitted model. It merges what it finds, refits, and then lets copy detection add pairs using the better truth. A rubber stamp ends up in the same group as the agent it copies. Without decoys or checked links it flags only pairs that copy detection and learned structure both point to, because either one alone gives false alarms there.

If you already know which judges are related (agents that share a model, an analyst who reviews one agent's queue), pass them as `groups=` and skip detection.

## How we know it works, and where it does not

We simulate review panels: 300 links, 30% of them wrong, seven or eight judges. Echo families follow a shared view of each link 90% of the time; rubber stamps copy the judge they review 85% of the time. Five panel types:

- **All independent:** the case Dawid–Skene was built for. The fixes must not hurt here.
- **Echo family, minority:** three related agents and four independent judges.
- **Echo family, majority:** five related agents and three independent judges. The hard case.
- **Rubber stamps:** four independent judges and three reviewers who copy them.
- **Mixed:** an echo family, a rubber stamp and independent judges together.

Each panel runs with harder judges (60 to 75% right) and easier ones (75 to 90%), with and without 40 decoys. Settings were tuned on ten seeds; every number here comes from 20 fresh seeds that were not used for tuning, with 95% intervals.

[[ref interval]]

Pick a setting from the menu under each chart.

[[chart judges-accuracy]]

What the chart says:

- **With decoys and easier judges, the fix pays off where Dawid–Skene fails worst.** With a majority echo family, plain Dawid–Skene gets [[jnum fuse accuracy "Dawid-Skene" family_majority acc=easy]] of links right and `fuse` gets [[jnum fuse accuracy "fuse (default)" family_majority acc=easy]]. Knowing the groups in advance would give [[jnum fuse accuracy "fuse, true groups (ceiling)" family_majority acc=easy]]. On the mixed panel it goes from [[jnum fuse accuracy "Dawid-Skene" mixed acc=easy]] to [[jnum fuse accuracy "fuse (default)" mixed acc=easy]].
- **With harder judges the gain is smaller, and a majority echo family still wins.** There `fuse` gets [[jnum fuse accuracy "fuse (default)" family_majority]], no better than a plain majority vote ([[jnum fuse accuracy "majority vote" family_majority]]), while the ceiling is [[jnum fuse accuracy "fuse, true groups (ceiling)" family_majority]]. Judges this weak fall for decoys too rarely and too randomly for 40 decoys to expose the family. Checking 30 links raises it to [[jnum fuse accuracy "fuse + 30 checked links" family_majority]].
- **Decoys alone are not the fix.** Adding them to plain Dawid–Skene without grouping leaves the majority-family panel at [[jnum fuse accuracy "Dawid-Skene + decoys" family_majority acc=easy]]: a small anchor cannot outweigh five echoing votes.
- **No harm on independent panels:** [[jnum fuse accuracy "fuse (default)" independent]] for `fuse` against [[jnum fuse accuracy "Dawid-Skene" independent]] for plain Dawid–Skene.
- **Without decoys or checked links, `fuse` changes almost nothing.** It only acts where copy detection and learned structure agree, and on these panels that was rare. With nothing to anchor the truth, 30 checked links are the most useful thing you can add.
- **The usual alternatives do not help.** GLAD and MACE from crowd-kit (scored on 10 of the seeds) land where plain Dawid–Skene does on echo-family panels, because neither models judges that depend on each other.

[[chart judges-blocks]]

This is the failure that matters in practice: a group of related judges is wrong together while most of the others are right. With a majority echo family and easier judges, plain Dawid–Skene sides with the wrong block on [[jnum fuse "block wins" "Dawid-Skene" family_majority acc=easy ci=no]] of those links; with 40 decoys, `fuse` does on [[jnum fuse "block wins" "fuse (default)" family_majority acc=easy]].

### How well each test finds the related pairs

[[chart judges-detect]]

AUC here is the chance that a test scores a randomly picked related pair above a randomly picked unrelated one; 0.5 is a coin flip. Precision is the share of the pairs a test flags that really are related, next to the share you would get by flagging pairs at random.

- **The decoy test is the most precise.** When it flags a pair, the pair is almost always related. It misses some pairs when judges are weak, because their mistakes on decoys are spread thin.
- **Copy detection is precise once the truth is good,** which is why `fuse` adds it only after the decoy round. Run alone against a majority echo family, it points at the honest judges instead: look at its precision on that panel with easier judges.
- **Learned structure finds pairs without any decoys,** especially rubber stamps and small families, but it also flags some unrelated pairs, and it struggles with a large family, because a big enough group looks like the truth itself.
- **Leftover agreement depends entirely on the fitted model.** When the model is wrong it flags the wrong pairs, so `fuse` does not use it by default.

### How many decoys you need

[[chart judges-stress]]

With harder judges, 20 decoys are too few to find an echo family, and 80 bring `fuse` close to the ceiling. Decoys that are obviously wrong are a problem: judges rarely fall for them, so there are no shared mistakes to count. Draw decoys from near misses, which is what `plant_decoys` does by default. Sparse panels, where each judge sees only 60% of the links, are harder for every method, and there `fuse` falls back to about what Dawid–Skene does.

## Where it breaks

- **A majority that echoes, with nothing to anchor it.** If most judges share one blind spot and you have no decoys and no checked links, no method that sees only votes can tell which side is right. It is not identifiable. Add decoys or check 30 links.
- **Decoys must be hard enough to fool someone.** The decoy test counts shared mistakes, so a panel that never falls for decoys gives it nothing.
- **Direction is a weak signal.** Among the rubber-stamp pairs copy detection flags, with 40 decoys and harder judges, it names the copier correctly on [[jnum direction "copier named right" "copy detection" rubber_stamps]] of them, gets it backwards on [[jnum direction "copier named wrong" "copy detection" rubber_stamps ci=no]] and says "unclear" on the rest. Without decoys it almost always says "unclear". Treat a direction as a lead to check.
- **A majority echo family among weak judges.** Even with 40 decoys, `fuse` does no better than a plain majority vote there. Add more decoys or checked links, or keep related agents out of the majority.
- **Simulated panels only, so far.** These numbers come from simulations with known structure. Real panels will have messier dependence (partial sharing, groups that change over time). The tests make no assumption about why judges are related, but we have not yet scored them on real review logs.
- **Two answers per link.** The module handles right/wrong votes. Multi-class labels need the categorical version of the model, which exists inside `ds.fit` but is not yet wired through the tests.

## Use it

```python
import polars as pl
from lblkit.judges import detect, fuse, plant_decoys

# 1. Known-wrong links to mix, unmarked, into the review queue
decoys = plant_decoys("eu.md", "us.md", "mapping.csv", n=60)

# 2. After review: one row per vote; vote 1 = "this link is right"
votes = pl.read_csv("votes.csv")      # item_id, judge_id, vote, is_decoy

pairs = detect(votes)                  # each pair of judges, every test, and whether it is flagged
result = fuse(votes)                   # or fuse(votes, gold=checked) with item_id, truth
result.groups                          # e.g. [["agent_a", "agent_b", "analyst_c"]]
result.items                           # item_id, p_right, verdict
```

If you know some judges are related, pass them: `fuse(votes, groups=[["agent_a", "agent_b"]])`.

## What we pulled in, and what we did not

- **crowd-kit** (Toloka, Apache-2.0, last release October 2025) is an optional extra, `pip install lblkit[judges]`, used for the GLAD and MACE baselines in the eval. It is not needed to run the module, and it brings pandas, scikit-learn and transformers with it, which is why it is not a core dependency. Neither GLAD nor MACE models dependence between judges, and on echo-family panels they fail the same way plain Dawid–Skene does.
- **Snorkel and FlyingSquid** are not dependencies. We reimplemented the structure-learning step (about 60 lines of NumPy) rather than take on either package.
