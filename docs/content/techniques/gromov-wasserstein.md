---
title: Matching across embeddings
kicker: technique · cross-representation
order: 14
tool: lblkit.ot · align_spaces, fused_gw
answers: When the two corpora were embedded by different models, so their vectors cannot be compared directly, which clauses correspond?
status: experimental
color: teal
plugins: gromov_wasserstein
dek: Gromov–Wasserstein matches two point clouds by their shapes, comparing distances inside each space and never across them. A few known links pin the shape down. On NIST it beats the standard cross-space baselines at every anchor share. On the CFTC → EU pairs it does not, and a kill test shows why: there the shape carries no signal.
---

## The question

Everything else in lblkit compares a source clause with a target clause directly: the same TF-IDF vocabulary, the same embedding model. That breaks in real work more often than it looks:

- The two sides were embedded by different teams, models or vendors, and only the vectors were kept.
- One side is code and the other policy, or one side is in another language, and each needs its own model.
- A model was upgraded, and the old corpus was never re-embedded.

The coordinates then mean different things on each side. The cosine between a source vector and a target vector is noise.

The shapes still mean something. If two clauses are close to each other in one space, their counterparts should be close to each other in the other space.

[[fig gw-shapes]]

## Shapes, then anchors

Gromov–Wasserstein (Mémoli 2011) finds the soft matching that keeps every pair of points about as far apart on one side as on the other. It needs only the distance matrix inside each space.

Pure shape matching has many near-ties: a regulation's clause cloud has symmetries and noise, and a reflection of the right answer fits almost as well. So lblkit fuses it with a small amount of supervision, the links you already trust:

[[fig gw-fused]]

## For the transport people

<details class="math" markdown="1" open>
<summary>The problem lblkit solves</summary>

Source points x<sub>i</sub> with weights a, target points y<sub>j</sub> with weights b, in different spaces. Intra-space costs C<sub>1</sub> (n × n) and C<sub>2</sub> (m × m), a cross cost M (n × m) from the anchors. Fused, semi-relaxed, entropic GW (Vayer et al. 2019; Vincent-Cuaz et al. 2022):

min<sub>T ≥ 0, T1 = a</sub> α Σ<sub>ijkl</sub> (C<sub>1,ik</sub> − C<sub>2,jl</sub>)² T<sub>ij</sub> T<sub>kl</sub> + (1 − α) ⟨M, T⟩ + ε KL(T ‖ a⊗b) + τ KL(Tᵀ1 ‖ b)

The source marginal is hard, so every source clause sends all of its mass somewhere; the target marginal is soft at price τ, so a target with no counterpart need not be filled and a heavily cited target can take more.

**Solver.** Successive linearisation (Peyré, Cuturi & Solomon 2016). For the square loss the gradient in T is

∇ = (C<sub>1</sub>⊙C<sub>1</sub>) p 1ᵀ + 1 ((C<sub>2</sub>⊙C<sub>2</sub>) q)ᵀ − 2 C<sub>1</sub> T C<sub>2</sub>ᵀ,  p = T1, q = Tᵀ1,

using the plan's own marginals, which matters once the target side is relaxed. Each outer step solves an entropic unbalanced OT problem with cost α∇ + (1 − α)M through `lblkit.ot.backend.sinkhorn`: the Rust log-domain core when it is installed, NumPy otherwise. ε is annealed geometrically from 1 to 0.05 over 8 steps, then held for up to 30 more, starting from an M-only plan. Annealing is what keeps the non-convex problem out of the reflected solutions.

**Intra-space costs.** Raw cosine distances in high dimension concentrate: everything is about equally far from everything. lblkit uses shortest-path (geodesic) distance on a symmetric k-nearest-neighbour graph (k = 10, Isomap-style), scaled to mean 1, so only the local neighbourhoods carry information. Diffusion distance is available and was worse here.

**Anchor cost.** Each point's fingerprint is its cosine to each anchor on its own side, centred per anchor (relative representations, Moschella et al. 2023). M<sub>ij</sub> is the cosine distance between fingerprints. For an anchor source, M is set to its minimum on its known targets and its maximum elsewhere.

**Reading the answer.** The plan rations each target's mass, which is a one-to-one prior. When the anchors show targets shared by several sources (more than 1.2 anchor links per anchored target), lblkit instead ranks targets by a row-wise softmax of the final fused cost, exp(−F<sub>ij</sub>/ε) normalised over j, so a popular target is not rationed. `GWConfig(readout="plan" | "cost" | "auto")`.

**Defaults.** α = 0.5, ε = 0.05, τ = 0.5, k = 10, chosen on NIST tuning seeds 100–101 only. Self-learning rounds (adding confident mutual best matches as new anchors) and hubness correction (CSLS) are available and did not help on the tuning seeds, so they are off.

</details>

## What we measured

To make the spaces truly different, the source side is embedded with word-level LSA (64 dimensions) and the target side with character n-gram LSA (96 dimensions), each fitted on its own side only. No method gets a shared space except the grey dashed reference, which is what you would get if you could re-embed both sides together: it is the ceiling, not a competitor.

Settings were chosen on NIST. The CFTC → EU pairs were held out, with one exception, stated plainly: the first held-out run lost badly on CFTC → EU clauses, and the cause (the plan rations targets that many clauses share) led to the readout switch above. That switch was decided from the cause, not searched over, and leaves NIST unchanged, but the CFTC pairs are no longer strictly held out.

The baselines get the same anchors:

- **Relative representations.** Compare the fingerprints directly, nearest neighbour on anchor similarities. This is the anchor cost alone, with no shape term.
- **Ridge map.** Learn a linear map from one space to the other on the anchor pairs (the standard way to align word embeddings), then nearest neighbour.
- **Pure GW, no anchors.** Shape alone.

### Proposing links

Each source is ranked against every target. A hit is a right target in the top three.

[[chart gw-retrieve]]

- **On NIST it wins at every anchor share.** With a quarter of the links as anchors, fused GW finds a right target in the top three for [[gwnum retrieve hit@3 gromov_wasserstein nist T0 anchors=0.25]] of sources, against [[gwnum retrieve hit@3 "relative representations" nist T0 anchors=0.25]] for relative representations and [[gwnum retrieve hit@3 "ridge map" nist T0 anchors=0.25]] for a ridge map. Chance is under 0.01. NIST is also where the settings were chosen.
- **On CFTC → EU it does not.** On the units it ties the ridge map ([[gwnum retrieve hit@3 gromov_wasserstein cftc_units T0 anchors=0.25]] against [[gwnum retrieve hit@3 "ridge map" cftc_units T0 anchors=0.25]]). On the clauses it loses: [[gwnum retrieve hit@3 gromov_wasserstein cftc_clause T0 anchors=0.5]] against [[gwnum retrieve hit@3 "ridge map" cftc_clause T0 anchors=0.5]] with half the links as anchors. Before the readout switch it scored at most 0.10 there.
- **Shape alone finds almost nothing.** Pure GW with no anchors scores [[gwnum retrieve hit@3 "pure GW, no anchors" nist T0 anchors=0.1]] on NIST and [[gwnum retrieve hit@3 "pure GW, no anchors" cftc_clause T0 anchors=0.1]] on the CFTC clauses.
- **A shared space is far better when you can have one.** The reference scores [[gwnum retrieve hit@3 "reference: tfidf_word, shared coordinates" nist T0 anchors=0.25]] on NIST, where 800-171 reuses 800-53's wording. One surprise: on the CFTC clauses, a ridge map with half the links as anchors ([[gwnum retrieve hit@3 "ridge map" cftc_clause T0 anchors=0.5]]) matches the shared space ([[gwnum retrieve hit@3 "reference: tfidf_word, shared coordinates" cftc_clause T0 anchors=0.5]]), because it learns from the anchors which words matter.

### Checking a mapping

The same tests the rest of lblkit faces: wrong links planted at random or at the most similar wrong target, and unlinked sources that are real gaps or links nobody made. Four-fifths of the mapping serves as anchors; each fold is scored with its own links held out.

[[chart gw-checks]]

- **Look-alike wrong links on NIST: GW is the best cross-space check** ([[gwnum verify auc gromov_wasserstein nist T4]] against [[gwnum verify auc "relative representations" nist T4]] and [[gwnum verify auc "ridge map" nist T4]]), but well behind the shared-space checks ([[gwnum verify auc "reference: ot_mapping_structure, shared coordinates" nist T4]] for lblkit's mapping-structure transport).
- **On CFTC → EU clauses it is behind both baselines** on random and look-alike wrong links (look-alikes: [[gwnum verify auc gromov_wasserstein cftc_clause T4]] against [[gwnum verify auc "ridge map" cftc_clause T4]]).
- **Gaps are out of reach for every cross-space method.** Telling a real gap from a missing link sits near chance for all of them (GW [[gwnum uncovered auc gromov_wasserstein nist T0]] on NIST), against [[gwnum uncovered auc "reference: 1 - max tfidf_word, shared coordinates" nist T0]] in a shared space.

### Kill tests

If the gain comes from the shape, breaking the shape should remove it. Two ways: shuffle the target side's distance matrix (the anchors still work, the geometry is noise), and replace the source embeddings with random vectors.

[[chart gw-kill]]

- **NIST: the shape is doing the work.** Shuffle the target side's distances and hit@3 at 25% anchors falls from [[gwnum retrieve hit@3 gromov_wasserstein nist T0 anchors=0.25]] to [[gwnum retrieve hit@3 gromov_wasserstein nist T0 anchors=0.25 kill="shuffled geometry"]], below the anchor-only baselines. Random source vectors give [[gwnum retrieve hit@3 gromov_wasserstein nist T0 anchors=0.25 kill="random source space"]].
- **CFTC → EU: the shape adds nothing.** With shuffled geometry the clauses score [[gwnum retrieve hit@3 gromov_wasserstein cftc_clause T0 anchors=0.25 kill="shuffled geometry"]], against [[gwnum retrieve hit@3 gromov_wasserstein cftc_clause T0 anchors=0.25]] with the real one. Whatever GW gets there comes from the anchors, and a ridge map uses anchors better. This is the honest reason it loses: the two clause clouds are not close to isometric once one side is reworded by different drafters, so matching distances has nothing to hold on to.
- Runtime: about [[gwnum runtime seconds gromov_wasserstein nist T0 anchors=0.25]] per solve on NIST (97 × 1,014) in NumPy; the Rust core was not built for this run.

## Where it breaks

- **When the two sides are not drafted alike.** GW assumes distances inside one space mirror distances inside the other. NIST 800-171 was written from 800-53, so they do. The CFTC and EU rules were drafted separately, and the kill test shows the shape signal vanishes. Run the shuffled-geometry check on your own pair before trusting it.
- **It needs anchors.** Shape alone found almost nothing on these corpora. Budget for at least a tenth of the links as known pairs.
- **A ridge map is the baseline to beat.** It is cheaper and, where the shapes do not match, better. lblkit keeps GW as experimental until it beats a ridge map on a pair it was not tuned on.
- **It is not a substitute for a shared space.** If you can embed both sides with the same model, do: the reference line is well above every cross-space method.
- **Quadratic memory.** C<sub>1</sub>, C<sub>2</sub> and the plan are dense. A thousand clauses a side takes a few seconds; ten thousand needs the sparse path, which this version does not have.
- **Transductive.** The plan depends on the whole batch, as for every transport method in lblkit.

## Use it

```python
from lblkit.ot import GWConfig, align_spaces

# X: source vectors (n × d1), Y: target vectors (m × d2), anchors: list of (source_index, target_index)
res = align_spaces(X, Y, anchors, GWConfig(alpha=0.5, tau=0.5))
res.similarity()             # n × m, each row sums to one: where each source's mass went
res.plan, res.gw_cost        # the raw plan and its objective
res.converged, res.backend   # "rust" or "numpy"
```

`fused_gw(C1, C2, M)` takes your own intra-space costs if you have a better geometry, such as a citation graph.

## Reproduce

```bash
python -m eval.suite.gw            # test seeds 0-4; writes eval/scores/gromov_wasserstein.json
python -m eval.suite.gw --dev      # tuning seeds, NIST only
```
