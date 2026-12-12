# lblkit.ot: partial and unbalanced optimal transport

Every clause in one corpus holds a unit of mass and moves it to the clauses in the other corpus
that say the same thing, cheapest first, without overloading any one target. Mass that finds no
cheap counterpart stays home. The plan gives three things:

- **alignment**: soft, many-to-many, capacity-aware (`Alignment.plan`)
- **gaps on both sides**: unmatched source mass (`source_gap`, findings `uncovered`) and
  unmatched target mass (`target_gap`, findings `unmapped_target`), each with a conformal p-value
  against the clauses the mapping covers and Benjamini-Hochberg likely-gap calls at `alpha`
- **weak links** in an existing mapping: links the plan sends less than their fair share
  (`link_score`, findings `weak_link`)

```python
from lblkit.ot import align, OTConfig
res = align("eu.md", "us.md", "mapping.csv", OTConfig(marginals="breadth"))
res.alignment.source_gap      # one number per source clause
```

CLI (after proposals/ot-cli-kinds-and-rust-extra.md is applied): `lblkit ot eu.md us.md -m mapping.csv`.

## The problem solved

With S the similarity of source i and target j, cost C = (r - S) / s where r is the median of the
sources' best similarity and s the median of (best - median) similarity per source. Both are read
off S without labels, so one eps and tau carry across corpus pairs.

Unbalanced (default), Chizat, Peyre, Schmitzer, Vialard (2018):

    min_T <C, T> + eps KL(T | a x b) + tau KL(T 1 | a) + tau KL(T' 1 | b)

Partial (`mode="partial"`): min <C, T> + eps KL(T | a x b) s.t. T 1 <= a, T' 1 <= b, 1'T1 = mass.
Balanced (`mode="balanced"`) is the plain-OT baseline.

The KL is taken against a x b, not the bare entropy, so the answer does not depend on how many
clauses each side has. Kernels are log-domain (stable at small eps): `core.py` (NumPy) and
`rust/lblkit-ot-rs` (same arithmetic, parity 1e-15).

## Switches (each scored on its own in the eval)

| switch | what it does | from the scout card |
|---|---|---|
| `mode` | unbalanced / partial / balanced | the method itself, and the plain-OT baseline |
| `marginals="breadth"` | target capacity = how often the mapping uses it (+1), source mass = its link count | learned breadth marginals (the edge in run C1) |
| `mask="cocluster"` | label-free concept strata from spectral co-clustering (Dhillon 2001); transport across strata costs `mask_penalty`. Bring your own strata (EuroVoc, FIBO) with `align(strata=...)` | ontology-masked cost |
| `structure=alpha` | fused Gromov-Wasserstein term (Vayer et al. 2019) by linearisation, the unbalanced inner solve as in Thual et al. (2022): linked clauses' neighbourhoods should line up. Geometry from intra-corpus similarity or a clause hierarchy (`structure_from="groups"`) | FGW upgrade with hierarchy |
| `topk=k` | solve only on each clause's k cheapest pairs (sparse kernel) | top-k sparsification for scale |
| `backend` | `auto` uses the Rust core when installed | Rust kernel with log-domain stabilisation |

Gap inference (conformal p-values + BH) is always on in `align`.

## Defaults

eps = 0.1, tau = 0.3 (cost units), chosen on dev seeds 100-104 (benchmarks/ot_dev); the eval
scores seeds 0-2.

## Structure from the mapping (`lblkit.ot.mapstruct`, experimental)

Fused GW where the intra-corpus geometry is co-link / co-citation in the mapping under audit
(diffused two steps on the link graph), linearised around the mapping as the coupling, leave-one-out
per link, GW weight = the mapping's redundancy. Link scorer `ot_mapping_structure`; eval and kill
tests in `benchmarks/ot_dev/mapstruct_eval.py`. On CFTC it matches co-link support alone (the
transport adds nothing measurable over it); on one-to-one NIST it falls back to text OT.

## Limits

- Transductive: the plan depends on the whole batch; adding clauses changes other clauses' scores.
- The conformal calibration set is the clauses the mapping links, treated as covered.
  Exchangeability with the clauses under test is approximate.
- The fused GW step is a linearised heuristic. It is not the exact unbalanced GW of
  Sejourne, Vialard, Peyre (2021).
- Speed: on dense problems at moderate eps, POT's scaling-domain Sinkhorn (no exponentials) is as
  fast as the Rust log-domain kernel; the log domain is what stays correct at small eps. The Rust
  gain is largest on the sparse top-k path (benchmarks/ot_speed).

## Experimental: concept-cluster (hierarchical) OT, `lblkit.ot.hier`

Cluster both corpora into concepts (spectral co-clustering or joint TF-IDF/LSA, hard or soft),
solve unbalanced OT between cluster measures, then within matched cluster pairs, and combine
(HOTT-style, Yurochkin et al. 2019). Link plug-in: `ot_concept_clusters` (experimental). Kill test:
`HierConfig(shuffle=seed)` permutes cluster memberships (same sizes); `k=1` is flat OT exactly.
Settings were picked on dev seeds only (benchmarks/ot_dev/hier_tune.py); results in
benchmarks/ot_dev/hier_eval.csv (gaps, test seeds 1000-1009) and hier_links.csv (links, seeds 0-2).

- Gaps: no setting beats flat OT or nearest neighbour. The dev-best setting is a weak concept prior
  that reproduces flat OT; real two-level plans lose AUC on NIST (0.93 vs 0.97 flat).
- Wrong links: on CFTC the plug-in lifts the look-alike tiers (T4 0.50 vs nearest neighbour 0.15,
  unbalanced OT 0.27; random clusters 0.28) and T0/T2 slightly, but T4 only reaches chance level.
  On NIST it costs look-alike AUC (T4 0.81 vs 0.92) and random clusters do as well there.
