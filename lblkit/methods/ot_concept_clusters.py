"""Concept-cluster (hierarchical) optimal transport link scorer: transport between concept
clusters of the two corpora first, then between the clauses of matched cluster pairs; a link the
two-level plan does not support is weak."""

from __future__ import annotations

import polars as pl

from lblkit.methods import Method

# chosen on dev seeds 100-104 only (benchmarks/ot_dev/hier_tune.py links); eval scores seeds 0-2
# (best mean AUC over the 14 NIST + CFTC verify cells of 217 + 45 settings; hier_tune_links.csv)
CONFIG = dict(cluster="lsa", k_scale=2.0, soft=1, cluster_cost="chamfer", combine="normalise",
              eps_c=0.1, tau_c=0.1, marginals="breadth")


def ot_concept_clusters(src: pl.DataFrame, tgt: pl.DataFrame, mapping: pl.DataFrame) -> pl.DataFrame:
    from lblkit.ot.hier import HierConfig, hier_link_scores

    pairs, sc = hier_link_scores(src, tgt, mapping, HierConfig(**CONFIG))
    return pairs.with_columns(pl.Series("score", sc))


METHOD = Method(
    name="ot_concept_clusters",
    kind="link_scorer",
    fn=ot_concept_clusters,
    summary="Two-level optimal transport: unbalanced OT between concept clusters of the two corpora, "
            "then between the clauses of matched cluster pairs; a link that gets little of the "
            "combined plan's mass is flagged as weak.",
    reference="Yurochkin et al. 2019, Hierarchical optimal transport for document representation (HOTT); "
              "Lee, Dabagia, Dyer, Rozell 2019, Hierarchical optimal transport for multimodal distribution alignment",
    status="experimental",
    intuition=(
        "Clauses are first pooled into concepts, so a noisy paraphrase borrows the vocabulary of its "
        "neighbours. Concepts are matched to concepts, and only then do clauses inside matched "
        "concepts trade mass. A link between clauses of concepts that were not matched gets little mass."
    ),
    tags=("optimal-transport", "no-training", "two-sided", "clustering"),
)
