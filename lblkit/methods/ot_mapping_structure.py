"""Fused Gromov-Wasserstein link scorer whose geometry comes from the mapping graph, not the text."""

from __future__ import annotations

import polars as pl

from lblkit.methods import Method
from lblkit.ot.mapstruct import MapStructConfig, score_links

# chosen on dev seeds 100-104 by benchmarks/ot_dev/mapstruct_eval.py tune (mean AUC over all cells);
# with adapt=True and alpha=1 the GW weight is the mapping's redundancy (about 0.05 on NIST, 0.95 on CFTC)
CONFIG = MapStructConfig(alpha=1.0, adapt=True, score="plan", steps=2, walk=1.0, loo="link")


def ot_mapping_structure(src: pl.DataFrame, tgt: pl.DataFrame, mapping: pl.DataFrame) -> pl.DataFrame:
    return score_links(src, tgt, mapping, CONFIG)


METHOD = Method(
    name="ot_mapping_structure",
    kind="link_scorer",
    fn=ot_mapping_structure,
    summary="Unbalanced OT on text cost fused with a Gromov-Wasserstein term whose intra-corpus "
            "geometry is co-link / co-citation in the mapping itself (leave-one-out per link); a link "
            "that gets little transported mass is flagged as weak.",
    reference="Vayer, Chapel, Flamary, Tavenard, Courty 2019, Optimal transport for structured data "
              "with application on graphs (fused Gromov-Wasserstein); Chizat et al. 2018 (unbalanced OT)",
    status="experimental",
    intuition=(
        "A look-alike wrong target reads like the right one, but it sits in the wrong place in the "
        "mapping: the sources that share this source's other targets link targets near the right one, "
        "not near the look-alike. The plan rewards links whose neighbourhoods line up across the two "
        "corpora, and falls back to text when the mapping is one-to-one and has no neighbourhoods."
    ),
    tags=("optimal-transport", "graph", "look-alike", "no-training"),
)
