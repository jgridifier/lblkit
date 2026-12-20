"""Learned wrong-link combiner: a non-negative additive model trained on decoys from the mapping itself."""

from __future__ import annotations

import polars as pl

from lblkit.methods import Method


def decoy_gam(src: pl.DataFrame, tgt: pl.DataFrame, mapping: pl.DataFrame) -> pl.DataFrame:
    from lblkit.gaps import audit

    res = audit(src, tgt, mapping.select("source_id", "target_id"), checks=("weak",), combine="learned")
    return res.link_table.select("source_id", "target_id", pl.col("weak_score").alias("score"))


METHOD = Method(
    name="decoy_gam",
    kind="link_scorer",
    fn=decoy_gam,
    summary="Learns, per corpus pair and without labels, how much to trust each wrong-link clue (similarity, rank, "
            "missing terms, co-links, two-step paths, reading order) by telling the mapping's links from decoy "
            "links swapped into it; weights are non-negative, so every score splits into one push per clue.",
    reference="Positive-unlabelled learning (Elkan & Noto 2008) with decoys as the known negatives; additive "
              "glass-box form as in Lou, Caruana & Gehrke 2012 (GA2M/EBM); in-house decoy design",
    status="experimental",
    intuition=(
        "Make some mistakes on purpose: swap a few targets for random ones, look-alikes and next-door clauses. "
        "Then ask which clues tell your planted mistakes from the mapping's own links. On near-copies the words "
        "win; on threat-to-control mappings the words mislead and the shape of the mapping wins. "
        "audit(combine='auto'), the default, uses this only where it clearly beats the fixed weights."
    ),
    tags=("graph", "no-training", "look-alike", "explainable"),
)
