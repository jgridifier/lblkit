"""Mapping-context weak-link score: text similarity blended with what the rest of the mapping says."""

from __future__ import annotations

import polars as pl

from lblkit.methods import Method


def mapping_context(src: pl.DataFrame, tgt: pl.DataFrame, mapping: pl.DataFrame) -> pl.DataFrame:
    from lblkit.gaps import audit

    res = audit(src, tgt, mapping.select("source_id", "target_id"), checks=("weak",), context=True, combine="fixed")
    return res.link_table.select("source_id", "target_id", pl.col("weak_score").alias("score"))


METHOD = Method(
    name="mapping_context",
    kind="link_scorer",
    fn=mapping_context,
    summary="Weak-link score that also asks whether the source's other targets are linked from "
            "the same places as this target; catches wrong links that look textually right.",
    reference="Co-link support (Jaccard) and personalised PageRank on the mapping graph; in-house blend",
    status="default",
    intuition=(
        "A right link usually has company: the sources that point to this target also point to the "
        "source's other targets. A look-alike wrong link sits alone in the mapping even when its words "
        "match. The blend leans on that only as far as the mapping has several links per clause."
    ),
    tags=("graph", "no-training", "look-alike"),
)
