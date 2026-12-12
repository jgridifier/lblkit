"""Unbalanced optimal transport link scorer: a link the transport plan does not support is weak."""

from __future__ import annotations

import numpy as np
import polars as pl

from lblkit.methods import Method


def unbalanced_ot(src: pl.DataFrame, tgt: pl.DataFrame, mapping: pl.DataFrame) -> pl.DataFrame:
    from lblkit.ot import OTConfig, align

    res = align(src, tgt, mapping, OTConfig(marginals="breadth"))
    al = res.alignment
    si = {c: i for i, c in enumerate(src["clause_id"].to_list())}
    tj = {c: j for j, c in enumerate(tgt["clause_id"].to_list())}
    m = mapping.select("source_id", "target_id").filter(
        pl.col("source_id").is_in(list(si)) & pl.col("target_id").is_in(list(tj)))
    sc = al.link_score(np.array([si[s] for s in m["source_id"]], int), np.array([tj[t] for t in m["target_id"]], int))
    return m.with_columns(pl.Series("score", sc))


METHOD = Method(
    name="unbalanced_ot",
    kind="link_scorer",
    fn=unbalanced_ot,
    summary="Entropic unbalanced optimal transport between the two corpora, with target capacities "
            "learned from the mapping; a link that gets little transported mass is flagged as weak.",
    reference="Chizat, Peyre, Schmitzer, Vialard 2018, Scaling algorithms for unbalanced optimal transport problems",
    status="experimental",
    intuition=(
        "Every clause holds a pile of mass and moves it to the clauses on the other side that say the "
        "same thing, cheapest first, without overloading any one target. A link the plan sends almost "
        "nothing along is doubtful; mass that stays home marks a gap."
    ),
    tags=("optimal-transport", "no-training", "two-sided"),
)
