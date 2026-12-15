"""Sheaf consistency link scorer: is this link where the rest of the mapping says the clause lands?"""

from __future__ import annotations

import polars as pl

from lblkit.methods import Method
from lblkit.sheaf import SheafConfig, score_links

# settings fixed before the held-out run (dev seeds 100-101, benchmarks/sheaf_dev/eval.py); the
# channel weights are fitted per mapping, label-free, so nothing here is set per corpus
CONFIG = SheafConfig()


def sheaf_consistency(src: pl.DataFrame, tgt: pl.DataFrame, mapping: pl.DataFrame) -> pl.DataFrame:
    return score_links(src, tgt, mapping, CONFIG).select("source_id", "target_id", "score")


METHOD = Method(
    name="sheaf_consistency",
    kind="link_scorer",
    fn=sheaf_consistency,
    summary="Scores each link by how unlikely its target is under the landing spot that the rest of "
            "the mapping predicts for the source (text, the target section tree, co-citation and the "
            "harmonic extension from the source's neighbours), with channel weights fitted on the "
            "mapping itself.",
    reference="Hansen & Ghrist 2019, Toward a spectral theory of cellular sheaves; Zhou et al. 2004, "
              "Learning with local and global consistency (harmonic extension); McFadden 1974 "
              "(conditional logit)",
    status="experimental",
    intuition=(
        "Every source clause gets a guess of where it should land, made from everything except its "
        "own links: its wording, where its other links went, and where its neighbours in the section "
        "tree went. A link that lands far from that guess does not glue in with the rest of the "
        "mapping. Which kinds of evidence to trust is learned from the mapping's own links, so a flat "
        "or one-to-one mapping simply falls back to wording."
    ),
    tags=("graph", "sheaf", "look-alike", "no-training"),
)
