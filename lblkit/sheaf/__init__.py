"""Sheaf consistency: does a corpus-to-corpus mapping glue together, and where does it tear?

Local links in a mapping can each read fine and still fail to fit together. This module treats
the mapping as data on a sheaf over the source corpus and scores each link by how well the rest
of the mapping, built without that link, predicts it.

    score_links     per-link discord (higher = more likely wrong) with a per-channel breakdown
    consistency     one number per mapping plus the clauses where it tears
    suggest_targets where an unmapped source clause should land, from text and its neighbours
    SheafConfig     the few settings (none needs tuning per corpus; see the docs page)

See lblkit/sheaf/core.py for the construction.
"""

from .core import (
    CHANNELS,
    SheafConfig,
    consistency,
    fit_channel_weights,
    id_tree_kernel,
    link_features,
    score_links,
    suggest_targets,
)

__all__ = [
    "CHANNELS",
    "SheafConfig",
    "consistency",
    "fit_channel_weights",
    "id_tree_kernel",
    "link_features",
    "score_links",
    "suggest_targets",
]
