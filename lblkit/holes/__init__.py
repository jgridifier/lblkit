"""Coverage holes: regions of one corpus that the other side does not cover, as structure.

The per-clause gap test (lblkit.gaps) asks of each unlinked clause "does anything on the other
side look like a real match?". This module asks the same question of whole neighbourhoods: a run
of neighbouring clauses that all come back weak is a missing topic, and is reported as one hole
with the covered clauses that ring it and the place on the other side where it would sit.

    find_holes   holes with permutation p-values, ring and shore, plus a per-clause table
    hole_scores  per unlinked clause: gap score with regional evidence (higher = more gap-like)
    HolesConfig  the few settings (fixed before the held-out run; see the docs page)

See lblkit/holes/core.py for the construction and the "What's ours" list.
"""

from .core import (
    HolesConfig,
    HolesResult,
    ball_candidates,
    coverage_field,
    find_holes,
    gamma_logsf,
    hole_scores,
    merge_tree_candidates,
    region_stat,
    source_graph,
)

__all__ = [
    "HolesConfig",
    "HolesResult",
    "ball_candidates",
    "coverage_field",
    "find_holes",
    "gamma_logsf",
    "hole_scores",
    "merge_tree_candidates",
    "region_stat",
    "source_graph",
]
