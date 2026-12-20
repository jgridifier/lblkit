"""lblkit.gaps: audit an existing mapping between two corpora.

    from lblkit.gaps import audit
    result = audit(source, target, mapping)        # Result (see lblkit.schema)
    result.to_json(); result.to_frame(); result.link_table

    from lblkit.gaps import suggest
    sug = suggest(source, target, mapping)          # targets for unlinked sources, word bridge from the links
    sug.candidates; sug.why(source_id, target_id)

Building blocks, usable on their own:
    calibrate.VennAbers, calibrate.conformal_pvalues, calibrate.benjamini_hochberg
    lattice.combination_gap, lattice.jsm_hypotheses, lattice.rough_neighbourhoods
    cycles.round_trip, cycles.triangle, cycles.spectral_sync
    natlog.compare
"""

from .bridge import suggest
from .core import ALL_CHECKS, audit

__all__ = ["audit", "suggest", "ALL_CHECKS"]
