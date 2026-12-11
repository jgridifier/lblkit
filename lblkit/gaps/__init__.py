"""lblkit.gaps: audit an existing mapping between two corpora.

    from lblkit.gaps import audit
    result = audit(source, target, mapping)        # Result (see lblkit.schema)
    result.to_json(); result.to_frame(); result.link_table

Building blocks, usable on their own:
    calibrate.VennAbers, calibrate.conformal_pvalues, calibrate.benjamini_hochberg
    lattice.combination_gap, lattice.jsm_hypotheses, lattice.rough_neighbourhoods
    cycles.round_trip, cycles.triangle, cycles.spectral_sync
    natlog.compare
"""

from .core import ALL_CHECKS, audit

__all__ = ["audit", "ALL_CHECKS"]
