"""lblkit.ot: partial and unbalanced optimal transport between two corpora.

Moves each clause's mass onto the clauses of the other corpus that say the same thing. Mass that
finds no cheap counterpart stays home: that is a gap (source side) or a hole (target side). An
existing mapping's links that the plan does not support are weak links.

    from lblkit.ot import align, OTConfig
    res = align("us.md", "eu.md", "mapping.csv", OTConfig(marginals="breadth"))

Gromov-Wasserstein (lblkit.ot.gw): align two embedding spaces with no shared coordinates from their
internal distances and a few known links: align_spaces(X, Y, anchors).

Kernels: NumPy reference in lblkit.ot.core; the optional Rust extension lblkit_ot_rs
(rust/lblkit-ot-rs) is used automatically when installed (lblkit.ot.backend).
"""

from .align import Alignment, OTConfig, align, bh, breadth_marginals, cocluster_strata, conformal_gap_pvalues, transport
from .backend import available as rust_available
from .gw import GWConfig, align_spaces, fused_gw
from .explain import explain_links
from .plans import balanced, partial, unbalanced

__all__ = ["align", "transport", "OTConfig", "Alignment", "breadth_marginals", "cocluster_strata",
           "conformal_gap_pvalues", "bh", "rust_available", "balanced", "unbalanced", "partial",
           "GWConfig", "align_spaces", "fused_gw", "explain_links"]
