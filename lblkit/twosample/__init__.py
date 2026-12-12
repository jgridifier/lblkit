"""Kernel two-sample tests: do two corpora cover the same ground, and where do they not?

    from lblkit.twosample import compare
    res = compare("eu.md", "us.md", a_name="EU", b_name="US")

MMD with a permutation null (Gretton et al. 2012), its witness function (where one side has
mass the other lacks), the ME test with interpretable test locations (Jitkrittum et al. 2016),
plus lblkit's additions: two-sided peaks with their own thresholds, one test per shared concept
with BH (shares counted by text, optional step-down), peaks tested inside flagged concepts, a
polarity-and-modality kernel, a style map (CCA) fitted on mapped pairs, concept-weighted BH for the
gap ledger, the unmapped-remainder check, and a plug for any encoder (encoders.py).
See lblkit/twosample/README.md.
"""

from .api import BASE, DEFAULT, KINDS, Analysis, Options, analyse, compare, gap_ledger, remainder, witness_for
from .api import embed
from .core import embed_texts, fit_style_map, polarity_features

__all__ = ["compare", "remainder", "gap_ledger", "analyse", "Analysis", "Options", "BASE", "DEFAULT", "KINDS",
           "embed_texts", "embed", "witness_for", "fit_style_map", "polarity_features"]
