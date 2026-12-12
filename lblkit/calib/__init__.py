"""lblkit.calib: wrong-link probabilities that hold up on corpus pairs nobody labelled.

    calibrate(source, target, mapping)   label-free P(wrong) per link from decoys (two-groups model)
    TwoGroups, make_decoys               the pieces, for any score where higher = more likely wrong
    recalibrate, ppi_mean                use a few checked links: bend the probabilities, and get
                                         the mapping's error rate with a valid interval
See core.py for the method and its assumption (decoys must look like your wrong links).
"""

from .api import calibrate, decoy_scores, scores_and_decoys
from .core import (DECOY_KINDS, TwoGroups, classical_mean, confirm_by_mean, make_decoys, ppi_mean,
                   recalibrate, saerens_prior, storey_pi0)

KINDS = {"link_verdict"}  # P(link is wrong), with label confirmed right / unsure / likely wrong

__all__ = ["calibrate", "decoy_scores", "scores_and_decoys", "TwoGroups", "make_decoys", "recalibrate", "ppi_mean", "classical_mean",
           "confirm_by_mean", "saerens_prior", "storey_pi0", "DECOY_KINDS", "KINDS"]
