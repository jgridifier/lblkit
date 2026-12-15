"""lblkit.judges: fuse judges' verdicts on links when the judges are not independent.

When several agents and analysts each approve or reject candidate links, Dawid-Skene style
fusion weighs each judge by how often they are right. It assumes they err independently. Two
agents with overlapping training data, or an analyst who approves what the agent said, break
that: their agreement is one witness counted twice, and when they are wrong together they can
outvote the judges who actually checked.

    detect(votes)            which pairs of judges agree more than independent judges would
      decoy_coaccept           on planted known-wrong links (exact test; the most reliable)
      bvr                      leftover agreement after a Dawid-Skene fit (bootstrap p-values)
      copy_detect              shared rare errors, with a guess at who copies whom
      structure                sparse + low-rank split of the vote covariance (no decoys)
    fuse(votes)              Dawid-Skene with decoys / checked links clamped and each detected
                             group of judges counted as one judge
    decoy_rates(votes)       how often each judge approves planted decoys
    plant_decoys(...)        known-wrong links to mix into a review queue
    simulate(spec)           panels with known dependence (tests, eval)
    estimate(detections)     capture-recapture: how many gaps did every finder miss (recapture.py)

Votes: a table item_id, judge_id, vote (1 approve / 0 reject), optional is_decoy, truth.
"""

from .baselines import crowdkit_aggregate, have_crowdkit, majority
from .data import Panel, as_panel, plant_decoys, to_votes
from .detect import DETECTORS, bvr, copy_detect, decoy_coaccept, decoy_rates, detect, groups, structure
from .fuse import STRATEGIES, FuseResult, dawid_skene, fuse
from .recapture import Estimate, estimate, estimate_missed
from .simulate import SCENARIOS, SimPanel, simulate

__all__ = ["Panel", "as_panel", "to_votes", "plant_decoys", "detect", "decoy_coaccept", "bvr", "copy_detect",
           "structure", "decoy_rates", "groups", "DETECTORS", "fuse", "dawid_skene", "FuseResult", "STRATEGIES",
           "majority", "crowdkit_aggregate", "have_crowdkit", "simulate", "SimPanel", "SCENARIOS",
           "estimate", "estimate_missed", "Estimate"]
