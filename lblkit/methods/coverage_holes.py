"""Coverage holes: name whole topics of one corpus that the other side does not cover.

What's ours, in one paragraph (the full list is at the top of lblkit/holes/core.py and on the
docs page, each claim with its held-out number): de Silva and Ghrist find coverage holes as loops
of sensors around an empty middle; here the middle is observed, so we take connected regions of
low coverage instead (H0 of a superlevel filtration), measure coverage with a calibrated
conformal p-value rather than a radius, and use the filtration's merge tree as the search space of
a Kulldorff-style scan statistic with a permutation p-value. Regions pool evidence, so a topic
gap can be named where no single clause clears the bar, and the region layer sits beside the
per-clause verdicts without changing them.
"""

from lblkit.holes import find_holes
from lblkit.methods import Method

METHOD = Method(
    name="coverage_holes",
    kind="other",
    fn=find_holes,
    summary="Finds regions of neighbouring source clauses that all lack a convincing counterpart: "
            "connected components of a superlevel filtration of conformal gap evidence on the source "
            "graph, each scored as one region (Fisher-style Gamma tail) and calibrated by a "
            "max-statistic Monte Carlo test with fresh conformal null draws; reports each hole with the covered clauses that ring it "
            "and the targets those clauses land on.",
    reference="de Silva & Ghrist 2007, Coverage in sensor networks via persistent homology; Edelsbrunner, "
              "Letscher & Zomorodian 2002 (persistence); Kulldorff 1997, A spatial scan statistic; "
              "Fisher 1932 (combining p-values); Vovk et al. 2005 (conformal prediction)",
    status="experimental",
    intuition=(
        "Lower the water level on a map of how badly each clause is covered: islands of poor coverage "
        "appear, grow and join. Each island is a candidate hole. An island of several clauses that "
        "are each a little suspicious is stronger evidence than any one of them, and a simulation "
        "says how big an island chance alone would make."
    ),
    tags=("topology", "gaps", "coverage", "scan-statistic", "no-training"),
)
