"""Kernel two-sample tests (MMD witness, ME test) with lblkit's enhancements: lblkit.twosample.compare."""

from __future__ import annotations

from lblkit.methods import Method
from lblkit.twosample import compare

METHOD = Method(
    name="kernel_two_sample",
    kind="other",
    fn=compare,
    summary="Asks whether two rulebooks cover the same ground as a whole, and where one is thinner: "
            "an MMD permutation test with a two-sided witness, per-concept tests (shares by text, BH), the missing "
            "part found inside each flagged concept, the ME test's few test locations, and optional style "
            "alignment on mapped pairs and a polarity kernel. fn(a, b, **options) -> lblkit Result.",
    reference="Gretton et al. 2012 (MMD, witness); Jitkrittum et al. 2016 (ME test); Genovese, Roeder and "
              "Wasserman 2006 (weighted BH); Hotelling 1936 (CCA); stratification, blocked permutations and remainder check in-house",
    status="experimental",
    intuition=(
        "Pour both rulebooks into the same space as two clouds of points. If they cover the same ground, the "
        "clouds sit on top of each other; the witness is a landscape that rises where one side has more points "
        "than the other. A permutation test asks whether the landscape is any bumpier than shuffled labels make it."
    ),
    tags=("distribution-test", "corpus-level", "no-training", "permutation"),
)
