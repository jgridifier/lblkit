"""Fused, semi-relaxed Gromov-Wasserstein: align two embedding spaces that share no coordinates."""

from lblkit.methods import Method
from lblkit.ot.gw import align_spaces

METHOD = Method(
    name="gromov_wasserstein",
    kind="other",
    fn=align_spaces,
    summary="Matches clauses across two embedding spaces with no shared coordinates by making each "
            "side's internal distances agree, started from a few known links (fused, semi-relaxed, "
            "annealed entropic Gromov-Wasserstein).",
    reference="Memoli 2011; Peyre, Cuturi & Solomon 2016 (entropic GW); Vayer et al. 2019 (fused GW); "
              "Vincent-Cuaz et al. 2022 (semi-relaxed GW); Moschella et al. 2023 (relative representations)",
    status="experimental",
    intuition=(
        "Two maps of the same city drawn by people who never met use different coordinates, but the "
        "distances between landmarks agree. Pin a few landmarks you know on both maps, then slide every "
        "other point to where its distances to everything else match best."
    ),
    tags=("optimal-transport", "representations", "cross-model", "few-anchors"),
)
