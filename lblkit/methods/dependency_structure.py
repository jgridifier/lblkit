"""Judge dependence test: sparse + low-rank structure learning (no decoys, no labels)."""

from lblkit.judges import structure
from lblkit.methods import Method

METHOD = Method(
    name="dependency_structure",
    kind="other",
    fn=structure,
    summary="Splits the inverse covariance of the votes into a sparse part (which judges depend on "
            "each other) and a rank-one part (the shared truth) with robust PCA.",
    reference="Varma, Sala, He, Ratner & Re 2019, Learning dependency structures for weak supervision models",
    status="experimental",
    intuition=(
        "Every judge's votes are correlated with every other's because they all track the truth; that "
        "part is one pattern repeated across the table. Subtract it and what is left are the few pairs "
        "linked directly. Works from votes alone, but needs many items."
    ),
    tags=("judges", "dependence", "no-labels"),
)
