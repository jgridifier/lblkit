"""Judge fusion that counts each detected echo once."""

from lblkit.judges import fuse
from lblkit.methods import Method

METHOD = Method(
    name="dependence_aware_fusion",
    kind="other",
    fn=fuse,
    summary="Dawid-Skene with planted decoys and checked links clamped, where each detected group of "
            "dependent judges votes as one judge.",
    reference="Dawid & Skene 1979; Dong, Berti-Equille & Srivastava 2009 (discounting copied votes)",
    status="experimental",
    intuition=(
        "Find the echoes, then give each echo one voice: a group's combined vote pattern becomes one "
        "vote with its own track record. Decoys anchor what a wrong link looks like, so a large block "
        "that errs together cannot redefine the truth."
    ),
    tags=("judges", "fusion", "dependence"),
)
