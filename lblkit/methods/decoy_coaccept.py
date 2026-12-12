"""Judge dependence test: do two judges approve the same planted decoys more than chance?"""

from lblkit.judges import decoy_coaccept
from lblkit.methods import Method

METHOD = Method(
    name="decoy_coaccept",
    kind="other",
    fn=decoy_coaccept,
    summary="Flags pairs of judges (agents or analysts) who approve the same planted known-wrong links "
            "more often than their separate approval rates predict; exact test, no model.",
    reference="Fisher 1922 (exact test); Elias & Gygi 2007 (target-decoy); Benjamini & Hochberg 1995",
    status="experimental",
    intuition=(
        "On a decoy the truth is known, so two honest judges' mistakes on it are unrelated. If two "
        "judges keep falling for the same decoys, one of them is echoing the other, or both learned "
        "the same blind spot."
    ),
    tags=("judges", "dependence", "decoys"),
)
