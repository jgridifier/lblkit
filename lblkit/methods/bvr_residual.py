"""Judge dependence test: agreement left over after a Dawid-Skene fit."""

from lblkit.judges import bvr
from lblkit.methods import Method

METHOD = Method(
    name="bvr_residual",
    kind="other",
    fn=bvr,
    summary="Compares each pair of judges' votes with what a fitted Dawid-Skene model expects (bivariate "
            "residual); bootstrap p-values for agreeing too much.",
    reference="Magidson & Vermunt 2004 (bivariate residuals); Oberski, van Kollenburg & Vermunt 2013",
    status="experimental",
    intuition=(
        "Fit the usual model, which treats judges as independent, then look at each pair's 2x2 table of "
        "votes. A pair that agrees far more than the model predicts is a pair the model got wrong. It "
        "trusts the fit, so a large block that fools the fit can make honest judges look like the echo."
    ),
    tags=("judges", "dependence", "latent class"),
)
