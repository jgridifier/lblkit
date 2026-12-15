"""Capture-recapture: estimate how many gaps every finder missed, with an interval."""

from lblkit.judges.recapture import estimate
from lblkit.methods import Method

METHOD = Method(
    name="capture_recapture",
    kind="other",
    fn=estimate,
    summary="Log-linear capture-recapture over several gap finders, with dependent finders and uneven "
            "gap difficulty modelled from planted (seeded) gaps; returns the gaps nobody found with a 95% "
            "profile-likelihood interval.",
    reference="Fienberg 1972 (log-linear capture-recapture); Darroch et al. 1993 (heterogeneity); "
              "Mills 1972 (error seeding); Cormack 1992 (profile-likelihood intervals); Buckland et al. 1997",
    status="experimental",
    intuition=(
        "Ecologists count fish they never saw by tagging some and catching again: the overlap between "
        "two catches tells how big the lake is. Here each gap finder is a catch. Finders that copy each "
        "other overlap too much and make the lake look small, so we plant a few gaps we know about and "
        "watch how the finders find those."
    ),
    tags=("judges", "gaps", "coverage", "ecology"),
)
