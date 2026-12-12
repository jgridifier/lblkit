"""Judge dependence test: copy detection from truth discovery."""

from lblkit.judges import copy_detect
from lblkit.methods import Method

METHOD = Method(
    name="copy_detection",
    kind="other",
    fn=copy_detect,
    summary="Bayes factor that one judge copies another (shared mistakes are the tell), with a guess at "
            "who copies whom.",
    reference="Dong, Berti-Equille & Srivastava 2009, Integrating conflicting data: the role of source dependence",
    status="experimental",
    intuition=(
        "Two careful judges often agree on the right answer; that proves nothing. Agreeing on the same "
        "wrong answers is what independent judges rarely do. Copy detection weighs shared mistakes "
        "against shared right answers, using the other judges to say which is which."
    ),
    tags=("judges", "dependence", "truth discovery"),
)
