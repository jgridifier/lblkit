"""Standard aggregators from crowd-kit (Toloka, Apache-2.0), for comparison.

crowd-kit is optional (`pip install lblkit[judges]`); it pulls in pandas, scikit-learn and
transformers, so lblkit's own code never needs it. Every aggregator here assumes judges are
independent given the truth; they are the baseline the dependence fixes are scored against.

    majority      share of approvals (no dependency)
    ck_ds         crowd-kit DawidSkene (Dawid & Skene 1979)
    ck_glad       crowd-kit GLAD (Whitehill et al. 2009): judge skill and item difficulty
    ck_mace       crowd-kit MACE (Hovy et al. 2013): judges who sometimes answer at random
"""

from __future__ import annotations

import numpy as np
import polars as pl

from .data import MISSING, as_panel
from .ds import majority as _majority

CROWDKIT = ("ck_ds", "ck_glad", "ck_mace")


def have_crowdkit() -> bool:
    try:
        import crowdkit  # noqa: F401
    except Exception:
        return False
    return True


def majority(votes, gold=None) -> pl.DataFrame:
    p = as_panel(votes, gold)
    return pl.DataFrame({"item_id": p.items, "p_right": _majority(p.V)})


def crowdkit_aggregate(votes, method: str = "ck_ds", *, seed: int = 0) -> pl.DataFrame:
    """item_id, p_right from a crowd-kit aggregator. Raises MissingExtra without crowd-kit."""
    from .._optional import require

    agg = require("crowdkit.aggregation", "judges", "crowd-kit baselines")
    GLAD, MACE, DawidSkene = agg.GLAD, agg.MACE, agg.DawidSkene
    import pandas as pd  # crowd-kit's own interface; installed with it

    p = as_panel(votes)
    r, c = np.nonzero(p.V != MISSING)
    df = pd.DataFrame({"task": [p.items[i] for i in r], "worker": [p.judges[j] for j in c],
                       "label": p.V[r, c].astype(int)})
    if method == "ck_ds":
        agg = DawidSkene(n_iter=100)
    elif method == "ck_glad":
        agg = GLAD(n_iter=100, silent=True)
    elif method == "ck_mace":
        agg = MACE(n_iter=100, random_state=seed)
    else:
        raise ValueError(f"method must be one of {CROWDKIT}")
    proba = agg.fit_predict_proba(df)
    col = 1 if 1 in proba.columns else proba.columns[-1]
    s = proba[col].reindex(p.items).fillna(0.5)
    return pl.DataFrame({"item_id": p.items, "p_right": s.to_numpy().astype(float)})
