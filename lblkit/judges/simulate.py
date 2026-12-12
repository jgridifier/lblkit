"""Simulated review panels with known dependence, for tests and the eval.

Judges vote on candidate links, some right (truth 1) and some wrong (truth 0), plus planted
decoys (wrong, marked). Three kinds of judge:

    independent   approves a right link with prob `sens`, rejects a wrong one with prob `spec`
    family        agents that share training data: on each item the family is "fooled" with
                  probability `rho` and then every member gives the same wrong answer with
                  probability `follow`; otherwise each votes on its own
    stamp         an analyst who, with probability `p`, approves or rejects exactly as the agent
                  they review did, and otherwise checks for themselves

`decoy_hardness` scales how often families are fooled on decoys (1 = decoys are as tricky as
real wrong links; < 1 = easier, as with random decoys), which is the assumption decoy tests rest on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl


@dataclass
class SimPanel:
    votes: pl.DataFrame
    truth: dict                    # item_id -> 0/1
    dependent: set                 # frozenset({judge_a, judge_b}) pairs that are dependent
    blocks: list                   # judge groups whose errors are shared (families, agent + stampers)
    kinds: dict                    # judge -> "independent" | "family" | "stamp"
    copies: dict = field(default_factory=dict)  # stamper -> judge it follows


def _acc(rng, lo, hi):
    return float(rng.uniform(lo, hi)), float(rng.uniform(lo, hi))


def simulate(spec: list[dict], *, n_items: int = 300, wrong_rate: float = 0.3, n_decoys: int = 40,
             acc=(0.7, 0.85), decoy_hardness: float = 1.0, coverage: float = 1.0, seed: int = 0) -> SimPanel:
    """spec: list of judge groups, e.g.
        [{"kind": "independent", "n": 3},
         {"kind": "family", "n": 3, "rho": 0.3},
         {"kind": "stamp", "follows": "family0_1", "p": 0.85}]
    Judges are named independent<k>, family<g>_<k>, stamp<k>. `acc` is the range each judge's
    sensitivity and specificity are drawn from. `coverage` is the share of items each judge votes on."""
    rng = np.random.default_rng(seed)
    n = n_items + n_decoys
    y = (rng.random(n) >= wrong_rate).astype(np.int8)
    is_decoy = np.zeros(n, bool)
    is_decoy[n_items:] = True
    y[is_decoy] = 0
    votes: dict[str, np.ndarray] = {}
    kinds, blocks, dependent, copies = {}, [], set(), {}

    def own(sens, spec_):
        return np.where(y == 1, rng.random(n) < sens, rng.random(n) >= spec_).astype(np.int8)

    ni = nf = ns = 0
    for g in spec:
        k = g["kind"]
        if k == "independent":
            for _ in range(g.get("n", 1)):
                name = f"independent{ni}"
                ni += 1
                votes[name] = own(*_acc(rng, *g.get("acc", acc)))
                kinds[name] = k
        elif k == "family":
            names = [f"family{nf}_{i}" for i in range(g.get("n", 3))]
            rho = g.get("rho", 0.3)
            fooled = rng.random(n) < np.where(is_decoy, rho * decoy_hardness, rho)
            for name in names:
                v = own(*_acc(rng, *g.get("acc", acc)))
                follow = fooled & (rng.random(n) < g.get("follow", 0.9))
                votes[name] = np.where(follow, 1 - y, v).astype(np.int8)
                kinds[name] = k
            blocks.append(names)
            dependent |= {frozenset(p) for p in _combos(names)}
            nf += 1
        elif k == "stamp":
            src = g["follows"]
            if src not in votes:
                raise ValueError(f"stamp follows {src!r}, which is not defined earlier in spec")
            name = f"stamp{ns}"
            ns += 1
            v = own(*_acc(rng, *g.get("acc", acc)))
            copy = rng.random(n) < g.get("p", 0.85)
            votes[name] = np.where(copy, votes[src], v).astype(np.int8)
            kinds[name] = k
            copies[name] = src
            # a stamper depends on whoever they copy and on everyone that judge depends on
            grp = next((b for b in blocks if src in b), None)
            if grp is None:
                grp = [src]
                blocks.append(grp)
            for other in grp:
                dependent.add(frozenset((name, other)))
            grp.append(name)
        else:
            raise ValueError(f"unknown judge kind {k!r}")
    items = [f"link{i:04d}" if i < n_items else f"decoy{i - n_items:03d}" for i in range(n)]
    rows = []
    for name, v in votes.items():
        seen = rng.random(n) < coverage
        for i in np.nonzero(seen)[0]:
            rows.append((items[i], name, int(v[i]), bool(is_decoy[i])))
    df = pl.DataFrame(rows, schema=["item_id", "judge_id", "vote", "is_decoy"], orient="row")
    return SimPanel(votes=df, truth=dict(zip(items, y.tolist())), dependent=dependent, blocks=blocks,
                    kinds=kinds, copies=copies)


def _combos(names):
    return [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]


SCENARIOS = {
    "independent": [{"kind": "independent", "n": 7}],
    "family_minority": [{"kind": "family", "n": 3, "rho": 0.3}, {"kind": "independent", "n": 4}],
    "family_majority": [{"kind": "family", "n": 5, "rho": 0.3}, {"kind": "independent", "n": 3}],
    "rubber_stamps": [{"kind": "independent", "n": 4},
                      {"kind": "stamp", "follows": "independent0", "p": 0.85},
                      {"kind": "stamp", "follows": "independent0", "p": 0.85},
                      {"kind": "stamp", "follows": "independent1", "p": 0.85}],
    "mixed": [{"kind": "family", "n": 3, "rho": 0.3}, {"kind": "independent", "n": 3},
              {"kind": "stamp", "follows": "family0_0", "p": 0.85},
              {"kind": "stamp", "follows": "independent0", "p": 0.85}],
}
