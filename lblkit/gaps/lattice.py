"""Set-based checks: FCA closure (combination gaps), neighbourhood rough sets
(inconsistent coverage) and the JSM method with dead-end tests (gap patterns).

All functions take plain Python sets/lists and return plain data, so the whole file can
become the lbl-lattice Rust crate.
"""

from __future__ import annotations

from itertools import combinations
from typing import Iterable, Sequence

import numpy as np


# ----------------------------------------------------------------------------- FCA closure


def extent(X: frozenset[str], contexts: Sequence[frozenset[str]]) -> list[int]:
    """Objects (target clauses) whose attribute sets contain every attribute in X."""
    return [i for i, c in enumerate(contexts) if X <= c]


def _kernel_maximal_covered(X: Sequence[str], contexts: Sequence[frozenset[str]], max_k: int = 8):
    """Largest subsets of X that some single context contains (the 'closed' covered parts).

    Returns (maximal_subsets, witness_index_per_subset). Exhaustive over subsets of X,
    so X is capped at max_k attributes (2^8 = 256 checks per clause).
    """
    X = list(X)[:max_k]
    # the maximal covered subsets are exactly the maximal sets among {X ∩ c}
    inter: dict[frozenset[str], int] = {}
    Xs = frozenset(X)
    for i, c in enumerate(contexts):
        s = Xs & c
        if s and s not in inter:
            inter[s] = i
    sets = sorted(inter, key=len, reverse=True)
    maximal: list[frozenset[str]] = []
    for s in sets:
        if not any(s < m for m in maximal):
            maximal.append(s)
    return maximal, [inter[m] for m in maximal]


def combination_gap(
    X: Iterable[str], contexts: Sequence[frozenset[str]], max_k: int = 8, min_fraction: float = 0.0,
    min_size: int = 2,
) -> dict | None:
    """FCA check for one source clause.

    A combination gap: every element of X occurs in some target clause, but no single target
    clause holds all of them (the extent of X is empty although every attribute's extent is
    not). Returns None when X is covered as a whole or some element is missing entirely.

    min_fraction: only report when some target clause already holds at least this share of X
    together. Then the finding reads "the target has A, B, C together but never with D",
    which is the useful case; a clause whose elements are only scattered one by one is
    a coverage problem, not a combination one.
    """
    X = frozenset(list(X)[:max_k])
    if len(X) < max(2, min_size):
        return None
    if any(X <= c for c in contexts):
        return None
    missing = [a for a in X if not any(a in c for c in contexts)]
    if missing:
        return None
    maximal, witnesses = _kernel_maximal_covered(sorted(X), contexts, max_k)
    best = max(len(m) for m in maximal) if maximal else 0
    if best / len(X) < min_fraction:
        return None
    return {
        "attributes": sorted(X),
        "largest_covered": [sorted(m) for m in maximal[:3]],
        "witnesses": witnesses[:3],
        "covered_fraction": best / len(X),
    }


# ----------------------------------------------------------------------------- neighbourhood rough sets


def rough_neighbourhoods(
    S: np.ndarray, covered: np.ndarray, delta: float = 0.5, min_size: int = 2
) -> list[dict]:
    """Neighbourhood rough sets over source clauses (Hu et al. 2008 style).

    S: source x source similarity matrix. covered: bool per source.
    For each source i, its delta-neighbourhood N(i) = {j != i : S[i, j] >= delta}.
    i is in the lower approximation of 'covered' if N(i) ∪ {i} is all covered, of 'uncovered'
    if all uncovered; otherwise it is in the boundary region. We return the boundary items
    where an uncovered i has mostly covered neighbours: look-alike clauses handled
    differently, usually a missing link rather than a real gap.
    """
    out = []
    n = S.shape[0]
    for i in range(n):
        nb = [j for j in np.where(S[i] >= delta)[0] if j != i]
        if len(nb) < min_size - 1 or not nb:
            continue
        frac = float(np.mean(covered[nb]))
        if not covered[i] and frac >= 0.5:
            out.append({"index": i, "neighbours": [int(j) for j in nb], "neighbour_covered_fraction": frac})
    return out


# ----------------------------------------------------------------------------- JSM method + dead-end tests


def jsm_hypotheses(
    positives: Sequence[frozenset[str]],
    negatives: Sequence[frozenset[str]],
    min_support: int = 2,
    max_hypotheses: int = 50,
) -> list[dict]:
    """JSM induction (Finn): candidate causes of the 'positive' property.

    A hypothesis is a non-empty intersection of >= min_support positive examples (closed:
    it is the full intersection of the positives that contain it) that is not contained in
    any negative example (the ban on counterexamples). Each hypothesis is reduced to its
    dead-end tests (Zhuravlev / Yablonsky test theory): minimal subsets that still have no
    counterexample.
    """
    pos = [p for p in positives if p]
    neg = list(negatives)
    if len(pos) < min_support:
        return []
    cands: dict[frozenset[str], None] = {}
    for a, b in combinations(range(len(pos)), 2):
        h = pos[a] & pos[b]
        if h:
            cands[h] = None
    # closure: replace each candidate by the intersection of all positives containing it
    closed: dict[frozenset[str], list[int]] = {}
    for h in cands:
        support = [i for i, p in enumerate(pos) if h <= p]
        if len(support) < min_support:
            continue
        c = frozenset.intersection(*(pos[i] for i in support))
        closed.setdefault(c, support)
    hyps = []
    for h, support in closed.items():
        counter = [j for j, nset in enumerate(neg) if h <= nset]
        if counter:
            continue
        hyps.append({"attributes": sorted(h), "support": support, "tests": dead_end_tests(h, neg)})
    hyps.sort(key=lambda d: (-len(d["support"]), len(d["attributes"]), d["attributes"]))
    # drop hypotheses whose support is a subset of a stronger one's with a superset test
    kept: list[dict] = []
    for d in hyps:
        if any(set(d["support"]) <= set(k["support"]) and any(set(t) <= set(d["attributes"]) for t in k["tests"]) for k in kept):
            continue
        kept.append(d)
        if len(kept) >= max_hypotheses:
            break
    return kept


def dead_end_tests(h: frozenset[str], negatives: Sequence[frozenset[str]], max_size: int = 3) -> list[list[str]]:
    """Minimal subsets T of h (|T| <= max_size) contained in no negative example."""
    items = sorted(h)
    found: list[frozenset[str]] = []
    for k in range(1, min(max_size, len(items)) + 1):
        for T in combinations(items, k):
            Ts = frozenset(T)
            if any(f <= Ts for f in found):
                continue
            if not any(Ts <= n for n in negatives):
                found.append(Ts)
        if found and k >= 1 and len(found) >= 3:
            break
    return [sorted(t) for t in found[:5]]
