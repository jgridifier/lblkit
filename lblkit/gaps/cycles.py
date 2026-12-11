"""Cycle consistency across mappings.

- round_trip(ab, ba): links A->B that the reverse mapping B->A does not return.
- triangle(ab, bc, ac): direct links A->C that no A->B->C path supports, and A->B->C paths
  the direct mapping misses.
- spectral_sync(...): permutation synchronisation for one-to-one maps among >= 3 corpora
  (Pachauri et al. 2013); the sketch earlier showed it fixes most noisy maps with 8+ corpora.

Mappings are lists of (source_id, target_id) pairs; scores are handled by the caller.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np


def _adj(pairs: Iterable[tuple[str, str]]) -> dict[str, set[str]]:
    d: dict[str, set[str]] = defaultdict(set)
    for a, b in pairs:
        d[a].add(b)
    return d


def round_trip(ab: Iterable[tuple[str, str]], ba: Iterable[tuple[str, str]]) -> list[dict]:
    """Links in ab with no reverse link in ba (only for items that ba maps at all)."""
    back = _adj((b, a) for b, a in ba)  # back[b] = {a}
    out = []
    for a, b in ab:
        if b in back and a not in back[b]:
            out.append({"source": a, "target": b, "reverse_targets": sorted(back[b])})
    return out


def triangle(
    ab: Iterable[tuple[str, str]],
    bc: Iterable[tuple[str, str]],
    ac: Iterable[tuple[str, str]],
) -> dict[str, list[dict]]:
    """Compare direct A->C links with A->B->C compositions.

    unsupported: direct (a, c) with no path a->b->c although a has A->B links and c has
                 incoming B->C links (so the absence is informative).
    missing:     composed (a, c) with no direct link (source_has_direct_links says whether a
                 has any direct link; if not, a is uncovered in the direct mapping).
    Each item carries the number of supporting paths (for missing) or the B-items a maps to.
    """
    AB, BC = _adj(ab), _adj(bc)
    ac = list(ac)
    AC = _adj(ac)
    c_has_in = {c for cs in BC.values() for c in cs}
    paths: dict[tuple[str, str], list[str]] = defaultdict(list)
    for a, bs in AB.items():
        for b in bs:
            for c in BC.get(b, ()):
                paths[(a, c)].append(b)
    unsupported, missing = [], []
    for a, c in ac:
        if a in AB and c in c_has_in and (a, c) not in paths:
            unsupported.append({"source": a, "target": c, "via_candidates": sorted(AB[a])})
    for (a, c), via in paths.items():
        if c not in AC.get(a, ()):
            missing.append({"source": a, "target": c, "paths": len(via), "via": sorted(via), "source_has_direct_links": a in AC})
    return {"unsupported": unsupported, "missing": missing}


def spectral_sync(perms: dict[tuple[int, int], np.ndarray], m: int, n: int):
    """Permutation synchronisation.

    perms[(i, j)] is an n x n 0/1 matrix mapping corpus i items (columns) to corpus j items
    (rows). Returns (synced, flags): synced[(i, j)] the cycle-consistent permutation and
    flags[(i, j)] a bool array over corpus-i items whose given map disagrees with it.
    """
    W = np.eye(m * n)
    for (i, j), P in perms.items():
        W[j * n : (j + 1) * n, i * n : (i + 1) * n] = P
        W[i * n : (i + 1) * n, j * n : (j + 1) * n] = P.T
    _, vecs = np.linalg.eigh(W)
    U = vecs[:, -n:] * np.sqrt(m)
    synced, flags = {}, {}
    for (i, j), P in perms.items():
        S = U[j * n : (j + 1) * n] @ U[i * n : (i + 1) * n].T
        T = _greedy_assignment(S)
        synced[(i, j)] = T
        flags[(i, j)] = (P * T).sum(axis=0) == 0
    return synced, flags


def _greedy_assignment(S: np.ndarray) -> np.ndarray:
    """Assignment by greedy max with scipy's Hungarian solver when available."""
    n = S.shape[0]
    T = np.zeros_like(S)
    try:
        from scipy.optimize import linear_sum_assignment

        r, c = linear_sum_assignment(-S)
        T[r, c] = 1
        return T
    except ImportError:
        pass
    used_r, used_c = set(), set()
    for flat in np.argsort(-S, axis=None):
        r, c = divmod(int(flat), n)
        if r in used_r or c in used_c:
            continue
        T[r, c] = 1
        used_r.add(r)
        used_c.add(c)
        if len(used_r) == n:
            break
    return T
