"""Mapping-context support for a link: does the rest of the mapping agree with it?

Text similarity alone cannot catch a *look-alike* wrong link (a target swapped for one that
reads like the source but is the wrong provision): the swap is, by construction, at least as
similar as the real target. The mapping itself carries evidence the text does not. When a
regulation pair is mapped element by element, a source clause's targets come in blocks that
other source clauses also link to. A link whose target no one else links together with the
source's other targets is out of place, however similar it reads.

    colink_support    for link (s, t): mean Jaccard overlap between the sources that link t
                      and the sources that link each of s's other targets (s itself left out).
                      NaN when s has no other target (nothing to compare with).
    ppr_support       personalised PageRank from s on the bipartite link graph with the edge
                      (s, t) removed: the share of s's unlinked targets that t out-scores.
                      Reaches two hops, so it degrades more gently when the mapping is sparse.
    redundancy        share of links whose source has another target AND whose target has
                      another source. Near 0 for one-to-one mappings (context says nothing),
                      near 1 for element-level many-to-many mappings.
    context_weak      weak-link score with context, (1 - lam) * weak + lam * (w_text * weak +
                      (1 - w_text) * (1 - support)), lam = redundancy. With no redundancy it is
                      the text-only score; with full redundancy context carries 70% of it.

Nothing here reads labels or the text: inputs are (source_id, target_id) pairs.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np

W_TEXT = 0.3  # share of the text-only weak score kept when context is fully informative (fit on a dev half, see eval/suite/lookalike.py)


def _index(pairs: Sequence[tuple[str, str]]):
    M: dict[str, set[str]] = defaultdict(set)
    R: dict[str, set[str]] = defaultdict(set)
    for s, t in pairs:
        M[s].add(t)
        R[t].add(s)
    return M, R


def redundancy(pairs: Iterable[tuple[str, str]]) -> float:
    pairs = list(dict.fromkeys(pairs))
    if not pairs:
        return 0.0
    M, R = _index(pairs)
    return float(np.mean([len(M[s]) > 1 and len(R[t]) > 1 for s, t in pairs]))


def colink_support(pairs: Iterable[tuple[str, str]]) -> tuple[np.ndarray, list[dict]]:
    """Per link: mean Jaccard of co-linking sources with the source's other targets (NaN if
    the source has no other target), plus an explanation dict (siblings, sharing sources)."""
    pairs = list(pairs)
    M, R = _index(dict.fromkeys(pairs))
    out, why = [], []
    for s, t in pairs:
        sib = sorted(M[s] - {t})
        if not sib:
            out.append(np.nan)
            why.append({"siblings": 0, "shared_with": []})
            continue
        rt = R[t] - {s}
        js, shared = [], set()
        for x in sib:
            rx = R[x] - {s}
            u = rt | rx
            js.append(len(rt & rx) / len(u) if u else 0.0)
            shared |= rt & rx
        out.append(float(np.mean(js)))
        why.append({"siblings": len(sib), "shared_with": sorted(shared)})
    return np.array(out, dtype=float), why


def ppr_support(pairs: Iterable[tuple[str, str]], alpha: float = 0.5, iters: int = 30) -> np.ndarray:
    """Per link: share of the source's unlinked targets that t out-scores under a random walk
    with restart from s on the link graph without the edge (s, t). 0.5 = no information."""
    pairs = list(pairs)
    uniq = list(dict.fromkeys(pairs))
    sids = sorted({s for s, _ in uniq})
    tids = sorted({t for _, t in uniq})
    si = {c: i for i, c in enumerate(sids)}
    ti = {c: j for j, c in enumerate(tids)}
    A = np.zeros((len(sids), len(tids)))
    for s, t in uniq:
        A[si[s], ti[t]] = 1.0
    out = []
    for s, t in pairs:
        i, j = si[s], ti[t]
        B = A.copy()
        B[i, j] = 0.0
        ds, dt = B.sum(1, keepdims=True), B.sum(0, keepdims=True)
        Ps = np.divide(B, ds, out=np.zeros_like(B), where=ds > 0)
        Pt = np.divide(B, dt, out=np.zeros_like(B), where=dt > 0).T
        e = np.zeros(len(sids))
        e[i] = 1.0
        xs, acc = e.copy(), np.zeros(len(tids))
        for _ in range(iters):
            xt = xs @ Ps
            acc += xt
            xs = (1 - alpha) * (xt @ Pt) + alpha * e
        others = np.flatnonzero(B[i] == 0)
        others = others[others != j]
        if others.size == 0 or acc.sum() == 0:
            out.append(0.5)
            continue
        o = acc[others]
        out.append(float(np.mean(acc[j] > o) + 0.5 * np.mean(acc[j] == o)))
    return np.array(out, dtype=float)


def context_weak(weak: np.ndarray, support: np.ndarray, lam: float, w_text: float = W_TEXT) -> np.ndarray:
    """Blend the text-only weak score with mapping context. NaN support (no sibling target)
    counts as no support: a lone link in a redundant mapping is itself unusual."""
    weak = np.asarray(weak, dtype=float)
    sup = np.nan_to_num(np.asarray(support, dtype=float), nan=0.0)
    return (1 - lam) * weak + lam * (w_text * weak + (1 - w_text) * (1 - sup))
