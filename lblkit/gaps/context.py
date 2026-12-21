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
    order_gap         per link: how far, in target positions, the target sits from the nearest
                      target of the neighbouring source clauses (and of the source's own other
                      targets), on a log scale from 0 (next door) to 1 (the far end of the
                      document). Rulebooks are mostly mapped in reading order, so a link that
                      jumps out of the run is suspect even in a one-to-one mapping, where
                      co-links say nothing. The monotone-alignment idea behind Gale-Church
                      sentence alignment and dynamic time warping, used as evidence.
    order_coherence   mu: share of links with order_gap < ORDER_NEAR, corrected for chance the
                      way Cohen's kappa is: (observed - shuffled) / (1 - shuffled), where
                      "shuffled" is the same share after the targets are shuffled among the
                      links. Near 1 when the mapping runs in reading order, 0 when it is no
                      more ordered than chance (a short target list makes every target look
                      near); the order evidence is weighted by mu, so it switches itself off
                      where it says nothing.
    with_order        (1 - W_ORDER * mu) * weak + W_ORDER * mu * order_gap.

Nothing here reads labels or the text: inputs are (source_id, target_id) pairs and positions.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np

W_ORDER = 0.4     # weight of the order evidence at full order coherence (chosen on the dev split, see docs/content/techniques/explain.md)
ORDER_WINDOW = 3  # neighbouring source clauses looked at on each side
ORDER_NEAR = 0.25  # an order_gap below this counts as "in the run" for order_coherence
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


def colink_support(pairs: Iterable[tuple[str, str]], explain: bool = False) -> tuple[np.ndarray, list[dict]]:
    """Per link: mean Jaccard of co-linking sources with the source's other targets (NaN if
    the source has no other target). With ``explain=True`` also an explanation dict per link
    (siblings, sharing sources); otherwise the list is empty.

    For link (s, t) and a sibling x (another target of s), both t and x are linked by s, so the
    sources they share once s is left out number |R(t) & R(x)| - 1 and the Jaccard is that over
    (deg t - 1) + (deg x - 1) - shared. The overlaps are column dot products of the 0/1 link
    matrix, taken only for (t, x) pairs that occur, in chunks."""
    pairs = list(pairs)
    uniq = list(dict.fromkeys(pairs))
    M, R = _index(uniq)
    out = _colink_fast(pairs, uniq, M)
    if not explain:
        return out, []
    why = []
    for s, t in pairs:
        sib = sorted(M[s] - {t})
        shared: set[str] = set()
        rt = R[t] - {s}
        for x in sib:
            shared |= rt & (R[x] - {s})
        why.append({"siblings": len(sib), "shared_with": sorted(shared)})
    return out, why


def _colink_fast(pairs, uniq, M, chunk: int = 50_000) -> np.ndarray:
    srcs = list(dict.fromkeys(s for s, _ in uniq))
    tgts = list(dict.fromkeys(t for _, t in uniq))
    si = {s: i for i, s in enumerate(srcs)}
    tj = {t: j for j, t in enumerate(tgts)}
    At = np.zeros((len(tgts), len(srcs)), dtype=np.float32)  # target x source, 0/1
    for s, t in uniq:
        At[tj[t], si[s]] = 1.0
    deg = At.sum(1)
    sib_j = {s: np.array(sorted(tj[x] for x in ts), dtype=np.int64) for s, ts in M.items()}
    L, T, X = [], [], []
    for k, (s, t) in enumerate(pairs):
        xs = sib_j[s]
        xs = xs[xs != tj[t]]
        if xs.size:
            L.append(np.full(xs.size, k))
            T.append(np.full(xs.size, tj[t]))
            X.append(xs)
    out = np.full(len(pairs), np.nan)
    if not L:
        return out
    Lk, Tk, Xk = np.concatenate(L), np.concatenate(T), np.concatenate(X)
    jac = np.empty(Lk.size)
    for a in range(0, Lk.size, chunk):
        t_, x_ = Tk[a:a + chunk], Xk[a:a + chunk]
        inter = np.einsum("ij,ij->i", At[t_], At[x_]).astype(np.float64) - 1.0
        union = (deg[t_] - 1.0) + (deg[x_] - 1.0) - inter
        jac[a:a + chunk] = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    cnt = np.bincount(Lk, minlength=len(pairs))
    tot = np.bincount(Lk, weights=jac, minlength=len(pairs))
    has = cnt > 0
    out[has] = tot[has] / cnt[has]
    return out


def ppr_support(pairs: Iterable[tuple[str, str]], alpha: float = 0.5, iters: int = 30,
                which: Iterable[int] | None = None, batch: int = 1024) -> np.ndarray:
    """Per link: share of the source's unlinked targets that t out-scores under a random walk
    with restart from s on the link graph without the edge (s, t). 0.5 = no information.
    `which`: only these link positions (the rest of the mapping is still the graph).

    Removing one edge changes one row of each transition matrix, so every link's walk is the
    full graph's walk plus two rank-one corrections per step; links are walked together in
    batches as matrix products (same result as one walk per link, to 1e-12; tested against it)."""
    pairs = list(pairs)
    sel = list(range(len(pairs))) if which is None else list(which)
    uniq = list(dict.fromkeys(pairs))
    sids = sorted({s for s, _ in uniq})
    tids = sorted({t for _, t in uniq})
    si = {c: i for i, c in enumerate(sids)}
    ti = {c: j for j, c in enumerate(tids)}
    A = np.zeros((len(sids), len(tids)))
    for s, t in uniq:
        A[si[s], ti[t]] = 1.0
    if not sel:
        return np.array([], dtype=float)
    ds, dt = A.sum(1), A.sum(0)
    PsA = np.divide(A, ds[:, None], out=np.zeros_like(A), where=ds[:, None] > 0)       # S x T
    PtA = np.divide(A, dt[None, :], out=np.zeros_like(A), where=dt[None, :] > 0).T     # T x S
    I = np.array([si[pairs[k][0]] for k in sel])
    J = np.array([ti[pairs[k][1]] for k in sel])
    out = np.empty(len(sel))
    tol = 1e-12
    for lo in range(0, len(sel), batch):
        i, j = I[lo:lo + batch], J[lo:lo + batch]
        n = len(i)
        r = np.arange(n)
        # row i of Ps without (i, j), and row j of Pt without (i, j), minus the full-graph rows
        rs = A[i].copy()
        rs[r, j] = 0.0
        d1 = ds[i] - 1.0
        rs = np.divide(rs, d1[:, None], out=np.zeros_like(rs), where=d1[:, None] > 0) - PsA[i]
        rt = A[:, j].T.copy()
        rt[r, i] = 0.0
        d2 = dt[j] - 1.0
        rt = np.divide(rt, d2[:, None], out=np.zeros_like(rt), where=d2[:, None] > 0) - PtA[j]
        E = np.zeros((n, len(sids)))
        E[r, i] = 1.0
        xs, acc = E.copy(), np.zeros((n, len(tids)))
        for _ in range(iters):
            xt = xs @ PsA + xs[r, i][:, None] * rs
            acc += xt
            xs = (1 - alpha) * (xt @ PtA + xt[r, j][:, None] * rt) + alpha * E
        others = A[i] == 0  # targets s does not link (j is linked, so it is not among them)
        aj = acc[r, j][:, None]
        gt = ((aj - acc) > tol) & others
        eq = (np.abs(aj - acc) <= tol) & others
        cnt = others.sum(1)
        tot = acc.sum(1)
        val = np.divide(gt.sum(1) + 0.5 * eq.sum(1), cnt, out=np.full(n, 0.5), where=cnt > 0)
        out[lo:lo + n] = np.where((cnt == 0) | (tot <= tol), 0.5, val)
    return out


def context_weak(weak: np.ndarray, support: np.ndarray, lam: float, w_text: float = W_TEXT) -> np.ndarray:
    """Blend the text-only weak score with mapping context. NaN support (no sibling target)
    counts as no support: a lone link in a redundant mapping is itself unusual."""
    weak = np.asarray(weak, dtype=float)
    sup = np.nan_to_num(np.asarray(support, dtype=float), nan=0.0)
    return (1 - lam) * weak + lam * (w_text * weak + (1 - w_text) * (1 - sup))


def order_gap(pairs: Sequence[tuple[str, str]], src_pos: dict[str, int], tgt_pos: dict[str, int],
              window: int = ORDER_WINDOW) -> np.ndarray:
    """Per link (s, t): log(1 + d) / log(1 + n_targets), d = distance in target positions from t
    to the nearest target of the `window` source clauses on each side of s (by position) or of
    s's own other targets. 0.5 when there is nothing to compare with."""
    pairs = list(pairs)
    nt = max(2, len(tgt_pos))
    by_s: dict[int, list[int]] = defaultdict(list)
    for s, t in dict.fromkeys(pairs):
        by_s[src_pos[s]].append(tgt_pos[t])
    keys = np.array(sorted(by_s))
    scale = np.log1p(nt)
    out = []
    for s, t in pairs:
        i, j = src_pos[s], tgt_pos[t]
        k = int(np.searchsorted(keys, i))
        cand = [c for x in keys[max(0, k - window): k + window + 1] if x != i for c in by_s[int(x)]]
        cand += [c for c in by_s[i] if c != j]
        out.append(float(np.log1p(min(abs(j - c) for c in cand)) / scale) if cand else 0.5)
    return np.array(out, dtype=float)


def order_coherence(gaps: np.ndarray, near: float = ORDER_NEAR, *, pairs=None, src_pos=None, tgt_pos=None,
                    shuffles: int = 3, seed: int = 0) -> float:
    """Share of links with order_gap < near; with `pairs` and positions, chance-corrected against
    the same mapping with its targets shuffled among the links (kappa-style, floored at 0)."""
    gaps = np.asarray(gaps, dtype=float)
    if not gaps.size:
        return 0.0
    obs = float(np.mean(gaps < near))
    if pairs is None:
        return obs
    pairs = list(pairs)
    rng = np.random.default_rng(seed)
    tg = [t for _, t in pairs]
    exp = []
    for _ in range(shuffles):
        perm = rng.permutation(len(tg))
        sh = [(s, tg[k]) for (s, _), k in zip(pairs, perm)]
        exp.append(float(np.mean(order_gap(sh, src_pos, tgt_pos) < near)))
    e = float(np.mean(exp))
    return float(max(0.0, (obs - e) / (1.0 - e))) if e < 1 else 0.0


def with_order(weak: np.ndarray, gaps: np.ndarray, mu: float, w: float = W_ORDER) -> np.ndarray:
    """Blend a weak-link score with the order evidence, weighted by the mapping's order coherence."""
    return (1 - w * mu) * np.asarray(weak, dtype=float) + w * mu * np.asarray(gaps, dtype=float)


COHORT_K = 3  # a source's fit to a target's cohort: mean similarity to its k closest members


def source_cohort(pairs: Sequence[tuple[str, str]], SS: np.ndarray, src_pos: dict,
                  which: Sequence[int] | None = None, k: int = COHORT_K) -> np.ndarray:
    """Per link (s, t): the share of the mapping's other targets whose cohort (the other sources
    linked to them) s resembles more than it resembles t's cohort, s left out everywhere.

    0 = s reads most like the clauses already filed under t; near 1 = it reads like the clauses
    filed under other targets. 0.5 (no information) when t has no other source. This is the
    error the text and the co-links both miss when a target is a category that many sources
    share: a clause filed under the wrong category does not read like that category's other
    clauses, however much it reads like the category's own wording. Leave-one-out k-nearest-
    neighbour consistency, as in prototype and nearest-neighbour class checks.

    ``which`` limits the computation to those links (the rest are 0.5)."""
    pairs = list(pairs)
    idx = range(len(pairs)) if which is None else which
    out = np.full(len(pairs), 0.5)
    if not pairs:
        return out
    tg = {}
    for s_, t_ in dict.fromkeys(pairs):
        if s_ in src_pos:
            tg.setdefault(t_, []).append(src_pos[s_])
    tnames = list(tg)
    col_t = np.concatenate([np.full(len(tg[t]), j) for j, t in enumerate(tnames)])
    col_s = np.concatenate([np.asarray(tg[t]) for t in tnames])
    tpos = {t: j for j, t in enumerate(tnames)}
    fits: dict[int, np.ndarray] = {}
    for n in idx:
        s_, t_ = pairs[n]
        if s_ not in src_pos or t_ not in tpos:
            continue
        i = src_pos[s_]
        if i not in fits:
            keep = col_s != i
            v, g = SS[i, col_s[keep]].astype(float), col_t[keep]
            order = np.lexsort((-v, g))
            v, g = v[order], g[order]
            start = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
            rank = np.arange(len(g)) - np.repeat(start, np.diff(np.r_[start, len(g)]))
            top = rank < k
            f = np.full(len(tnames), np.nan)
            sums = np.bincount(g[top], weights=v[top], minlength=len(tnames))
            cnt = np.bincount(g[top], minlength=len(tnames))
            f[cnt > 0] = sums[cnt > 0] / cnt[cnt > 0]
            fits[i] = f
        f = fits[i]
        own = f[tpos[t_]]
        if np.isnan(own):
            continue
        others = np.delete(f, tpos[t_])
        others = others[~np.isnan(others)]
        if others.size:
            out[n] = float((others > own).mean())
    return out

