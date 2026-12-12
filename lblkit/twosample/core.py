"""Numerics for kernel two-sample tests: embeddings, Gaussian kernels, MMD with a permutation
null, the witness function, the ME test, strata and (weighted) Benjamini-Hochberg.

Everything here is plain NumPy on arrays. The hot loops are the `_kernel_*` functions (pure,
no Python objects) so they can move to Rust later without changing the API.

References
  Gretton, Borgwardt, Rasch, Schoelkopf, Smola (2012). A Kernel Two-Sample Test. JMLR 13.
  Jitkrittum, Szabo, Chwialkowski, Gretton (2016). Interpretable Distribution Features with
      Maximum Testing Power. NeurIPS 29.
  Genovese, Roeder, Wasserman (2006). False discovery control with p-value weighting. Biometrika 93.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from ..gaps.text import Vectorizer, _kernel_l2_normalize

# ============================================================================= embeddings


def embed_texts(texts: list[str], kind: str = "tfidf", dim: int = 64, seed: int = 0) -> np.ndarray:
    """One unit-length vector per text.

    kind="tfidf"  TF-IDF over words and word pairs (lblkit's default vectoriser), fitted on all texts.
                  The default: on the dev benchmarks it localised gaps at least as well as LSA.
    kind="lsa"    the same TF-IDF reduced to `dim` dimensions by a truncated SVD (latent semantic
                  analysis): clauses that use related words land near each other even when they
                  share few exact words.
    Bring your own encoder by passing embeddings to `compare(..., embeddings=(Za, Zb))` instead.
    """
    vec = Vectorizer().fit(texts)
    X = vec.transform(texts).astype(np.float64)
    if kind == "tfidf":
        return X
    if kind != "lsa":
        raise ValueError(f"unknown embedding kind {kind!r}; use 'lsa' or 'tfidf'")
    k = int(max(2, min(dim, X.shape[0] - 1, X.shape[1])))
    Z = _kernel_truncated_svd(X, k, seed)
    return _kernel_l2_normalize(Z).astype(np.float64)


def _kernel_truncated_svd(X: np.ndarray, k: int, seed: int = 0, oversample: int = 10, iters: int = 4) -> np.ndarray:
    """Randomised SVD (Halko, Martinsson, Tropp 2011): rows of X projected on the top-k right
    singular vectors, scaled by the singular values (U * s)."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    q = min(k + oversample, min(n, d))
    Y = X @ rng.standard_normal((d, q))
    for _ in range(iters):
        Y, _ = np.linalg.qr(Y)
        Y = X @ (X.T @ Y)
    Q, _ = np.linalg.qr(Y)
    B = Q.T @ X
    Ub, s, _ = np.linalg.svd(B, full_matrices=False)
    U = Q @ Ub
    return U[:, :k] * s[:k]


# ============================================================================= kernels


def _kernel_sqdist(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    xx = (X * X).sum(1)[:, None]
    yy = (Y * Y).sum(1)[None, :]
    return np.maximum(xx + yy - 2.0 * (X @ Y.T), 0.0)


def _kernel_gauss(X: np.ndarray, Y: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-_kernel_sqdist(X, Y) / (2.0 * sigma * sigma))


def median_bandwidth(Z: np.ndarray, max_n: int = 1500, seed: int = 0) -> float:
    """Median heuristic: the median distance between two different points of the pooled sample."""
    rng = np.random.default_rng(seed)
    if Z.shape[0] > max_n:
        Z = Z[rng.choice(Z.shape[0], max_n, replace=False)]
    D = _kernel_sqdist(Z, Z)
    v = np.sqrt(D[np.triu_indices(Z.shape[0], 1)])
    v = v[v > 0]
    return float(np.median(v)) if v.size else 1.0


# ============================================================================= MMD + permutations


def _kernel_weights(is_b: np.ndarray) -> np.ndarray:
    """Signed weights s with s'Ks = biased MMD^2 and Ks = witness (positive where B is denser)."""
    is_b = np.asarray(is_b, bool)
    m, n = is_b.sum(), (~is_b).sum()
    return np.where(is_b, 1.0 / max(m, 1), -1.0 / max(n, 1))


def mmd2(K: np.ndarray, is_b: np.ndarray) -> float:
    s = _kernel_weights(is_b)
    return float(s @ K @ s)


def _kernel_loo_witness(W: np.ndarray, L: np.ndarray, r: np.ndarray, kdiag: np.ndarray) -> np.ndarray:
    """Leave-one-out witness at every point, for a batch of labellings.

    W  (P, N)  K @ s for each labelling (s = +1/m on B, -1/n on A)
    L  (P, N)  True where the point is labelled B
    r  (N,)    row sums of K;  kdiag (N,) its diagonal
    Returns w_loo (P, N): mean kernel to the other B points minus mean kernel to the other A
    points, so a point's own kernel value k(t, t) does not pull the witness towards its own side.
    """
    m = L.sum(1, keepdims=True).astype(float)
    n = L.shape[1] - m
    sum_b = (W + r[None, :] / n) / (1.0 / m + 1.0 / n)
    sum_a = r[None, :] - sum_b
    wb = (sum_b - kdiag[None, :]) / np.maximum(m - 1, 1) - sum_a / n  # at B points
    wa = sum_b / m - (sum_a - kdiag[None, :]) / np.maximum(n - 1, 1)  # at A points
    return np.where(L, wb, wa)


def _kernel_perm_labels(is_b: np.ndarray, P: int, rng: np.random.Generator, blocks: np.ndarray | None = None) -> np.ndarray:
    """P random relabellings (P, N) keeping the number of B points; within each block if given."""
    N = is_b.size
    if blocks is None:
        keys = rng.random((P, N))
        order = np.argsort(keys, axis=1)
        L = np.zeros((P, N), bool)
        np.put_along_axis(L, order[:, : int(is_b.sum())], True, axis=1)
        return L
    L = np.zeros((P, N), bool)
    for b in np.unique(blocks):
        idx = np.flatnonzero(blocks == b)
        sub = _kernel_perm_labels(is_b[idx], P, rng)
        L[:, idx] = sub
    return L


@dataclass
class PermResult:
    stat: float
    null: np.ndarray  # (P,)
    p: float
    witness: np.ndarray  # (N,) leave-one-out witness of the observed labelling
    peak_null_a: np.ndarray  # (P,) max over A-labelled points of -witness
    peak_null_b: np.ndarray  # (P,) max over B-labelled points of witness
    block_stats: dict = field(default_factory=dict)  # stratum -> (observed, null array)
    seconds: float = 0.0


def permutation_test(K: np.ndarray, is_b: np.ndarray, permutations: int = 1000, seed: int = 0,
                     blocks: np.ndarray | None = None, strata: np.ndarray | None = None,
                     chunk: int = 256) -> PermResult:
    """MMD^2 with a permutation null, the leave-one-out witness, and the per-side peak nulls.

    blocks   if given, labels are permuted only within each block, and the statistic is the sum of
             the within-block MMD terms (only within-block Gram entries are touched).
    strata   if given (and blocks is None), also return each stratum's own term of the MMD
             (its block of the Gram matrix, global weights) with its permutation null.
    """
    import time

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    is_b = np.asarray(is_b, bool)
    N = is_b.size
    r = K.sum(1)
    kd = np.diag(K).copy()
    s0 = _kernel_weights(is_b)

    def stats_of(Lb: np.ndarray):
        S = np.where(Lb, 1.0 / is_b.sum(), -1.0 / (~is_b).sum())
        if blocks is not None:
            tot = np.zeros(Lb.shape[0])
            for b in np.unique(blocks):
                idx = np.flatnonzero(blocks == b)
                Sb = S[:, idx]
                tot += ((Sb @ K[np.ix_(idx, idx)]) * Sb).sum(1)
            return tot, None
        W = S @ K
        return (W * S).sum(1), W

    obs_stat, W0 = stats_of(is_b[None, :])
    if W0 is None:
        W0 = (s0 @ K)[None, :]
    wit = _kernel_loo_witness(W0, is_b[None, :], r, kd)[0]

    nulls, pa, pb = [], [], []
    bstats: dict = {}
    sidx = {}
    if strata is not None and blocks is None:
        for g in np.unique(strata):
            idx = np.flatnonzero(strata == g)
            sidx[g] = (idx, K[np.ix_(idx, idx)])
            bstats[g] = [float(s0[idx] @ sidx[g][1] @ s0[idx]), []]
    done = 0
    while done < permutations:
        p = min(chunk, permutations - done)
        Lb = _kernel_perm_labels(is_b, p, rng, blocks)
        st, W = stats_of(Lb)
        nulls.append(st)
        if W is not None:
            wl = _kernel_loo_witness(W, Lb, r, kd)
            pa.append(np.where(~Lb, -wl, -np.inf).max(1))
            pb.append(np.where(Lb, wl, -np.inf).max(1))
            if sidx:
                S = np.where(Lb, 1.0 / is_b.sum(), -1.0 / (~is_b).sum())
                for g, (idx, Kg) in sidx.items():
                    Sg = S[:, idx]
                    bstats[g][1].append(((Sg @ Kg) * Sg).sum(1))
        done += p
    null = np.concatenate(nulls)
    stat = float(obs_stat[0])
    pval = float((1 + (null >= stat - 1e-12).sum()) / (1 + null.size))
    bst = {g: (o, np.concatenate(v)) for g, (o, v) in bstats.items()}
    return PermResult(stat, null, pval, wit,
                      np.concatenate(pa) if pa else np.array([]), np.concatenate(pb) if pb else np.array([]),
                      bst, time.perf_counter() - t0)


# ============================================================================= ME test


def chi2_sf(x: float, k: int) -> float:
    """P(chi^2_k >= x) for integer k, without SciPy (regularised upper incomplete gamma)."""
    if x <= 0:
        return 1.0
    h = x / 2.0
    if k % 2 == 0:
        term, tot = 1.0, 1.0
        for i in range(1, k // 2):
            term *= h / i
            tot += term
        return float(min(1.0, math.exp(-h) * tot))
    tot = math.erfc(math.sqrt(h))
    for i in range((k - 1) // 2):
        a = i + 0.5
        tot += math.exp(a * math.log(h) - h - math.lgamma(a + 1))
    return float(min(1.0, tot))


def _kernel_me_stat(Fa: np.ndarray, Fb: np.ndarray, gamma: float = 1e-5) -> float:
    """Two-sample Hotelling statistic on features (rows = points, columns = test locations):
    d' (Ca/na + Cb/nb + gamma I)^-1 d, with d the difference of feature means. Under H0 it is
    approximately chi^2 with J degrees of freedom (J = number of locations)."""
    na, nb = Fa.shape[0], Fb.shape[0]
    d = Fa.mean(0) - Fb.mean(0)
    J = d.size
    Ca = np.cov(Fa, rowvar=False).reshape(J, J) if na > 1 else np.zeros((J, J))
    Cb = np.cov(Fb, rowvar=False).reshape(J, J) if nb > 1 else np.zeros((J, J))
    M = Ca / na + Cb / nb + gamma * np.eye(J)
    try:
        return float(d @ np.linalg.solve(M, d))
    except np.linalg.LinAlgError:
        return 0.0


def _kernel_me_greedy(Ka: np.ndarray, Kb: np.ndarray, J: int, gamma: float = 1e-5) -> tuple[list[int], float]:
    """Pick J test locations among the candidate columns, one at a time, each time the one that
    raises the Hotelling statistic most. Ka (na, C), Kb (nb, C): kernel of each point to each
    candidate location."""
    na, nb = Ka.shape[0], Kb.shape[0]
    chosen: list[int] = []
    best = 0.0
    ma, mb = Ka.mean(0), Kb.mean(0)
    Ac, Bc = Ka - ma, Kb - mb
    for _ in range(min(J, Ka.shape[1])):
        J0 = len(chosen)
        if J0 == 0:
            var = (Ac * Ac).sum(0) / max(na - 1, 1) / na + (Bc * Bc).sum(0) / max(nb - 1, 1) / nb + gamma
            lam = (ma - mb) ** 2 / var
        else:
            # Schur complement update: lam(V + c) = lam(V) + (d_c - g' M^-1 d_V)^2 / (m_cc - g' M^-1 g)
            Va, Vb = Ac[:, chosen], Bc[:, chosen]
            M = Va.T @ Va / max(na - 1, 1) / na + Vb.T @ Vb / max(nb - 1, 1) / nb + gamma * np.eye(J0)
            Minv = np.linalg.inv(M)
            dV = (ma - mb)[chosen]
            G = Va.T @ Ac / max(na - 1, 1) / na + Vb.T @ Bc / max(nb - 1, 1) / nb  # (J0, C)
            mcc = (Ac * Ac).sum(0) / max(na - 1, 1) / na + (Bc * Bc).sum(0) / max(nb - 1, 1) / nb + gamma
            num = (ma - mb) - G.T @ (Minv @ dV)
            den = mcc - np.einsum("ic,ij,jc->c", G, Minv, G)
            lam = best + num * num / np.maximum(den, 1e-12)
        lam = np.asarray(lam, float)
        lam[chosen] = -np.inf
        c = int(np.argmax(lam))
        if not np.isfinite(lam[c]):
            break
        chosen.append(c)
        best = float(lam[c])
    return chosen, best


@dataclass
class METest:
    stat: float
    p: float
    J: int
    sigma: float
    locations: list[int]  # indices into the pooled points (A first, then B)
    diff: list[float]  # mean feature difference B - A at each location (positive: denser in B)
    train_stat: float


def me_test(Za: np.ndarray, Zb: np.ndarray, J: int = 5, seed: int = 0, sigmas=None,
            train_frac: float = 0.5, gamma: float = 1e-5, null: str = "perm", permutations: int = 500) -> METest:
    """The mean-embedding (ME) test with interpretable test locations.

    Jitkrittum et al. optimise J test locations and the bandwidth on a training half by gradient
    ascent on a lower bound of the test power, then test on the other half. Here the locations
    are chosen greedily from the training clauses themselves (so each location IS a clause a
    reviewer can read) and the bandwidth from a grid around the median heuristic. The held-out
    half gives the statistic and its p-value: from a permutation null on the held-out half
    (null="perm", the default: the chi^2_J approximation is loose with a few dozen clauses a side)
    or from chi^2_J (null="chi2", as in the paper).
    """
    rng = np.random.default_rng(seed)
    na, nb = Za.shape[0], Zb.shape[0]
    ia, ib = rng.permutation(na), rng.permutation(nb)
    ta, tb = max(2, int(round(na * train_frac))), max(2, int(round(nb * train_frac)))
    tra, tea = ia[:ta], ia[ta:]
    trb, teb = ib[:tb], ib[tb:]
    pooled = np.vstack([Za, Zb])
    cand = np.concatenate([tra, na + trb])  # candidate locations: training clauses of both sides
    med = median_bandwidth(pooled, seed=seed)
    grid = sigmas if sigmas is not None else [med * f for f in (0.25, 0.5, 0.75, 1.0, 1.5)]
    best = (-1.0, None, None)
    for sg in grid:
        Ka = _kernel_gauss(Za[tra], pooled[cand], sg)
        Kb = _kernel_gauss(Zb[trb], pooled[cand], sg)
        ch, lam = _kernel_me_greedy(Ka, Kb, J, gamma)
        if lam > best[0]:
            best = (lam, sg, [int(cand[c]) for c in ch])
    lam, sg, locs = best
    if len(tea) < 2 or len(teb) < 2 or not locs:
        return METest(0.0, 1.0, len(locs or []), float(sg or med), locs or [], [], float(lam))
    Fa = _kernel_gauss(Za[tea], pooled[locs], sg)
    Fb = _kernel_gauss(Zb[teb], pooled[locs], sg)
    st = _kernel_me_stat(Fa, Fb, gamma)
    if null == "chi2":
        pv = chi2_sf(st, len(locs))
    else:
        F = np.vstack([Fa, Fb])
        k = Fa.shape[0]
        hits = 0
        for _ in range(permutations):
            o = rng.permutation(F.shape[0])
            hits += _kernel_me_stat(F[o[:k]], F[o[k:]], gamma) >= st - 1e-12
        pv = (1 + hits) / (1 + permutations)
    return METest(st, float(pv), len(locs), float(sg), locs,
                  [float(x) for x in (Fb.mean(0) - Fa.mean(0))], float(lam))


# ============================================================================= strata, BH


def _kernel_spherical_kmeans(Z: np.ndarray, k: int, seed: int = 0, iters: int = 30) -> np.ndarray:
    """k-means on unit vectors with cosine similarity (k-means++ seeding)."""
    rng = np.random.default_rng(seed)
    N = Z.shape[0]
    k = max(1, min(k, N))
    C = [Z[rng.integers(N)]]
    for _ in range(1, k):
        d = 1.0 - np.max(Z @ np.array(C).T, axis=1)
        d = np.maximum(d, 0) ** 2
        C.append(Z[rng.choice(N, p=d / d.sum())] if d.sum() > 0 else Z[rng.integers(N)])
    C = np.array(C)
    lab = np.zeros(N, int)
    for _ in range(iters):
        new = np.argmax(Z @ C.T, axis=1)
        if _ and np.array_equal(new, lab):
            break
        lab = new
        for j in range(k):
            pts = Z[lab == j]
            if len(pts):
                c = pts.sum(0)
                C[j] = c / (np.linalg.norm(c) or 1.0)
    return lab


def auto_strata(Z: np.ndarray, k: int | None = None, seed: int = 0) -> np.ndarray:
    """Shared concept labels from the pooled clauses of both sides (stand-in for an ontology tag)."""
    N = Z.shape[0]
    if k is None:
        k = int(np.clip(round(math.sqrt(N / 2)), 4, 30))
    return _kernel_spherical_kmeans(Z, k, seed)


def bh(p: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg step-up: boolean mask of rejections at FDR level q."""
    p = np.asarray(p, float)
    m = p.size
    if m == 0:
        return np.zeros(0, bool)
    order = np.argsort(p)
    thr = q * np.arange(1, m + 1) / m
    ok = p[order] <= thr
    out = np.zeros(m, bool)
    if ok.any():
        k = np.max(np.flatnonzero(ok))
        out[order[: k + 1]] = True
    return out


def weighted_bh(p: np.ndarray, w: np.ndarray, q: float) -> np.ndarray:
    """Weighted BH (Genovese, Roeder & Wasserman 2006): weights rescaled to mean 1, then BH on
    p / w. FDR stays at q when the weights do not depend on the p-values; when they are computed
    from the same text, as here, that is an assumption and the realised FDP must be checked."""
    p = np.asarray(p, float)
    w = np.asarray(w, float)
    if p.size == 0:
        return np.zeros(0, bool)
    w = np.maximum(w, 1e-6)
    w = w / w.mean()
    return bh(np.minimum(p / w, 1.0), q)


def witness_weights(w: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Turn a witness (higher = thinner on the other side) into BH weights with mean 1:
    exp(scale * z) where z is the standardised witness. Large weight = more power there."""
    w = np.asarray(w, float)
    sd = w.std() or 1.0
    z = (w - w.mean()) / sd
    e = np.exp(scale * np.clip(z, -3, 3))
    return e / e.mean()


# ============================================================================= per-concept test (fix 1)


@dataclass
class ConceptTest:
    labels: list  # concepts in test order
    p: dict  # concept -> p-value (from the round in which it was decided)
    stat: dict  # concept -> observed statistic
    share_a: dict  # concept -> share of side A (by clause count or by text mass)
    share_b: dict
    flagged: list  # concepts flagged thinner on one side, in the order they were flagged
    rounds: int = 1


def concept_test(is_b: np.ndarray, strata: np.ndarray, permutations: int = 300, seed: int = 0, *,
                 K: np.ndarray | None = None, mass: np.ndarray | None = None, step_down: bool = False,
                 q: float = 0.10) -> ConceptTest:
    """Is any shared concept thinner on one side? One test per concept, BH across concepts.

    stat   with K: the concept's own block of the MMD, s_g' K_gg s_g ("kernel"); without K: the
           squared difference of the concept's share on the two sides ("share", counts only).
    mass   weight of each clause (e.g. its length in characters). Shares and the signed MMD
           weights are then mass / side total instead of 1 / side count, so splitting one clause
           into three, or merging two, changes nothing. None: every clause weighs 1.
    step_down
           Removing one concept raises every other concept's share on that side a little, and on
           a small rulebook that can push a neighbour over the line. With step_down, flag only the
           strongest BH rejection, drop that concept from both sides, renormalise, and test the
           rest again (BH still over all concepts, flagged ones counted as rejections); stop when
           BH rejects nothing more.
    """
    rng = np.random.default_rng(seed)
    is_b = np.asarray(is_b, bool)
    strata = np.asarray(strata, dtype=object)
    mass = np.ones(is_b.size) if mass is None else np.asarray(mass, float)
    keep = np.ones(is_b.size, bool)
    labels = sorted(set(strata.tolist()), key=str)
    P_out, S_out, sa_out, sb_out = {}, {}, {}, {}
    flagged: list = []
    rounds = 0
    first = True
    while True:
        rounds += 1
        idx_all = np.flatnonzero(keep)
        if idx_all.size < 4 or (~is_b[idx_all]).sum() < 2 or is_b[idx_all].sum() < 2:
            break
        lb = is_b[idx_all]
        ms = mass[idx_all]
        st = strata[idx_all]
        live = [g for g in labels if g not in flagged]
        L = _kernel_perm_labels(lb, permutations, rng)
        L = np.vstack([lb[None, :], L])  # row 0 = observed
        MB = (L * ms).sum(1, keepdims=True)
        MA = ms.sum() - MB
        S = np.where(L, ms / MB, -ms / MA)  # (P+1, n): + on B, - on A, summing to 0
        pv, obs = {}, {}
        for g in live:
            j = np.flatnonzero(st == g)
            if j.size == 0:
                continue
            Sg = S[:, j]
            if K is None:
                t = Sg.sum(1) ** 2  # (share_B - share_A)^2
            else:
                Kg = K[np.ix_(idx_all[j], idx_all[j])]
                t = ((Sg @ Kg) * Sg).sum(1)
            obs[g] = float(t[0])
            pv[g] = float((1 + (t[1:] >= t[0] - 1e-12).sum()) / (1 + permutations))
            if first or g not in P_out:
                sa_out[g] = float(ms[(st == g) & ~lb].sum() / max(ms[~lb].sum(), 1e-12))
                sb_out[g] = float(ms[(st == g) & lb].sum() / max(ms[lb].sum(), 1e-12))
        for g in pv:
            if g not in flagged:
                P_out[g], S_out[g] = pv[g], obs[g]
        first = False
        gs = list(pv)
        if not gs:
            break
        # BH over the whole family: concepts flagged in earlier rounds keep their place (as p = 0),
        # so a step-down round is never stricter than the first one
        pall = np.array([pv[g] for g in gs] + [0.0] * len(flagged))
        rej = bh(pall, q)[: len(gs)]
        if not rej.any():
            break
        if not step_down:
            flagged = [g for g, r in sorted(zip(gs, rej), key=lambda x: pv[x[0]]) if r]
            break
        cand = [g for g, r in zip(gs, rej) if r]
        g = min(cand, key=lambda x: (pv[x], -obs[x]))
        flagged.append(g)
        keep &= strata != g
    return ConceptTest(labels, P_out, S_out, sa_out, sb_out, flagged, rounds)


# ============================================================================= style alignment (fix 2)


@dataclass
class StyleMap:
    """A linear map, fitted on mapped clause pairs, that puts both sides' embeddings in one space
    where the same requirement lands in the same place whatever its drafting style.

    kind="cca"         canonical correlation analysis (Hotelling 1936): project each side on the
                       `dim` directions along which mapped pairs agree most; both sides move.
    kind="procrustes"  rotate side A onto side B (orthogonal Procrustes, Schoenemann 1966); B stays.
    kind="shift"       move side A by the mean difference of its pairs; B stays.
    """

    kind: str
    Wa: np.ndarray | None = None
    Wb: np.ndarray | None = None
    ma: np.ndarray | None = None
    mb: np.ndarray | None = None
    corr: np.ndarray | None = None  # canonical correlations (cca)
    pairs: int = 0

    def transform(self, Za: np.ndarray, Zb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.kind == "cca":
            A, B = (Za - self.ma) @ self.Wa, (Zb - self.mb) @ self.Wb
        elif self.kind == "procrustes":
            A, B = Za @ self.Wa, Zb
        elif self.kind == "shift":
            A, B = Za + self.ma, Zb
        else:
            raise ValueError(self.kind)
        return _kernel_l2_normalize(np.asarray(A, float)), _kernel_l2_normalize(np.asarray(B, float))


def _kernel_inv_sqrt(M: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh((M + M.T) / 2)
    return (V * np.maximum(w, 1e-12) ** -0.5) @ V.T


def fit_style_map(Za: np.ndarray, Zb: np.ndarray, pairs, kind: str = "cca", dim: int = 32,
                  reg: float = 0.1) -> StyleMap:
    """Fit a StyleMap on mapped pairs [(i, j), ...] (row i of Za is mapped to row j of Zb).

    Fit it on dense embeddings (LSA or a sentence encoder), not raw TF-IDF: a map on a
    vocabulary-sized space has more parameters than there are pairs. `reg` is ridge added to each
    side's covariance (cca), which keeps it stable with a few hundred pairs. The map cannot create
    or delete clauses, so a concept with no counterpart stays unmatched after it; but it is fitted
    to make mapped pairs agree, so it can shrink a difference that runs along the same directions
    as drafting style. The eval measures that trade."""
    I = np.array([p[0] for p in pairs], int)
    J = np.array([p[1] for p in pairs], int)
    if I.size < 3:
        raise ValueError("need at least 3 mapped pairs to fit a style map")
    X, Y = Za[I], Zb[J]
    if kind == "shift":
        return StyleMap("shift", ma=(Y - X).mean(0), pairs=int(I.size))
    if kind == "procrustes":
        U, _, Vt = np.linalg.svd(X.T @ Y, full_matrices=False)
        return StyleMap("procrustes", Wa=U @ Vt, pairs=int(I.size))
    if kind != "cca":
        raise ValueError(f"unknown style map {kind!r}; use 'cca', 'procrustes' or 'shift'")
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    n = Xc.shape[0]
    Ix = _kernel_inv_sqrt(Xc.T @ Xc / n + reg * np.eye(Xc.shape[1]))
    Iy = _kernel_inv_sqrt(Yc.T @ Yc / n + reg * np.eye(Yc.shape[1]))
    U, s, Vt = np.linalg.svd(Ix @ (Xc.T @ Yc / n) @ Iy)
    r = int(max(1, min(dim, s.size)))
    return StyleMap("cca", Wa=Ix @ U[:, :r], Wb=Iy @ Vt.T[:, :r], ma=mx, mb=my, corr=s[:r], pairs=int(I.size))


# ============================================================================= peaks inside flagged concepts (fix 3)


def concept_peaks(K: np.ndarray, is_b: np.ndarray, strata: np.ndarray, flagged: dict, permutations: int = 300,
                  seed: int = 0, alpha: float = 0.05, min_thin: int = 3) -> dict:
    """Where inside a thinner concept is the missing part?

    flagged  concept -> side it is thinner on ("a" or "b").
    For each flagged concept, test only its own clauses: the witness on the thick side within the
    concept, against a max-statistic permutation null of that side within the concept. A handful
    of clauses per test instead of the whole corpus, so a real hole can clear the bar.
    When the thin side has fewer than `min_thin` clauses of the concept (the concept is gone, not
    thinned), every thick-side clause is the hole and all of them are returned.
    Returns concept -> {"side": thick side, "clauses": indices (pooled), "p": adjusted p per clause,
    "whole": bool}.
    """
    is_b = np.asarray(is_b, bool)
    strata = np.asarray(strata, dtype=object)
    out = {}
    for k, (g, thin) in enumerate(sorted(flagged.items(), key=lambda x: str(x[0]))):
        idx = np.flatnonzero(strata == g)
        thick_b = thin == "a"  # thinner on A: the hole is in B's clauses
        thick = idx[is_b[idx] == thick_b]
        n_thin = idx.size - thick.size
        if thick.size == 0:
            continue
        if n_thin < min_thin:
            out[g] = {"side": "b" if thick_b else "a", "clauses": thick.tolist(), "p": [None] * thick.size,
                      "whole": True}
            continue
        sub = is_b[idx]
        pr = permutation_test(K[np.ix_(idx, idx)], sub, permutations, seed + 101 * k)
        gs = np.where(sub, pr.witness, -pr.witness)
        null = np.sort(pr.peak_null_b if thick_b else pr.peak_null_a)
        P = null.size
        sel = np.flatnonzero(sub == thick_b)
        padj = np.array([(1 + (P - np.searchsorted(null, gs[j] - 1e-12))) / (1 + P) for j in sel])
        keep = padj <= alpha
        out[g] = {"side": "b" if thick_b else "a", "clauses": idx[sel[keep]].tolist(), "p": padj[keep].tolist(),
                  "whole": False}
    return out


# ============================================================================= polarity and modality kernel (fix 4)

# Written before the eval's second decoy set, and kept apart from it: the eval checks how far a
# fixed word list carries to decoys worded with cues it does not contain.
_POL_CUES = (
    ("negation", r"\b(?:not|no|never|neither|nor|none|cannot|without)\b|n't\b"),
    ("prohibition", r"\b(?:prohibit\w*|forbid\w*|refrain\w*|bann?(?:ed|s)?|disallow\w*)\b"),
    ("permission", r"\b(?:may|permit\w*|allow\w*|option(?:al|ally)?|discretion\w*|convenient)\b"),
    ("obligation", r"\b(?:shall|must|requir\w*|mandator\w*|obligat\w*)\b"),
)
_POL_RX = [(n, re.compile(rx, re.I)) for n, rx in _POL_CUES]


def polarity_features(texts: list[str]) -> np.ndarray:
    """Per clause, how much it negates, forbids, permits and obliges (log of 1 + cue count).
    Two clauses with the same words but opposite force (shall / shall not / may) get different
    vectors, which TF-IDF does not give them."""
    F = np.array([[len(rx.findall(t)) for _, rx in _POL_RX] for t in texts], dtype=np.float64)
    return np.log1p(F)


def polarity_kernel(F: np.ndarray, tau: float = 0.5) -> np.ndarray:
    """Gaussian kernel on polarity features. Multiply it into the text kernel (K * Kp) so two
    clauses are close only when they say similar things with the same force."""
    D = _kernel_sqdist(F, F)
    return np.exp(-D / (2 * tau * tau))


# ============================================================================= concept-weighted BH (fix 5)


def concentration_weights(groups: np.ndarray, uncovered: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """BH weights for the uncovered clauses (mean 1): a clause gets more weight when many clauses of
    its concept are uncovered, less when it is a lone miss in a well-covered concept.

    A concept the other side lacks leaves a block of uncovered clauses in one concept; missing
    links leave a scattered few. The weight is (uncovered share of the concept / overall uncovered
    share) ** scale. It uses which clauses are uncovered, not their p-values, so the weights do not
    look at the p-values they reweight (the condition for weighted BH to keep its FDR level).
    groups     concept of every source clause (tags or clusters)
    uncovered  bool per source clause
    Returns weights for the uncovered clauses, in their order.
    """
    groups = np.asarray(groups, dtype=object)
    unc = np.asarray(uncovered, bool)
    base = unc.mean() if unc.any() else 1.0
    rate = {g: unc[groups == g].mean() for g in set(groups[unc].tolist())}
    w = np.array([(rate[g] / base) ** scale for g in groups[unc]], float)
    return w / w.mean() if w.size else w


def text_mass(texts: list[str], lo: float = 0.10, hi: float = 0.90) -> np.ndarray:
    """Clause weight for share_by="text": its length in characters, clipped to the 10th-90th
    percentile of lengths. Unclipped length makes shares immune to splitting and merging but lets
    a few very long clauses dominate (the eval lost a third of its power on thinned concepts);
    clipped length kept most of both."""
    L = np.array([len(t) for t in texts], float)
    if L.size == 0:
        return L
    a, b = np.quantile(L, [lo, hi])
    return np.clip(L, a, b)
