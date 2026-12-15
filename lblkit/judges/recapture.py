"""Capture-recapture: how many gaps did every finder miss?

Several finders (gap-finding methods, AI judges, analysts) each flag gaps; a reviewer confirms the
real ones. A gap found by two finders is like a fish caught twice: the more the finders overlap, the
fewer gaps are left that nobody found. Ecologists have counted unseen animals this way since
Petersen (1896); software inspection counts unfound defects the same way.

The catch is that finders are not independent. Two agents with shared training data find the
*same* gaps (positive dependence), so their overlap looks large and the estimate comes out too
small. Some gaps are hard for everyone (heterogeneity), which does the same. This module models
both instead of assuming them away:

    log-linear models   (Fienberg 1972; Cormack 1989) the 2^k table of capture histories as a
                        Poisson model with a main effect per finder plus
                          pair terms   a dependent pair of finders (from judges.detect, a
                                       co-detection test on seeded gaps, or chosen by AIC)
                          h2           Darroch et al. 1993 heterogeneity: one shared term per pair
                                       of finders that found the item (quasi-symmetric model)
    seeded gaps         gaps you plant yourself and know about (Mills 1972 error seeding; the same
                        idea as decoys in judges). Their zero cell is known, so they pin down the
                        dependence and heterogeneity terms. Natural and seeded gaps share those
                        terms; each set may keep its own detection rates (seeded gaps are often
                        easier), and AICc decides whether to share the rates too.
    interval            profile likelihood for the natural total (Cormack 1992), not a normal
                        approximation, so it is asymmetric and never goes below what was found.
    model averaging     AICc weights over the candidate models (Buckland et al. 1997; AICc because
                        panels are small): the point estimate is a weighted geometric mean, and the
                        interval covers the candidates' intervals by weight, which keeps coverage
                        honest when two models fit about equally well.

Baselines kept for comparison: observed count (assume nothing was missed), Chapman (two finders),
Mt (independent finders), Chao2 (lower bound under heterogeneity), Mills (seed ratio).

Inputs: a detection table item_id, finder_id, found (0/1), optional seeded (bool). Every natural
item must have been found by at least one finder; seeded items are listed even when nobody found
them (you know they exist). Missing (item, finder) rows count as not found.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

Z95 = 1.959963984540054
CHI2_1_95 = 3.841458820694124


# ----------------------------------------------------------------------------- capture histories


def pattern_counts(H: np.ndarray) -> np.ndarray:
    """(n, k) 0/1 histories -> counts of each of the 2^k patterns (pattern index = bit sum)."""
    H = np.asarray(H, np.int64)
    if H.ndim != 2:
        raise ValueError("histories must be a 2-d 0/1 array (items x finders)")
    k = H.shape[1]
    if k > 16:
        raise ValueError("at most 16 finders (2^k cells)")
    idx = H @ (1 << np.arange(k))
    return np.bincount(idx, minlength=1 << k).astype(float)


def _patterns(k: int) -> np.ndarray:
    c = np.arange(1 << k)
    return ((c[:, None] >> np.arange(k)) & 1).astype(float)


def _design(k: int, pairs, h2: bool, h3: bool) -> np.ndarray:
    """Interaction columns shared by natural and seeded tables (no intercept, no mains)."""
    P = _patterns(k)
    cols = [P[:, a] * P[:, b] for a, b in pairs]
    s = P.sum(1)
    if h2:
        cols.append(s * (s - 1) / 2)
    if h3:
        cols.append(s * (s - 1) * (s - 2) / 6)
    return np.column_stack(cols) if cols else np.zeros((1 << k, 0))


# ----------------------------------------------------------------------------- Poisson GLM


def _kernel_poisson_irls(X: np.ndarray, y: np.ndarray, w: np.ndarray, iters: int = 100, tol: float = 1e-10,
                         ridge: float = 1e-8):
    """Poisson GLM with log link by IRLS; rows with w = 0 are ignored. Returns (beta, mu, converged)."""
    p = X.shape[1]
    beta = np.zeros(p)
    m = w > 0
    beta[0] = math.log(max(y[m].mean(), 0.5)) if m.any() else 0.0
    conv = False
    for _ in range(iters):
        eta = np.clip(X @ beta, -50, 50)
        mu = np.exp(eta)
        W = w * mu
        z = eta + (y - mu) / np.maximum(mu, 1e-300)
        A = X.T @ (W[:, None] * X) + ridge * np.eye(p)
        b = X.T @ (W * z)
        try:
            new = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            new = np.linalg.lstsq(A, b, rcond=None)[0]
        step = new - beta
        # damp large steps (the h2 column can run away when the data are thin)
        big = np.abs(step).max()
        if big > 5:
            step *= 5 / big
        beta = beta + step
        if np.abs(step).max() < tol * (1 + np.abs(beta).max()):
            conv = True
            break
    mu = np.exp(np.clip(X @ beta, -50, 50))
    return beta, mu, conv


@dataclass
class _Model:
    name: str
    pairs: tuple
    h2: bool
    h3: bool
    shared_mains: bool


def _joint(k: int, model: _Model, seeded: bool):
    """Joint design over natural cells (first 2^k rows) and seeded cells (next 2^k rows).

    Columns: natural intercept, natural mains, [seeded intercept, seeded mains], shared interactions."""
    P = _patterns(k)
    I = _design(k, model.pairs, model.h2, model.h3)
    one = np.ones((1 << k, 1))
    zero = np.zeros((1 << k, 1))
    if not seeded:
        return np.hstack([one, P, I])
    if model.shared_mains:
        top = np.hstack([one, zero, P, I])
        bot = np.hstack([zero, one, P, I])
    else:
        Z = np.zeros_like(P)
        top = np.hstack([one, P, zero, Z, I])
        bot = np.hstack([zero, Z, one, P, I])
    return np.vstack([top, bot])


def _loglik_obs(y, mu, w):
    m = w > 0
    return float(np.sum(y[m] * np.log(np.maximum(mu[m], 1e-300)) - mu[m] - _lgam(y[m] + 1)))


_lgam = np.vectorize(math.lgamma)


@dataclass
class Fit:
    model: str
    missed: float          # natural gaps nobody found (point estimate)
    lo: float              # 95% profile-likelihood interval for missed
    hi: float
    aic: float
    n_params: int
    converged: bool
    bounded: bool = True   # False when the upper bound hit the search cap (data cannot rule out many more)


def _fit_model(nat: np.ndarray, seed: np.ndarray | None, k: int, model: _Model, cap: float) -> Fit:
    seeded = seed is not None
    X = _joint(k, model, seeded)
    y = nat.copy()
    w = np.ones_like(y)
    w[0] = 0.0  # natural zero cell unobserved
    if seeded:
        y = np.concatenate([y, seed])
        w = np.concatenate([w, np.ones_like(seed)])
    # drop columns that are all zero on the observed rows (e.g. a pair nobody co-found)
    keep = np.abs(X[w > 0]).sum(0) > 0
    keep[0] = True
    X = X[:, keep]
    beta, mu, conv = _kernel_poisson_irls(X, y, w)
    p = X.shape[1]
    ll = _loglik_obs(y, mu, w)
    # AICc with the number of observed gaps (natural + seeded) as the sample size: capture-recapture
    # panels are small, and plain AIC lets the pair and heterogeneity terms overfit a few dozen gaps
    n_obs = float(y[w > 0].sum())
    aic = 2 * p - 2 * ll + (2 * p * (p + 1) / (n_obs - p - 1) if n_obs - p - 1 > 0 else np.inf)
    n0 = min(float(mu[0]), cap)  # an unseen cell past the search cap is "unbounded", not a number to average
    lo, hi, bounded = _profile(nat, seed, X, n0, cap)
    return Fit(model.name, n0, lo, hi, aic, p, conv, bounded)


def _profile_ll(nat, seed, X, N0):
    """Multinomial profile log-likelihood of the natural total n + N0 (Cormack 1992)."""
    y = nat.copy()
    y[0] = N0
    w = np.ones_like(y)
    if seed is not None:
        y = np.concatenate([y, seed])
        w = np.concatenate([w, np.ones_like(seed)])
    _, mu, _ = _kernel_poisson_irls(X, y, w)
    K = len(nat)
    N = nat.sum() + N0
    p = mu[:K] / max(mu[:K].sum(), 1e-300)
    ll = math.lgamma(N + 1) - math.lgamma(N0 + 1)
    obs = nat[1:] > 0
    ll += float(np.sum(nat[1:][obs] * np.log(np.maximum(p[1:][obs], 1e-300))))
    if N0 > 0:
        ll += N0 * math.log(max(p[0], 1e-300))
    if seed is not None:
        q = mu[K:] / max(mu[K:].sum(), 1e-300)
        o = seed > 0
        ll += float(np.sum(seed[o] * np.log(np.maximum(q[o], 1e-300))))
    return ll


def _profile(nat, seed, X, n0_hat, cap):
    """95% interval {N0 : 2 (l_max - l(N0)) <= chi2_1} by bisection on each side of the MLE."""
    f = lambda N0: _profile_ll(nat, seed, X, N0)  # noqa: E731
    centre = min(max(n0_hat, 0.0), cap)
    lmax = f(centre)
    # the MLE of the multinomial profile can sit a little off the Poisson n0; refine on a short grid
    for c in np.linspace(max(0.0, centre * 0.7 - 1), centre * 1.3 + 1, 9):
        v = f(c)
        if v > lmax:
            lmax, centre = v, c
    target = lmax - CHI2_1_95 / 2

    def root(a, b):
        fa = f(a) - target
        for _ in range(40):
            mid = 0.5 * (a + b)
            fm = f(mid) - target
            if (fm > 0) == (fa > 0):
                a, fa = mid, fm
            else:
                b = mid
            if b - a < 1e-3 * (1 + abs(a)):
                break
        return 0.5 * (a + b)

    lo = 0.0 if f(0.0) >= target else root(centre, 0.0)
    hi_edge = cap
    bounded = f(hi_edge) < target
    hi = root(centre, hi_edge) if bounded else hi_edge
    return float(min(lo, centre)), float(max(hi, centre)), bounded


# ----------------------------------------------------------------------------- dependence from seeds


def codetect_pairs(Hs: np.ndarray, alpha: float = 0.1, min_shared: int = 5) -> list[tuple[int, int]]:
    """Pairs of finders that find the *same* seeded gaps more often than independent finders would.

    On seeded gaps the truth is fixed (every one is a real gap), so two independent finders find
    them independently: the same exact (Fisher) test as judges.decoy_coaccept, with Benjamini-
    Hochberg across pairs. Negative dependence (specialists that split the work) is tested too."""
    from .detect import fisher_greater
    from ..gaps.calibrate import benjamini_hochberg

    Hs = np.asarray(Hs, np.int64)
    n, k = Hs.shape
    rows, ps = [], []
    for a, b in combinations(range(k), 2):
        x, y = Hs[:, a], Hs[:, b]
        n11, n1_, n_1 = int((x & y).sum()), int(x.sum()), int(y.sum())
        if min(n1_, n_1, n - n1_, n - n_1) < 1 or n < min_shared:
            continue
        p_pos = fisher_greater(n11, n1_, n_1, n)
        # lower tail: P(X <= n11) = P(X' >= n1_ - n11) for the complementary table
        p_neg = fisher_greater(n1_ - n11, n1_, n - n_1, n)
        rows.append((a, b))
        ps.append(min(1.0, 2 * min(p_pos, p_neg)))
    if not rows:
        return []
    q = benjamini_hochberg(np.array(ps))
    return [r for r, qq in zip(rows, q) if qq <= alpha]


# ----------------------------------------------------------------------------- the estimator


@dataclass
class Estimate:
    found: int                    # natural gaps found by at least one finder
    missed: float                 # estimate of natural gaps nobody found
    lo: float                     # 95% interval for missed
    hi: float
    method: str
    finders: list = field(default_factory=list)
    models: list = field(default_factory=list)   # every candidate Fit, with its AIC weight
    dependent: list = field(default_factory=list)  # finder pairs modelled as dependent
    notes: list = field(default_factory=list)

    @property
    def total(self) -> float:
        return self.found + self.missed

    @property
    def total_lo(self) -> float:
        return self.found + self.lo

    @property
    def total_hi(self) -> float:
        return self.found + self.hi

    @property
    def recall(self) -> float:
        """Estimated share of all gaps that the finders together found."""
        return self.found / self.total if self.total > 0 else float("nan")


def _candidates(k: int, seeded: bool, dep: list) -> list[_Model]:
    out = [_Model("Mt", (), False, False, False), _Model("Mth", (), True, False, False)]
    if dep:
        out.append(_Model("Mt+pairs", tuple(dep), False, False, False))
        out.append(_Model("Mth+pairs", tuple(dep), True, False, False))
    if k >= 4 and seeded:  # the third-order term is too unstable without seeds to pin it
        out.append(_Model("Mth3", (), True, True, False))
    if seeded:
        out += [_Model(m.name + "/shared-rates", m.pairs, m.h2, m.h3, True) for m in list(out)]
    return out


def _forward_pairs(nat, seed, k, base: _Model, cap, max_pairs: int):
    """Greedy AIC forward selection of pair terms on top of `base`."""
    cur = base
    best = _fit_model(nat, seed, k, cur, cap)
    pool = [p for p in combinations(range(k), 2) if p not in cur.pairs]
    while pool and len(cur.pairs) < max_pairs:
        trials = []
        for p in pool:
            m = _Model(cur.name, cur.pairs + (p,), cur.h2, cur.h3, cur.shared_mains)
            trials.append((_fit_model(nat, seed, k, m, cap), m, p))
        f, m, p = min(trials, key=lambda t: t[0].aic)
        if f.aic >= best.aic - 2.0:  # demand a real improvement: AIC drop of 2
            break
        best, cur = f, m
        pool.remove(p)
    return best, cur


def estimate_missed(H: np.ndarray, seeded: np.ndarray | None = None, *, dependent=None, select_pairs: bool = True,
                    cap_factor: float = 20.0, finders: list | None = None) -> Estimate:
    """Natural gaps that no finder found, with a 95% interval.

    H         (n_items, k) 0/1 capture histories. Natural rows must have at least one 1.
    seeded    (n_items,) bool: rows that are planted gaps (all-zero rows allowed for these).
    dependent finder index pairs known to be dependent (e.g. from judges.detect); with seeds,
              pairs the co-detection test flags on the seeded rows are added.
    select_pairs  greedy AIC selection of further pair terms on the best candidate model.
    cap_factor    the interval search stops at cap_factor x (natural found + 10)."""
    H = np.asarray(H, np.int64)
    n, k = H.shape
    if k < 2:
        raise ValueError("capture-recapture needs at least two finders")
    s = np.zeros(n, bool) if seeded is None else np.asarray(seeded, bool)
    Hn, Hs = H[~s], H[s]
    if (Hn.sum(1) == 0).any():
        raise ValueError("a natural (unseeded) item was found by no finder; drop it or mark it seeded")
    found = int(len(Hn))
    nat = pattern_counts(Hn)
    seed = pattern_counts(Hs) if len(Hs) else None
    cap = cap_factor * (found + 10)
    notes = []
    dep = [tuple(sorted(p)) for p in (dependent or [])]
    if seed is not None and len(Hs) >= 5:
        dep = sorted(set(dep) | set(codetect_pairs(Hs)))
    elif seed is not None:
        notes.append("fewer than 5 seeded gaps: seeds used for rates only, not for the dependence test")
    if found == 0:
        return Estimate(0, 0.0, 0.0, float("nan"), "none", finders or [], notes=["no natural gap was found"])
    if found < 20:
        notes.append(f"only {found} gaps found: too few overlaps for a reliable estimate, read the interval, not the point")
    fits = []
    for m in _candidates(k, seed is not None, dep):
        f = _fit_model(nat, seed, k, m, cap)
        fits.append((f, m))
    if select_pairs and k >= 3:
        best_f, best_m = min(fits, key=lambda t: t[0].aic)
        f2, m2 = _forward_pairs(nat, seed, k, best_m, cap, max_pairs=k)
        if m2.pairs != best_m.pairs:
            f2.model = best_m.name + "+AIC pairs"
            fits.append((f2, m2))
            dep = sorted(set(dep) | set(m2.pairs))
    F = [f for f, _ in fits if f.converged and np.isfinite(f.aic)] or [f for f, _ in fits]
    a = np.array([f.aic for f in F])
    if not np.isfinite(a).any():
        a = np.zeros(len(F))
    wts = np.exp(-(a - a.min()) / 2)
    wts /= wts.sum()
    # average on the log scale: one weakly supported model with an exploding unseen cell should widen
    # the interval (below), not drag the point estimate
    missed = float(np.expm1(np.sum(wts * np.log1p(np.array([f.missed for f in F])))))
    # model-averaged interval: the weighted quantiles of the candidates' bounds (Buckland et al. 1997
    # average the bounds; taking the 2.5%/97.5% weighted envelope is more cautious when models disagree)
    lo = float(_wq([f.lo for f in F], wts, 0.025))
    hi = float(_wq([f.hi for f in F], wts, 0.975))
    if not all(f.bounded for f, w in zip(F, wts) if w > 0.05):
        notes.append("upper bound reached the search cap: the data cannot rule out many more missed gaps")
    best = F[int(np.argmin(a))]
    out = Estimate(found, missed, min(lo, missed), max(hi, missed), f"loglinear-avg (best {best.model})",
                   finders or [f"f{i}" for i in range(k)], notes=notes)
    out.models = [{"model": f.model, "missed": f.missed, "lo": f.lo, "hi": f.hi, "aic": f.aic,
                   "weight": float(w), "params": f.n_params} for f, w in zip(F, wts)]
    out.dependent = dep
    return out


def _wq(values, weights, q):
    """Weighted quantile of a few values (the envelope of the candidate intervals)."""
    v = np.asarray(values, float)
    w = np.asarray(weights, float)
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return v[o][min(np.searchsorted(cw, q * cw[-1]), len(v) - 1)]


# ----------------------------------------------------------------------------- baselines


def chapman(H: np.ndarray) -> tuple[float, float, float]:
    """Two finders: Chapman's unbiased Lincoln-Petersen (missed, lo, hi), Seber's variance."""
    H = np.asarray(H, np.int64)
    if H.shape[1] != 2:
        raise ValueError("Chapman needs exactly two finders")
    n1, n2, m = int(H[:, 0].sum()), int(H[:, 1].sum()), int((H[:, 0] & H[:, 1]).sum())
    N = (n1 + 1) * (n2 + 1) / (m + 1) - 1
    var = (n1 + 1) * (n2 + 1) * (n1 - m) * (n2 - m) / ((m + 1) ** 2 * (m + 2))
    S = len(H)
    return _lognormal(S, N - S, var)


def _lognormal(S, T, var):
    """Chao (1987) log-normal interval for missed = T > 0, never below what was found."""
    if T <= 0 or var <= 0:
        return max(T, 0.0), max(T, 0.0), max(T, 0.0)
    C = math.exp(Z95 * math.sqrt(math.log(1 + var / T**2)))
    return T, T / C, T * C


def chao2(H: np.ndarray) -> tuple[float, float, float]:
    """Bias-corrected Chao2 from incidence counts (Chao 1987; Chao et al. 2005): (missed, lo, hi).

    A lower bound when gaps differ in how easy they are to find; it uses only the gaps found by
    exactly one (f1) and exactly two (f2) finders."""
    H = np.asarray(H, np.int64)
    k = H.shape[1]
    s = H.sum(1)
    f1, f2 = int((s == 1).sum()), int((s == 2).sum())
    a = (k - 1) / k
    T = a * f1 * (f1 - 1) / (2 * (f2 + 1))
    var = (a * f1 * (f1 - 1) / (2 * (f2 + 1)) + a**2 * f1 * (2 * f1 - 1) ** 2 / (4 * (f2 + 1) ** 2)
           + a**2 * f1**2 * f2 * (f1 - 1) ** 2 / (4 * (f2 + 1) ** 4))
    return _lognormal(len(H), T, var)


def independent(H: np.ndarray) -> tuple[float, float, float]:
    """Mt: independent finders with their own rates (Schnabel / log-linear main effects only)."""
    H = np.asarray(H, np.int64)
    k = H.shape[1]
    f = _fit_model(pattern_counts(H), None, k, _Model("Mt", (), False, False, False), 20.0 * (len(H) + 10))
    return f.missed, f.lo, f.hi


def mills(H: np.ndarray, seeded: np.ndarray) -> tuple[float, float, float]:
    """Error seeding (Mills 1972): missed natural = found natural x (missed seeds / found seeds).
    Assumes seeded and natural gaps are equally easy to find. Interval from Wilson on the seed hit rate."""
    H = np.asarray(H, np.int64)
    s = np.asarray(seeded, bool)
    M = int(s.sum())
    hit = int((H[s].sum(1) > 0).sum())
    nat = int((~s).sum())
    if M == 0 or hit == 0:
        return float("nan"), float("nan"), float("nan")
    p = hit / M
    den = 1 + Z95**2 / M
    c = (p + Z95**2 / (2 * M)) / den
    h = Z95 * math.sqrt(p * (1 - p) / M + Z95**2 / (4 * M * M)) / den
    plo, phi = max(c - h, 1e-9), min(c + h, 1.0)
    return nat * (1 - p) / p, nat * (1 - phi) / phi, nat * (1 - plo) / plo


BASELINES = {"chao2": chao2, "independent": independent}


# ----------------------------------------------------------------------------- simulated finders


FINDER_SCENARIOS = {
    "independent": dict(),
    "uneven_gaps": dict(het=1.0),
    "agent_family": dict(family=3, rho=0.6),
    "rubber_stamp": dict(stamps=2, stamp_p=0.85),
    "specialists": dict(specialists=True),
    "mixed": dict(het=1.0, family=3, rho=0.5, stamps=1, stamp_p=0.85),
}


def simulate_finders(n_gaps: int = 120, k: int = 5, *, het: float = 0.0, family: int = 0, rho: float = 0.0,
                     stamps: int = 0, stamp_p: float = 0.85, specialists: bool = False, n_seeds: int = 0,
                     seed_ease: float = 0.0, rate=(0.25, 0.5), seed: int = 0):
    """Capture histories with known truth, for tests and the eval.

    het          sd of each gap's difficulty on the logit scale (shared by every finder)
    family/rho   the first `family` finders share training data: on a share rho of gaps they all
                 give finder 0's answer (positive dependence)
    stamps       extra finders that copy finder 0's flags with probability stamp_p (an analyst
                 approving the agent's list)
    specialists  each gap has a type; each finder is good at one type and poor at the others
                 (negative dependence: finders split the work)
    n_seeds      planted gaps, drawn like natural ones but with difficulty shifted by seed_ease
                 (> 0: seeds are easier to find than real gaps, the usual failure of seeding)
    Returns (H, seeded, n_natural): rows found by nobody are dropped for natural gaps only."""
    rng = np.random.default_rng(seed)
    n = n_gaps + n_seeds
    p = rng.uniform(*rate, k)
    ease = rng.normal(0.0, 1.0, n) * het
    ease[n_gaps:] += seed_ease
    lin = np.log(p / (1 - p))[None, :] + ease[:, None]
    if specialists:
        typ = rng.integers(0, k, n)
        lin = lin + np.where(typ[:, None] == np.arange(k)[None, :], 1.5, -0.8)
    H = (rng.random((n, k)) < 1 / (1 + np.exp(-lin))).astype(np.int64)
    if family >= 2:
        hit = rng.random(n) < rho
        for j in range(1, min(family, k)):
            H[hit, j] = H[hit, 0]
    if stamps:
        extra = np.where(rng.random((n, stamps)) < stamp_p, H[:, [0]],
                         (rng.random((n, stamps)) < 1 / (1 + np.exp(-lin[:, [0]]))).astype(np.int64))
        H = np.hstack([H, extra])
    s = np.zeros(n, bool)
    s[n_gaps:] = True
    keep = (H.sum(1) > 0) | s
    return H[keep], s[keep], n_gaps


# ----------------------------------------------------------------------------- table front end


def histories(detections, finders: list | None = None):
    """Detection table -> (H, seeded, item_ids, finder_ids).

    Columns item_id, finder_id (or judge_id), found (or vote) 0/1, optional seeded (or is_decoy)."""
    import polars as pl

    df = detections if isinstance(detections, pl.DataFrame) else pl.DataFrame(detections)
    ren = {"judge_id": "finder_id", "vote": "found", "is_decoy": "seeded"}
    df = df.rename({a: b for a, b in ren.items() if a in df.columns and b not in df.columns})
    for c in ("item_id", "finder_id", "found"):
        if c not in df.columns:
            raise ValueError(f"detections need columns item_id, finder_id, found (missing {c!r})")
    df = df.with_columns(pl.col("item_id").cast(pl.Utf8), pl.col("finder_id").cast(pl.Utf8))
    items = df["item_id"].unique(maintain_order=True).to_list()
    fs = finders or sorted(df["finder_id"].unique().to_list())
    ii = {x: i for i, x in enumerate(items)}
    jj = {x: j for j, x in enumerate(fs)}
    H = np.zeros((len(items), len(fs)), np.int64)
    sub = df.filter(pl.col("found") == 1)
    for it, fi in zip(sub["item_id"].to_list(), sub["finder_id"].to_list()):
        if fi in jj:
            H[ii[it], jj[fi]] = 1
    seeded = np.zeros(len(items), bool)
    if "seeded" in df.columns:
        sd = df.filter(pl.col("seeded").fill_null(False))["item_id"].unique().to_list()
        seeded[[ii[x] for x in sd]] = True
    return H, seeded, items, fs


def estimate(detections, *, dependent_judges=None, select_pairs: bool = True) -> Estimate:
    """Detection table -> Estimate of natural gaps nobody found.

    dependent_judges: optional pairs table from lblkit.judges.detect (judge_a, judge_b, flagged) or
    a list of (finder, finder) names; those pairs get their own interaction term."""
    H, seeded, _, fs = histories(detections)
    dep = []
    if dependent_judges is not None:
        jj = {x: j for j, x in enumerate(fs)}
        if hasattr(dependent_judges, "filter"):
            import polars as pl

            t = dependent_judges
            if "flagged" in t.columns:
                t = t.filter(pl.col("flagged"))
            pairs = list(zip(t["judge_a"].to_list(), t["judge_b"].to_list()))
        else:
            pairs = list(dependent_judges)
        dep = [tuple(sorted((jj[a], jj[b]))) for a, b in pairs if a in jj and b in jj]
    out = estimate_missed(H, seeded if seeded.any() else None, dependent=dep, select_pairs=select_pairs, finders=fs)
    out.dependent = [(fs[a], fs[b]) for a, b in out.dependent]
    return out


__all__ = ["estimate", "estimate_missed", "Estimate", "histories", "pattern_counts", "codetect_pairs", "chapman",
           "chao2", "independent", "mills", "BASELINES",
           "simulate_finders", "FINDER_SCENARIOS"]
