"""Four label-free tests for judges that are not independent witnesses.

Dawid-Skene assumes every judge votes independently once the truth is fixed. Two agents with
shared training data, or an analyst who approves whatever the agent said, break that: their
agreement counts twice. Each test below looks at every pair of judges and asks "do these two
agree more than independent judges with their error rates would?"

    decoy_coaccept   On planted known-wrong links (decoys) the truth is fixed, so independent
                     judges approve decoys independently. Two judges who approve the *same*
                     decoys more often than their separate approval rates predict are dependent.
                     Exact (Fisher) test, no model needed. Checked items, if any, add strata
                     (Cochran-Mantel-Haenszel). Needs decoys that judges sometimes approve.
    bvr              Fit Dawid-Skene, then compare each pair's 2x2 table of votes with what the
                     fitted model expects: the bivariate residual of latent class analysis
                     (Magidson & Vermunt 2004). The chi-square(1) reference is known to be poor
                     (Oberski, van Kollenburg & Vermunt 2013), so p-values come from a parametric
                     bootstrap that refits the model each time.
    copy             Copy detection from truth discovery (Dong, Berti-Equille & Srivastava 2009,
                     DEPEN/ACCU): copying shows up as shared *errors*, which independent judges
                     rarely make together. Likelihood of the pair's votes if one copies the other
                     with probability c, against independence, with the truth taken from the
                     other judges only. The paper fixes c; we average over a grid of c. Direction
                     (who copies whom) comes from the two judges' different error rates, as in
                     ACCU; we call a copier when one direction holds over 2/3 of the evidence
                     (the paper's rule, Sec. 6.5). Use it as a hint: with yes/no votes the
                     direction signal is weak. If you know who saw whose answer, trust that.
    structure        Learned dependency structure (Varma et al. 2019): the inverse covariance of
                     the votes is a sparse part (the dependencies) minus a rank-one part (from the
                     hidden truth). Split them with robust PCA and read dependencies off the
                     sparse part. No decoys or labels; needs many items and is the weakest of the
                     four on small panels.

All return one row per judge pair; `detect` runs several and joins them.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import polars as pl

from ..gaps.calibrate import benjamini_hochberg
from . import ds
from .data import MISSING, Panel, as_panel

# ----------------------------------------------------------------------------- small exact stats


def _logc(n, k):
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_greater(n11: int, n1_: int, n_1: int, n: int) -> float:
    """One-sided Fisher exact p-value P(X >= n11), X hypergeometric with the table's margins."""
    lo, hi = max(0, n1_ + n_1 - n), min(n1_, n_1)
    if n11 <= lo:
        return 1.0
    denom = _logc(n, n_1)
    terms = [_logc(n1_, x) + _logc(n - n1_, n_1 - x) - denom for x in range(n11, hi + 1)]
    m = max(terms)
    return float(min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms)))


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _pairs(panel: Panel):
    return list(combinations(range(panel.n_judges), 2))


def _frame(panel: Panel, rows: list[dict]) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame({"judge_a": [], "judge_b": []}, schema={"judge_a": pl.Utf8, "judge_b": pl.Utf8})
    return pl.DataFrame(rows)


# ----------------------------------------------------------------------------- 1. decoy co-acceptance


def decoy_rates(votes, gold=None) -> pl.DataFrame:
    """Per judge: how many planted decoys they saw and approved. A judge who approves decoys
    about as often as the judge they review is likely approving without checking."""
    p = as_panel(votes, gold)
    rows = []
    for j, name in enumerate(p.judges):
        v = p.V[p.decoy, j]
        v = v[v != MISSING]
        k, n = int(v.sum()), int(len(v))
        lo, hi = wilson(k, n)
        rows.append({"judge_id": name, "decoys_seen": n, "approved": k, "rate": k / n if n else None, "lo": lo, "hi": hi})
    return pl.DataFrame(rows)


def decoy_coaccept(votes, gold=None, *, alpha: float = 0.1, min_shared: int = 10) -> pl.DataFrame:
    """Do two judges approve the same known-wrong links more than chance? (and, with checked
    items, make the same mistakes on them). One row per pair with enough shared known items.

    columns: judge_a, judge_b, n_known (shared known items), co_errors (both wrong), expected
    (if independent), lift (co_errors / expected), p_value, q_value (Benjamini-Hochberg over
    pairs), flagged (q <= alpha)."""
    p = as_panel(votes, gold)
    kn = p.known != MISSING
    rows = []
    for a, b in _pairs(p):
        m = kn & (p.V[:, a] != MISSING) & (p.V[:, b] != MISSING)
        if m.sum() < min_shared:
            continue
        ea = p.V[m, a] != p.known[m]  # judge a wrong on this known item
        eb = p.V[m, b] != p.known[m]
        y = p.known[m]
        strata = [s for s in (0, 1) if (y == s).sum() >= 2]
        co = int((ea & eb).sum())
        exp = var = 0.0
        tables = []
        for s in strata:
            ms = y == s
            n = int(ms.sum())
            n1_, n_1, n11 = int(ea[ms].sum()), int(eb[ms].sum()), int((ea & eb)[ms].sum())
            tables.append((n11, n1_, n_1, n))
            exp += n1_ * n_1 / n
            if n > 1:
                var += n1_ * (n - n1_) * n_1 * (n - n_1) / (n * n * (n - 1))
        if len(tables) == 1:
            pval = fisher_greater(*tables[0])
        elif var > 0:
            obs = sum(t[0] for t in tables)
            pval = _norm_sf((obs - exp - 0.5) / math.sqrt(var))
        else:
            pval = 1.0
        rows.append({"judge_a": p.judges[a], "judge_b": p.judges[b], "n_known": int(m.sum()), "co_errors": co,
                     "expected": round(exp, 3), "lift": (co / exp) if exp > 0 else None, "p_value": pval})
    df = _frame(p, rows)
    if df.height:
        df = df.with_columns(pl.Series("q_value", benjamini_hochberg(df["p_value"].to_numpy())))
        df = df.with_columns((pl.col("q_value") <= alpha).alias("flagged"))
    return df


# ----------------------------------------------------------------------------- 2. bivariate residuals


def _pair_tables(X, W, theta, a, b):
    m = (X[:, a] != MISSING) & (X[:, b] != MISSING)
    O = np.zeros((2, 2))
    np.add.at(O, (X[m, a].astype(int), X[m, b].astype(int)), 1)
    w = W[m].sum(0)  # expected count of truth 0 / truth 1 among shared items
    E = np.zeros((2, 2))
    for k in (0, 1):
        E += w[k] * np.outer(theta[a][k], theta[b][k])
    return O, E


def _signed_bvr(O, E):
    E = np.maximum(E, 1e-9)
    stat = float(((O - E) ** 2 / E).sum())
    sign = 1.0 if (O[0, 0] + O[1, 1]) >= (E[0, 0] + E[1, 1]) else -1.0
    return sign * stat


def _all_bvr(X, known, f, pairs):
    W = ds.class_weights(f, known)
    return np.array([_signed_bvr(*_pair_tables(X, W, f.theta, a, b)) for a, b in pairs])


def bvr(votes, gold=None, *, use_known: bool = True, n_boot: int = 99, alpha: float = 0.1, seed: int = 0,
        fit: ds.DSFit | None = None, post=None) -> pl.DataFrame:
    """Leftover agreement after a Dawid-Skene fit (bivariate residual), with a parametric bootstrap
    p-value for excess agreement.

    columns: judge_a, judge_b, bvr (signed: + agree more than the model expects), p_value,
    q_value, flagged."""
    p = as_panel(votes, gold)
    known = p.known if use_known else np.full(p.n_items, MISSING, np.int8)
    f = fit or (ds.mstep(p.V, post, known) if post is not None else ds.fit(p.V, known))
    pairs = _pairs(p)
    obs = _all_bvr(p.V, known, f, pairs)
    rng = np.random.default_rng(seed)
    mask = p.V != MISSING
    exceed = np.zeros(len(pairs))
    done = 0
    for _ in range(n_boot):
        _, Xb = ds.sample(f, mask, known, rng)
        fb = ds.fit(Xb, known, iters=100, tol=1e-5)
        exceed += _all_bvr(Xb, known, fb, pairs) >= obs
        done += 1
    pv = (1 + exceed) / (done + 1)
    df = pl.DataFrame({"judge_a": [p.judges[a] for a, _ in pairs], "judge_b": [p.judges[b] for _, b in pairs],
                       "bvr": obs, "p_value": pv})
    if df.height:
        df = df.with_columns(pl.Series("q_value", benjamini_hochberg(pv)))
        df = df.with_columns((pl.col("q_value") <= alpha).alias("flagged"))
    return df


# ----------------------------------------------------------------------------- 3. copy detection

C_GRID = np.linspace(0.05, 0.95, 19)


def _loo_post(X, known, f, a, b):
    """P(truth = 1) per item from every judge except a and b (known items stay clamped)."""
    n, C = X.shape
    l1 = np.full(n, math.log(f.prior))
    l0 = np.full(n, math.log(1 - f.prior))
    for c in range(C):
        if c in (a, b):
            continue
        m = X[:, c] != MISSING
        lt = np.log(f.theta[c])
        v = X[m, c].astype(int)
        l1[m] += lt[1, v]
        l0[m] += lt[0, v]
    q = 1 / (1 + np.exp(np.clip(l0 - l1, -50, 50)))
    kn = known != MISSING
    q[kn] = known[kn]
    return q


def copy_detect(votes, gold=None, *, use_known: bool = True, prior: float = 0.1, threshold: float = 0.99,
                fit: ds.DSFit | None = None, post=None) -> pl.DataFrame:
    """Copy detection (Dong et al. 2009) for every pair.

    columns: judge_a, judge_b, log_bf (log Bayes factor, dependence vs independence; > 0 favours
    dependence), p_dependent (posterior with the given prior), c_hat (most likely copy rate),
    copier (judge more likely to copy, or "unclear"), direction_share, flagged.

    post: P(truth = 1) per item from a better model (e.g. after merging echoes); by default the
    truth for each pair comes from a Dawid-Skene fit on every other judge."""
    p = as_panel(votes, gold)
    known = p.known if use_known else np.full(p.n_items, MISSING, np.int8)
    f = fit or (ds.mstep(p.V, post, known) if post is not None else ds.fit(p.V, known))
    rows = []
    for a, b in _pairs(p):
        m = (p.V[:, a] != MISSING) & (p.V[:, b] != MISSING)
        if m.sum() < 5:
            continue
        q = (f.post if post is not None else _loo_post(p.V, known, f, a, b))[m]
        va, vb = p.V[m, a].astype(int), p.V[m, b].astype(int)
        same = (va == vb).astype(float)
        ta, tb = f.theta[a], f.theta[b]
        pa = np.stack([ta[0, va], ta[1, va]], 1)  # P(a's vote | truth k)
        pb = np.stack([tb[0, vb], tb[1, vb]], 1)
        qk = np.stack([1 - q, q], 1)
        ind = (qk * pa * pb).sum(1)
        lls = {}
        for name, (src, cop) in {"b_copies_a": (pa, pb), "a_copies_b": (pb, pa)}.items():
            # copier repeats the source's vote with probability c, else votes on its own
            ll = np.array([np.log((qk * src * (c * same[:, None] + (1 - c) * cop)).sum(1)).sum() for c in C_GRID])
            lls[name] = ll
        l_ind = float(np.log(ind).sum())

        def lme(x):
            mx = x.max()
            return float(mx + np.log(np.exp(x - mx).mean()))

        lab, lba = lme(lls["b_copies_a"]) - l_ind, lme(lls["a_copies_b"]) - l_ind
        mx = max(lab, lba)
        log_bf = float(mx + math.log(0.5 * math.exp(lab - mx) + 0.5 * math.exp(lba - mx)))
        post = 1 / (1 + (1 - prior) / prior * math.exp(-min(log_bf, 700)))
        share_b = 1 / (1 + math.exp(max(-700, min(700, lba - lab))))  # P(b copies a | dependent)
        if share_b > 2 / 3:
            copier = p.judges[b]
        elif share_b < 1 / 3:
            copier = p.judges[a]
        else:
            copier = "unclear"
        best = lls["b_copies_a"] if lab >= lba else lls["a_copies_b"]
        rows.append({"judge_a": p.judges[a], "judge_b": p.judges[b], "log_bf": log_bf, "p_dependent": post,
                     "c_hat": float(C_GRID[int(best.argmax())]), "copier": copier,
                     "direction_share": max(share_b, 1 - share_b), "flagged": post >= threshold})
    return _frame(p, rows)


# ----------------------------------------------------------------------------- 4. learned structure


def _rpca(M: np.ndarray, lam: float, iters: int = 1000, tol: float = 1e-7):
    """Robust PCA by inexact augmented Lagrange multipliers (Lin, Chen & Ma 2010): M = L + S,
    L low rank (nuclear norm), S sparse (lam * l1)."""
    norm2 = np.linalg.norm(M, 2)
    Y = M / max(norm2, np.abs(M).max() / lam)
    mu, rho = 1.25 / norm2, 1.5
    S = np.zeros_like(M)
    L = np.zeros_like(M)
    nM = np.linalg.norm(M)
    for _ in range(iters):
        U, s, Vt = np.linalg.svd(M - S + Y / mu, full_matrices=False)
        L = (U * np.maximum(s - 1 / mu, 0)) @ Vt
        T = M - L + Y / mu
        S = np.sign(T) * np.maximum(np.abs(T) - lam / mu, 0)
        Z = M - L - S
        Y = Y + mu * Z
        mu = min(mu * rho, 1e7)
        if np.linalg.norm(Z) / nM < tol:
            break
    return L, S


def structure(votes, gold=None, *, lam: float | None = None, threshold: float = 0.1, ridge: float = 1e-3) -> pl.DataFrame:
    """Dependency structure from the votes alone (Varma et al. 2019).

    Votes become +1 (approve), -1 (reject), 0 (no vote); the inverse of their covariance is split
    into sparse + low rank. columns: judge_a, judge_b, strength (minus the sparse part's partial
    correlation: > 0 means the pair agrees beyond what the shared truth explains), flagged
    (strength > threshold; the paper gives no rule for the threshold, 0.1 is ours)."""
    p = as_panel(votes, gold)
    Lam = np.where(p.V == MISSING, 0.0, 2.0 * p.V - 1.0)
    n, m = Lam.shape
    v = Lam.mean(0)
    Sig = Lam.T @ Lam / n - np.outer(v, v)
    Sig += ridge * np.trace(Sig) / m * np.eye(m)
    K = np.linalg.inv(Sig)
    lam = lam if lam is not None else 1 / math.sqrt(m)
    _, S = _rpca(K, lam)
    d = np.sqrt(np.maximum(np.abs(np.diag(S)), 1e-12))
    P = -S / np.outer(d, d)
    rows = [{"judge_a": p.judges[a], "judge_b": p.judges[b], "strength": float(P[a, b]),
             "flagged": bool(P[a, b] > threshold)} for a, b in _pairs(p)]
    return _frame(p, rows)


# ----------------------------------------------------------------------------- all together

DETECTORS = ("decoy", "bvr", "copy", "structure")
COMBINE = ("decoy", "decoy_or_two", "decoy_or_copy")


def detect(votes, gold=None, *, methods=("decoy", "bvr", "copy"), alpha: float = 0.1, n_boot: int = 99,
           seed: int = 0, post=None, combine: str = "any") -> pl.DataFrame:
    """Run several tests and join them: one row per pair, each test's score and flag, and
    `flagged`: any test flagged the pair (combine="any"), the decoy test or two others agree
    ("decoy_or_two"), or at least two tests agree ("two"). Tests that need decoys are skipped
    without them. `post` is a truth posterior from a better model (see fuse(rounds=...))."""
    p = as_panel(votes, gold)
    f = ds.mstep(p.V, post, p.known) if post is not None else ds.fit(p.V, p.known)
    base = pl.DataFrame({"judge_a": [p.judges[a] for a, _ in _pairs(p)], "judge_b": [p.judges[b] for _, b in _pairs(p)]})
    flags = []
    for name in methods:
        if name == "decoy":
            if not (p.known != MISSING).any():
                continue
            t = decoy_coaccept(p, alpha=alpha).select("judge_a", "judge_b", pl.col("lift").alias("decoy_lift"),
                                                       pl.col("q_value").alias("decoy_q"), pl.col("flagged").alias("decoy_flag"))
        elif name == "bvr":
            t = bvr(p, alpha=alpha, n_boot=n_boot, seed=seed, fit=f).select(
                "judge_a", "judge_b", "bvr", pl.col("q_value").alias("bvr_q"), pl.col("flagged").alias("bvr_flag"))
        elif name == "copy":
            t = copy_detect(p, fit=f, post=post).select("judge_a", "judge_b", pl.col("log_bf").alias("copy_log_bf"),
                                             "copier", pl.col("flagged").alias("copy_flag"))
        elif name == "structure":
            t = structure(p).select("judge_a", "judge_b", pl.col("strength").alias("structure_strength"),
                                    pl.col("flagged").alias("structure_flag"))
        else:
            raise ValueError(f"unknown detector {name!r}; choose from {DETECTORS}")
        if t.height:
            base = base.join(t, on=["judge_a", "judge_b"], how="left")
            flags.append(f"{'decoy' if name == 'decoy' else name}_flag")
    if not flags:
        return base.with_columns(pl.lit(False).alias("flagged"))
    cols = [pl.col(c).fill_null(False) for c in flags]
    n_flags = pl.sum_horizontal([c.cast(pl.Int32) for c in cols])
    if combine == "any":
        rule = pl.any_horizontal(cols)
    elif combine == "two":
        rule = n_flags >= 2
    elif combine in COMBINE:
        dec = pl.col("decoy_flag").fill_null(False) if "decoy_flag" in flags else pl.lit(False)
        cop = pl.col("copy_flag").fill_null(False) if "copy_flag" in flags else pl.lit(False)
        rule = {"decoy": dec, "decoy_or_two": dec | (n_flags >= 2), "decoy_or_copy": dec | cop}[combine]
    else:
        raise ValueError(f"combine must be one of {('any', 'two') + COMBINE}")
    return base.with_columns(n_flags.alias("n_flags"), rule.alias("flagged"))


def groups(pairs: pl.DataFrame, flag: str = "flagged") -> list[list[str]]:
    """Connected groups of judges linked by flagged pairs (each group is one 'echo')."""
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, f in pairs.select("judge_a", "judge_b", flag).iter_rows():
        find(a), find(b)
        if f:
            parent[find(a)] = find(b)
    out: dict[str, list[str]] = {}
    for x in parent:
        out.setdefault(find(x), []).append(x)
    return sorted((sorted(g) for g in out.values() if len(g) > 1), key=lambda g: (-len(g), g))
