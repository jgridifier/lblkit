"""Calibration that travels: honest wrong-link probabilities on a corpus pair nobody labelled.

Why calibration fitted on one pair fails on another: wrong links look much the same in every
pair (a wrong link reads like a random pair of clauses), but right links do not (NIST 800-171
and 800-53 share drafters and wording; EU and CFTC margin rules do not). A calibrator fitted
on NIST learns that "right links look very similar" and calls most right EU-CFTC links wrong.

So model only the side that is stable, and model it inside the pair itself:

    decoys        known-wrong links made on the spot: add a few links from a source to a target
                  it does not link, score them with the same pipeline (same similarity, same
                  mapping context). Their scores show what a wrong link looks like *in this
                  pair*. This is the target-decoy idea from proteomics (Elias & Gygi 2007).
    two groups    the mapping's links are a mixture: pi0 of them wrong (look like decoys), the
                  rest right (unknown shape). Storey's estimator (Schweder & Spjotvoll 1982,
                  Storey 2002) gives pi0 from the links that look most decoy-like; a monotone
                  density ratio (isotonic regression, the pool-adjacent-violators fit) gives
                  P(wrong | score) = pi0 * f_decoy(score) / f_links(score) (Efron's local
                  false discovery rate, 2001).
    confirm       the links that look least like decoys, chosen so that the expected share of
                  wrong links among them stays under alpha (Benjamini-Hochberg on decoy
                  p-values, or the running mean of P(wrong)).

No labels are needed. When a reviewer has checked a few links, `recalibrate` bends the decoy
probability to them (two-parameter logistic, shrunk toward no change), and `ppi_mean` turns
the checked links plus the model into an error-rate estimate with a valid interval
(prediction-powered inference, Angelopoulos et al. 2023).

The assumption to keep in mind: decoys must look like the wrong links you have. Random
decoys model careless wrong links (a wrong paragraph number, a copy-paste slip). They do
not model near-misses (the right section, the wrong paragraph); `kind="near"` draws decoys
from each source's most similar unlinked targets, which is harsher. The eval reports both.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..gaps.calibrate import _kernel_pav, benjamini_hochberg

DECOY_KINDS = ("random", "near", "mixed")


# ============================================================================= decoys


def make_decoys(pairs, tids, rng: np.random.Generator, n: int, kind: str = "random", S=None, s_index=None,
                near_k: int = 10) -> list[tuple[str, str]]:
    """n decoy links (source, target) with target not linked to source.

    random  target drawn uniformly from the source's unlinked targets
    near    target drawn from the source's `near_k` most similar unlinked targets (needs S)
    mixed   half of each
    """
    if kind not in DECOY_KINDS:
        raise ValueError(f"kind must be one of {DECOY_KINDS}")
    linked: dict[str, set[str]] = {}
    for s, t in pairs:
        linked.setdefault(s, set()).add(t)
    srcs = [s for s, _ in pairs]  # draw sources as often as they link: decoys share the links' source mix
    tid_arr = np.asarray(tids)
    out = []
    for k in range(n):
        s = srcs[int(rng.integers(len(srcs)))]
        use_near = kind == "near" or (kind == "mixed" and k % 2 == 1)
        if use_near:
            if S is None or s_index is None:
                raise ValueError("near decoys need the similarity matrix")
            order = np.argsort(-S[s_index[s]], kind="stable")
            row = S[s_index[s]]
            pool = [tids[j] for j in order[: near_k + len(linked[s])]
                    if tids[j] not in linked[s] and np.isfinite(row[j])][:near_k]  # -inf: a stub, never a decoy
            if not pool:
                continue
            t = pool[int(rng.integers(len(pool)))]
        else:
            for _ in range(50):
                t = str(tid_arr[int(rng.integers(len(tid_arr)))])
                if t not in linked[s]:
                    break
            else:
                continue
        out.append((s, t))
    return out


# ============================================================================= two-groups model


def _kernel_isotonic_fit(x: np.ndarray, y: np.ndarray, w: np.ndarray):
    """Non-decreasing least-squares fit of y on x (weights w). Returns (knots, values)."""
    order = np.argsort(x, kind="mergesort")
    xs, ys, ws = x[order], y[order], w[order]
    ux, inv = np.unique(xs, return_inverse=True)
    sw = np.bincount(inv, weights=ws)
    sy = np.bincount(inv, weights=ws * ys)
    vals = _kernel_pav(sy / sw, sw)
    return ux, vals


def _step_predict(knots: np.ndarray, vals: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluate an isotonic fit at x by linear interpolation between knots (flat outside)."""
    return np.interp(np.asarray(x, dtype=np.float64), knots, vals)


def storey_pi0(p: np.ndarray, lam: float = 0.5) -> float:
    """Share of null (here: wrong) items: the p-values above lam come almost only from nulls,
    which are spread evenly, so pi0 ~ share(p > lam) / (1 - lam). Schweder & Spjotvoll 1982,
    Storey 2002. (The bootstrap choice of lam was tried and was no better on the eval.)"""
    p = np.asarray(p, dtype=np.float64)
    n = len(p)
    if n == 0:
        return 1.0
    return float(np.clip(np.mean(p > lam) / (1 - lam), 1.0 / n, 1.0))


@dataclass
class TwoGroups:
    """Two-groups model of a mapping's links against decoys (higher score = more likely wrong).

    fit(link_scores, decoy_scores); then
      pi0                estimated share of wrong links in the mapping
      predict(scores)    P(wrong | score), non-decreasing in the score
      pvalues(scores)    decoy p-values: small = looks unlike a wrong link
      confirmed(alpha)   mask of links kept as right with expected wrong share <= alpha
    """

    pi0: float = float("nan")
    knots: np.ndarray = field(default=None, repr=False)
    ratio: np.ndarray = field(default=None, repr=False)
    decoys: np.ndarray = field(default=None, repr=False)
    links: np.ndarray = field(default=None, repr=False)
    pi0_override: float | None = None
    separation: float = float("nan")

    def fit(self, link_scores, decoy_scores) -> "TwoGroups":
        x = np.asarray(link_scores, dtype=np.float64)
        d = np.sort(np.asarray(decoy_scores, dtype=np.float64))
        if len(x) < 5 or len(d) < 20:
            raise ValueError("need at least 5 links and 20 decoys")
        self.links, self.decoys = x, d
        self.pi0 = float(self.pi0_override) if self.pi0_override is not None else storey_pi0(self.pvalues(x))
        # density ratio f_decoy / f_links by a monotone classifier: decoy (1) vs link (0),
        # weighted so both groups count equally; ratio = c / (1 - c)
        z = np.concatenate([np.ones(len(d)), np.zeros(len(x))])
        s = np.concatenate([d, x])
        w = np.concatenate([np.full(len(d), 0.5 / len(d)), np.full(len(x), 0.5 / len(x))])
        knots, c = _kernel_isotonic_fit(s, z, w)
        c = np.clip(c, 1e-6, 1 - 1e-6)
        self.knots, self.ratio = knots, c / (1 - c)
        # how far the links sit from the decoys: AUC of decoy vs link scores (0.5 = no gap)
        from ..gaps.calibrate import auc as _auc
        self.separation = float(_auc(s, z.astype(bool)))
        return self

    def diagnose(self) -> list[str]:
        """Plain warnings when the model's assumption looks shaky on this pair."""
        out = []
        if self.separation < 0.85:
            out.append(f"links and decoys overlap (separation {self.separation:.2f}): right links here are often "
                       "barely more similar than random pairs, so P(wrong) runs high; check a sample by hand")
        if self.pi0 > 0.3:
            out.append(f"about {100 * self.pi0:.0f}% of links look like decoys; either the mapping is poor or its right "
                       "links are hard to tell from random pairs; check a sample by hand")
        return out

    def predict(self, scores) -> np.ndarray:
        r = _step_predict(self.knots, self.ratio, scores)
        return np.clip(self.pi0 * r, 0.0, 1.0)

    def pvalues(self, scores) -> np.ndarray:
        """p = P(decoy scores at most this low). Uniform for links that behave like decoys."""
        s = np.asarray(scores, dtype=np.float64)
        le = np.searchsorted(self.decoys, s, side="right")
        return (1.0 + le) / (len(self.decoys) + 1.0)

    def confirmed(self, alpha: float = 0.1, scores=None, rule: str = "bh") -> np.ndarray:
        """Links kept as right. rule="bh": Benjamini-Hochberg on decoy p-values (valid when wrong
        links score like decoys); rule="lfdr": largest set, lowest P(wrong) first, whose mean
        P(wrong) is <= alpha (valid when the probabilities are calibrated)."""
        s = self.links if scores is None else np.asarray(scores, dtype=np.float64)
        if rule == "bh":
            return benjamini_hochberg(self.pvalues(s)) * self.pi0 <= alpha  # Storey's adaptive BH
        return confirm_by_mean(self.predict(s), alpha)


def confirm_by_mean(p_wrong, alpha: float = 0.1) -> np.ndarray:
    """Largest set, lowest P(wrong) first, whose average P(wrong) stays <= alpha."""
    p = np.asarray(p_wrong, dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    run = np.cumsum(p[order]) / np.arange(1, len(p) + 1)
    k = int(np.max(np.flatnonzero(run <= alpha)) + 1) if np.any(run <= alpha) else 0
    out = np.zeros(len(p), dtype=bool)
    out[order[:k]] = True
    return out


# ============================================================================= few labels


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def recalibrate(prob, labels, prior_strength: float = 4.0):
    """Bend probabilities to a handful of checked links: fit logit(q) = a + b * logit(p) with a
    Gaussian prior pulling (a, b) toward (0, 1), so 10 labels nudge and 200 labels decide.
    Returns a function p -> q. labels: 1 = wrong."""
    x = _logit(prob)
    y = np.asarray(labels, dtype=np.float64)
    w = np.array([0.0, 1.0])
    prior = np.array([0.0, 1.0])
    lam = prior_strength
    for _ in range(50):
        z = np.clip(w[0] + w[1] * x, -30, 30)
        q = 1 / (1 + np.exp(-z))
        W = q * (1 - q) + 1e-9
        X = np.column_stack([np.ones_like(x), x])
        H = X.T @ (X * W[:, None]) + lam * np.eye(2)
        g = X.T @ (q - y) + lam * (w - prior)
        step = np.linalg.solve(H, g)
        w = w - step
        if np.abs(step).max() < 1e-8:
            break

    def f(p):
        z = np.clip(w[0] + w[1] * _logit(p), -30, 30)
        return 1 / (1 + np.exp(-z))

    f.params = (float(w[0]), float(w[1]))  # type: ignore[attr-defined]
    return f


def ppi_mean(pred_unlabelled, pred_labelled, labels, alpha: float = 0.05) -> tuple[float, float, float]:
    """Prediction-powered estimate of a mean (here: the share of wrong links) with a (1 - alpha)
    interval. The model's predictions on every link carry the estimate; the checked links
    correct its bias. Valid whatever the model's quality; narrower when the model is good."""
    fu = np.asarray(pred_unlabelled, dtype=np.float64)
    fl = np.asarray(pred_labelled, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    n, N = len(y), len(fu)
    rect = y - fl
    est = fu.mean() + rect.mean()
    se = math.sqrt(fu.var(ddof=1) / N + rect.var(ddof=1) / n) if n > 1 else float("inf")
    zq = _norm_ppf(1 - alpha / 2)
    return float(est), float(est - zq * se), float(est + zq * se)


def classical_mean(labels, alpha: float = 0.05) -> tuple[float, float, float]:
    """Wilson interval from the checked links alone (what you get without the model)."""
    y = np.asarray(labels, dtype=np.float64)
    n = len(y)
    if n == 0:
        return float("nan"), 0.0, 1.0
    p = y.mean()
    z = _norm_ppf(1 - alpha / 2)
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(p), float(max(0.0, c - h)), float(min(1.0, c + h))


def _norm_ppf(q: float) -> float:
    """Standard normal quantile (Acklam's rational approximation; |error| < 1.2e-9)."""
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02,
         -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01,
         -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00,
         4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    lo, hi = 0.02425, 1 - 0.02425
    if q < lo:
        t = math.sqrt(-2 * math.log(q))
        return (((((c[0] * t + c[1]) * t + c[2]) * t + c[3]) * t + c[4]) * t + c[5]) / \
            ((((d[0] * t + d[1]) * t + d[2]) * t + d[3]) * t + 1)
    if q > hi:
        return -_norm_ppf(1 - q)
    t = q - 0.5
    r = t * t
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * t / \
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


# ============================================================================= prior shift (control)


def saerens_prior(prob, train_prior: float, iters: int = 200) -> tuple[np.ndarray, float]:
    """Saerens, Latinne & Decaestecker (2002): re-weight a fitted P(wrong) to the prior of an
    unlabelled set by EM. Fixes a change in how many links are wrong, not in what right links
    look like. Returns (adjusted probabilities, new prior)."""
    p = np.clip(np.asarray(prob, dtype=np.float64), 1e-6, 1 - 1e-6)
    pi_old, pi = train_prior, float(np.mean(p))
    for _ in range(iters):
        num = pi / pi_old * p
        q = num / (num + (1 - pi) / (1 - pi_old) * (1 - p))
        new = float(q.mean())
        if abs(new - pi) < 1e-8:
            break
        pi = new
    num = pi / pi_old * p
    return num / (num + (1 - pi) / (1 - pi_old) * (1 - p)), pi
