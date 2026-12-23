"""A glass-box combiner for the wrong-link evidence, trained on decoys from the mapping itself.

The fixed weak-link score adds text evidence and mapping evidence with weights set once, on two
corpus pairs. Which evidence works depends on the pair: on near-copies (NIST 800-171 -> 800-53)
the words decide; on threat-to-control or vulnerability-to-technique mappings the words barely
help and a look-alike wrong link reads *better* than a real one, while the shape of the mapping
still gives it away. No fixed blend is right for both.

`DecoyGAM` learns the blend per corpus pair, with no labels:

  1. Decoys. Copies of the mapping with about 10% of the links swapped to a wrong target, a
     third each: drawn at random (careless errors), from the source's three most similar
     unlinked targets (look-alike errors), and from the three clauses on either side of the
     right target (a neighbouring provision in the same section). The swap happens inside the mapping, so a
     decoy's co-links, paths and reading order are measured the way a real error's would be.
  2. Evidence. Seven numbers per link, each oriented so that higher means "more like an error":
     similarity no better than chance, rank of the target, missing key terms, no co-link
     support, no two-step path support (personalised PageRank), out of reading order, and the
     source reading less like the target's other sources than like another target's (cohort).
  3. Fit. Logistic regression of decoy vs real link with every weight held >= 0 (more evidence
     of an error can never make a link look safer) and an L2 penalty, classes balanced. The
     real links include the mapping's own errors, so this is positive-unlabelled learning: the
     model learns what separates known errors from a mostly-correct mapping.

The result is a generalised additive model with linear shapes: one weight per evidence, read
straight off (`weights`), and every link's score splits exactly into per-evidence pushes
(lblkit.explain). The weights themselves are a finding: they say which evidence the mapping
supports and which it does not.

With shape="monotone" each evidence gets a curve instead of a weight: the column is cut at its
quartiles into ramps, clip((x - k_i) / (k_i+1 - k_i), 0, 1), and each ramp gets its own
non-negative weight, so the curve is piecewise linear, bends at the quartiles and never goes
down (InterpretML's EBM shape functions, with a monotonicity rule). Same fit, same exact
explanations (`contributions`, `curves`).

What it does not do: it cannot learn evidence that no decoy shows. If the mapping's real errors
look like neither random nor look-alike swaps (a systematic shift, say), the weights are tuned
for the wrong error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from . import natlog
from .context import colink_support, order_gap, ppr_support, source_cohort

EVIDENCE = ("chance", "rank", "missing", "context", "ppr", "order", "cohort")
AUTO_MARGIN = 0.02  # combine="auto" takes the learned score only if it tells decoys apart this much better


def fixed_from_evidence(lam: float, mu: float):
    """The fixed weak score (lblkit.gaps.core, no given score) as a function of evidence rows."""
    from .context import W_ORDER, W_TEXT
    from .core import WEAK_WEIGHTS

    def f(X: np.ndarray) -> np.ndarray:
        raw = WEAK_WEIGHTS["chance"] * X[:, 0] + WEAK_WEIGHTS["rank"] * X[:, 1] + WEAK_WEIGHTS["missing"] * X[:, 2]
        wc = (1 - lam) * raw + lam * (W_TEXT * raw + (1 - W_TEXT) * X[:, 3])
        return (1 - W_ORDER * mu) * wc + W_ORDER * mu * X[:, 5]
    return f
_RANK_SCALE = math.log1p(50)


def evidence_matrix(lt: pl.DataFrame) -> np.ndarray:
    """Link table (lblkit.gaps.core) -> one row per link, columns EVIDENCE, higher = more like an error."""
    n = lt.height
    col = lt["colink"].to_numpy().astype(float) if "colink" in lt.columns else np.full(n, np.nan)
    ppr = lt["ppr"].to_numpy().astype(float) if "ppr" in lt.columns else np.full(n, 0.5)
    og = lt["order_gap"].to_numpy().astype(float) if "order_gap" in lt.columns else np.full(n, 0.5)
    return np.column_stack([
        lt["chance"].to_numpy().astype(float),
        np.minimum(1.0, np.log1p(lt["rank_target"].to_numpy().astype(float)) / _RANK_SCALE),
        lt["missing_weight"].to_numpy().astype(float),
        1.0 - np.nan_to_num(col, nan=0.0),
        1.0 - ppr,
        np.nan_to_num(og, nan=0.5),
        lt["cohort"].to_numpy().astype(float) if "cohort" in lt.columns else np.full(n, 0.5),
    ])


def _text_evidence(ctx, pairs: list[tuple[str, str]]) -> np.ndarray:
    """chance, rank, missing for links that are not in the link table (the decoys)."""
    out = np.zeros((len(pairs), 3))
    for k, (s, t) in enumerate(pairs):
        i, j = ctx.s_index[s], ctx.t_index[t]
        cmp = natlog.compare(ctx.views_s[i], ctx.views_t[j], ctx.idf, ctx.svocab, ctx.tvocab)
        out[k] = (float(ctx.chance(np.array([ctx.S[i, j]]))[0]),
                  min(1.0, math.log1p(int(ctx.rank_t[i, j])) / _RANK_SCALE),
                  cmp["missing_weight"])
    return out


def swap_decoys(ctx, pairs: list[tuple[str, str]], rng: np.random.Generator, frac: float = 0.1,
                near_k: int = 3, kinds: tuple[str, ...] = ("random", "near", "next")) -> np.ndarray:
    """Evidence rows for decoy links: about `frac` of the mapping's links swapped to a wrong
    target (in turn random, look-alike and neighbouring), measured inside the swapped mapping."""
    linked: dict[str, set[str]] = {}
    for s, t in pairs:
        linked.setdefault(s, set()).add(t)
    n = min(len(pairs), max(3, int(round(frac * len(pairs)))))
    idx = rng.choice(len(pairs), n, replace=False)
    new = list(pairs)
    dec_pos = []
    for k, p in enumerate(idx):
        s, t0 = pairs[p]
        kind = kinds[k % len(kinds)]
        if kind == "near":  # look-alike: one of the source's most similar unlinked targets
            order = np.argsort(-getattr(ctx, "S_cand", ctx.S)[ctx.s_index[s]], kind="stable")[: near_k + len(linked[s])]
            Sc = getattr(ctx, "S_cand", ctx.S)[ctx.s_index[s]]
            pool = [ctx.tid[j] for j in order if ctx.tid[j] not in linked[s] and np.isfinite(Sc[j])][:near_k]
        elif kind == "next":  # neighbour: a target a few clauses from the right one (same section)
            j0 = ctx.t_index[t0]
            pool = [ctx.tid[j] for j in range(max(0, j0 - near_k), min(len(ctx.tid), j0 + near_k + 1))
                    if ctx.tid[j] not in linked[s]]
        else:  # careless: any target
            pool = [ctx.tid[j] for j in rng.choice(len(ctx.tid), min(20, len(ctx.tid)), replace=False)
                    if ctx.tid[j] not in linked[s]]
        if not pool:
            continue
        new[p] = (s, pool[int(rng.integers(len(pool)))])
        dec_pos.append(p)
    dec = list(dict.fromkeys(new[p] for p in dec_pos))
    new = list(dict.fromkeys(new))  # two swaps can land on the same link; keep one
    pos = {pq: k for k, pq in enumerate(new)}
    which = [pos[d] for d in dec]
    text = _text_evidence(ctx, dec)
    col, _ = colink_support(new)
    og = order_gap(new, ctx.s_index, ctx.t_index)
    ppr = ppr_support(new, which=which)
    coh = source_cohort(new, ctx.SS, ctx.s_index, which=which)[which]
    return np.column_stack([text, 1.0 - np.nan_to_num(col[which], nan=0.0), 1.0 - ppr, og[which], coh])


SHAPE_KNOTS = (0.0, 0.25, 0.5, 0.75, 1.0)  # quantiles of the pooled evidence where a shape may bend


def shape_knots(X: np.ndarray, qs=SHAPE_KNOTS) -> list[np.ndarray]:
    """Per evidence column, the distinct quantiles where its shape function may change slope."""
    out = []
    for c in range(X.shape[1]):
        k = np.unique(np.quantile(X[:, c], qs))
        out.append(k if len(k) >= 2 else np.array([k[0] - 0.5, k[0] + 0.5]))
    return out


def ramps(X: np.ndarray, knots: list[np.ndarray]) -> tuple[np.ndarray, list[int]]:
    """Expand each column into ramps clip((x - k_i) / (k_i+1 - k_i), 0, 1). Non-negative weights on
    the ramps make a non-decreasing, piecewise-linear shape per column. Returns the expanded
    matrix and, per expanded column, the evidence column it came from."""
    cols, owner = [], []
    for c, k in enumerate(knots):
        for a, b in zip(k[:-1], k[1:]):
            cols.append(np.clip((X[:, c] - a) / (b - a), 0.0, 1.0))
            owner.append(c)
    return np.column_stack(cols), owner


def fit_nonneg_logistic(X: np.ndarray, y: np.ndarray, l2: float = 0.01, iters: int = 3000, lr: float = 0.5):
    """Class-balanced logistic regression with weights >= 0, by projected gradient descent on
    standardised columns. Returns (weights on the raw columns, intercept)."""
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    Z = (X - mu) / sd
    w = np.zeros(Z.shape[1])
    b = 0.0
    ybar = float(np.clip(y.mean(), 1e-9, 1 - 1e-9))
    cw = np.where(y == 1, 0.5 / ybar, 0.5 / (1 - ybar))
    n = len(y)
    for _ in range(iters):
        z = np.clip(Z @ w + b, -30, 30)
        g = cw * (1.0 / (1.0 + np.exp(-z)) - y)
        w = np.maximum(0.0, w - lr * (Z.T @ g / n + l2 * w))
        b -= lr * float(g.mean())
    wr = w / sd
    return wr, float(b - wr @ mu)


@dataclass
class DecoyGAM:
    """Fit on one mapping (`fit(ctx, link_table)`), then `logit` / `prob` for its links."""

    rounds: int | None = None   # None: enough rounds for ~400 decoys, between 2 and 10
    frac: float = 0.1
    near_k: int = 3
    l2: float = 0.01
    seed: int = 0
    weights: dict[str, float] = field(default_factory=dict)
    intercept: float = 0.0
    n_decoys: int = 0

    decoy_auc: dict[str, float] = field(default_factory=dict)
    weights_ci: dict[str, tuple[float, float]] = field(default_factory=dict)
    boot: int = 40  # bootstrap refits for the weights' 90% intervals (0: none)
    shape: str = "linear"  # "monotone": one bendable, never-decreasing curve per evidence (EBM-style)
    knots: list = field(default_factory=list)
    ramp_weights: np.ndarray | None = None

    def _basis(self, X: np.ndarray) -> np.ndarray:
        if self.shape != "monotone":
            return X
        return ramps(X, self.knots)[0]

    def fit(self, ctx, lt: pl.DataFrame, fixed_score=None) -> "DecoyGAM":
        """Fit on the mapping's links and decoys swapped into it. With `fixed_score` (a function
        from evidence rows to the fixed score), also measure, on held-out halves, how well each
        score tells decoys from the mapping's links (`decoy_auc`), which combine="auto" uses."""
        pairs = list(zip(lt["source_id"].to_list(), lt["target_id"].to_list()))
        Xr = evidence_matrix(lt)
        rounds = self.rounds or int(min(10, max(2, math.ceil(400 / max(1.0, self.frac * len(pairs))))))
        rng = np.random.default_rng(self.seed)
        parts = [swap_decoys(ctx, pairs, rng, self.frac, self.near_k) for _ in range(rounds)]
        Xd = np.vstack(parts)
        X = np.vstack([Xr, Xd])
        y = np.r_[np.zeros(len(Xr)), np.ones(len(Xd))]
        if self.shape == "monotone":
            self.knots = shape_knots(X)
        w, b = fit_nonneg_logistic(self._basis(X), y, self.l2)
        self.ramp_weights = w
        self.weights = dict(zip(EVIDENCE, map(float, self._per_evidence(w))))
        self.intercept = b
        self.n_decoys = len(Xd)
        if self.boot:
            # resample links and decoys (each group on its own) and refit: how much would each
            # weight move with another draw of the same mapping and decoys?
            nr, nd = len(Xr), len(Xd)
            W = []
            brng = np.random.default_rng(self.seed + 104729)  # own stream: the auto choice below must not move
            for _ in range(self.boot):
                ir, idd = brng.integers(0, nr, nr), brng.integers(0, nd, nd)
                wb, _ = fit_nonneg_logistic(self._basis(np.vstack([Xr[ir], Xd[idd]])), y, self.l2, iters=800)
                W.append(self._per_evidence(wb))
            lo, hi = np.percentile(np.array(W), [5, 95], axis=0)
            self.weights_ci = {e: (float(a), float(c)) for e, a, c in zip(EVIDENCE, lo, hi)}
        if fixed_score is not None:
            self.decoy_auc = self._crossfit(Xr, parts, fixed_score, rng)
        return self

    def _crossfit(self, Xr, parts, fixed_score, rng) -> dict[str, float]:
        """Two-fold: fit on half the links and half the decoy rounds, score the other halves."""
        from .calibrate import auc

        half = rng.permutation(len(Xr)) < len(Xr) // 2
        rd = np.arange(len(parts)) % 2 == 0
        learned, fixed = [], []
        for fold in (0, 1):
            tr_r, te_r = (half, ~half) if fold == 0 else (~half, half)
            tr_d = np.vstack([p for p, k in zip(parts, rd) if k == (fold == 0)] or [np.zeros((0, Xr.shape[1]))])
            te_d = np.vstack([p for p, k in zip(parts, rd) if k != (fold == 0)] or [np.zeros((0, Xr.shape[1]))])
            if not len(tr_d) or not len(te_d):
                continue
            w, b = fit_nonneg_logistic(self._basis(np.vstack([Xr[tr_r], tr_d])), np.r_[np.zeros(tr_r.sum()), np.ones(len(tr_d))], self.l2)
            Xte = np.vstack([Xr[te_r], te_d])
            yte = np.r_[np.zeros(te_r.sum()), np.ones(len(te_d))]
            learned.append(auc(self._basis(Xte) @ w + b, yte))
            fixed.append(auc(fixed_score(Xte), yte))
        return {"learned": float(np.mean(learned)) if learned else float("nan"),
                "fixed": float(np.mean(fixed)) if fixed else float("nan")}

    def _per_evidence(self, w: np.ndarray) -> np.ndarray:
        """Ramp weights -> one number per evidence: its shape's full rise (linear: the weight)."""
        if self.shape != "monotone":
            return w
        owner = ramps(np.zeros((1, len(self.knots))), self.knots)[1]
        return np.bincount(owner, weights=w, minlength=len(self.knots))

    def contributions(self, X: np.ndarray) -> np.ndarray:
        """Per link and evidence, that evidence's push on the logit (rows sum to logit - intercept)."""
        if self.shape != "monotone":
            return X * np.array([self.weights[e] for e in EVIDENCE])
        Phi, owner = ramps(X, self.knots)
        out = np.zeros_like(X, dtype=float)
        for c in range(X.shape[1]):
            m = np.array(owner) == c
            out[:, c] = Phi[:, m] @ self.ramp_weights[m]
        return out

    def curves(self) -> dict[str, list[list[float]]]:
        """Each evidence's learned curve as its bend points [[evidence, contribution], ...]
        (straight lines between them, flat outside)."""
        out = {}
        if self.shape != "monotone":
            return out
        for c, e in enumerate(EVIDENCE):
            X = np.zeros((len(self.knots[c]), len(EVIDENCE)))
            X[:, c] = self.knots[c]
            out[e] = [[round(float(a), 4), round(float(b), 4)] for a, b in zip(self.knots[c], self.contributions(X)[:, c])]
        return out

    def logit(self, lt: pl.DataFrame) -> np.ndarray:
        return self.contributions(evidence_matrix(lt)).sum(1) + self.intercept

    def prob(self, lt: pl.DataFrame) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(self.logit(lt), -30, 30)))
