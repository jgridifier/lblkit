"""Confidence intervals, chance baselines and the pass gate.

Every number on the scoreboard comes with a 95% bootstrap interval over test cases (cases
pooled across seeds, 1,000 resamples, percentile method) and the score a method with no
information would get. A cell passes its gate only when the LOWER end of its interval clears
the gate (or the UPPER end, for error rates): a lucky run cannot pass.
"""

from __future__ import annotations

from math import comb

import numpy as np

from lblkit.gaps.calibrate import auc as _auc

N_BOOT = 1000


def mean_ci(x, seed: int = 0, n_boot: int = N_BOOT) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    boots = x[idx].mean(axis=1)
    return float(x.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def auc_ci(scores, labels, seed: int = 0, n_boot: int = N_BOOT) -> tuple[float, float, float]:
    """AUC (labels True = the case to flag) with a stratified bootstrap."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    if y.all() or not y.any():
        return float("nan"), float("nan"), float("nan")
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
        boots.append(_auc(s[i], y[i]))
    return float(_auc(s, y)), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def ratio_ci(num, den, seed: int = 0, n_boot: int = N_BOOT) -> tuple[float, float, float]:
    """sum(num) / sum(den) over cases (precision, FDP, per-100 rates) with a case bootstrap."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    if den.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, num.size, size=(n_boot, num.size))
    d = den[idx].sum(1)
    boots = np.where(d > 0, num[idx].sum(1) / np.maximum(d, 1e-12), np.nan)
    return float(num.sum() / den.sum()), float(np.nanquantile(boots, 0.025)), float(np.nanquantile(boots, 0.975))


def chance_hit_at_k(n_targets: int, n_good: int, k: int) -> float:
    """P(a random ranking puts at least one of n_good right targets in the top k)."""
    if n_good <= 0:
        return 0.0
    if n_targets - n_good < k:
        return 1.0
    return 1.0 - comb(n_targets - n_good, k) / comb(n_targets, k)


def chance_recall_at_k(n_targets: int, n_good: int, k: int) -> float:
    """Expected share of the right targets a random ranking puts in the top k."""
    return min(1.0, k / n_targets) if n_good else 0.0


# Gates: the score a method must clear (lower CI bound) for a cell to pass. Set on purpose
# above what the base tier reaches today in places, so the board shows what is not yet good
# enough rather than what is. "max" gates are error rates (upper CI bound must stay below).
GATES = {
    ("retrieve", "hit@3"): ("min", 0.80),
    ("retrieve", "recall@10"): ("min", 0.70),
    ("verify", "auc"): ("min", 0.90),
    ("uncovered", "auc"): ("min", 0.90),
    ("uncovered", "fdp"): ("max", 0.10),
    ("conflict", "balanced_acc"): ("min", 0.90),
    ("conflict", "false_alarm"): ("max", 0.05),
    ("direction", "accuracy"): ("min", 0.80),
    ("redline", "recall"): ("min", 0.95),
    ("redline", "kind_acc"): ("min", 0.90),
    ("redline", "spurious_per_100"): ("max", 1.0),
    ("recovery", "recall"): ("min", 0.90),
    ("recovery", "false_alarms_per_10k_words"): ("max", 5.0),
    ("split", "id_stability"): ("min", 0.95),
    ("split", "text_match"): ("min", 0.95),
    ("split", "id_correct"): ("min", 0.95),
    ("split", "spurious_per_100"): ("max", 1.0),
    ("verify", "ece"): ("max", 0.10),
}


def gate(component: str, metric: str, lo: float, hi: float):
    g = GATES.get((component, metric))
    if g is None or lo != lo:  # nan
        return None, None
    kind, v = g
    return (f"{'>=' if kind == 'min' else '<='} {v:g}", bool(lo >= v) if kind == "min" else bool(hi <= v))
