"""Fuse judges' votes without counting echoes twice.

    fuse(votes)   1. fit Dawid-Skene with decoys (and any checked items) clamped to their truth;
                  2. find dependent pairs (detect.py) and join them into groups;
                  3. refit with each group as ONE judge.

Two ways to make a group one judge:

    joint       the group's vote pattern is one vote with up to 3^k values (approve / reject /
                no vote per member), with its own confusion table. A rubber-stamper's "approve
                because the agent approved" becomes the pattern (agent 1, analyst 1), which the
                model learns is worth about one vote, while (agent 1, analyst 0) - the analyst
                overruling the agent - keeps its full weight. Groups larger than `max_joint`
                use the count of approvals instead (coarser).
    downweight  every member keeps its own table but its vote counts 1/size of the group.

Clamping decoys and checked items is the anchor: it tells the model what wrong looks like
without trusting the majority, which is what stops a large correlated block from being
learned as the truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from . import ds
from .detect import detect as _detect
from .detect import groups as _groups
from .data import MISSING, Panel, as_panel

STRATEGIES = ("joint", "downweight", "none")


@dataclass
class FuseResult:
    items: pl.DataFrame                  # item_id, p_right, verdict (1 right / 0 wrong), is_decoy, known
    groups: list[list[str]]
    pairs: pl.DataFrame | None           # detection table (None when groups were given)
    fit: ds.DSFit
    base: ds.DSFit
    notes: list[str] = field(default_factory=list)


def _columns(p: Panel, groups: list[list[str]], strategy: str, max_joint: int):
    idx = {j: k for k, j in enumerate(p.judges)}
    grouped = {j for g in groups for j in g}
    cols, weights, names = [], [], []
    for j in p.judges:
        if j not in grouped or strategy == "none":
            cols.append(p.V[:, idx[j]].astype(np.int16))
            weights.append(1.0)
            names.append(j)
    if strategy == "none":
        return np.stack(cols, 1), np.array(weights), names
    for g in groups:
        G = p.V[:, [idx[j] for j in g]].astype(np.int16)
        if strategy == "downweight":
            for k, j in enumerate(g):
                cols.append(G[:, k])
                weights.append(1.0 / len(g))
                names.append(j)
            continue
        none = (G == MISSING).all(1)
        if len(g) <= max_joint:
            code = ((G + 1) * (3 ** np.arange(len(g)))).sum(1)  # 0 no vote, 1 reject, 2 approve
        else:
            code = np.where(G == 1, 1, 0).sum(1)
        cols.append(np.where(none, MISSING, code).astype(np.int16))
        weights.append(1.0)
        names.append("+".join(g))
    return np.stack(cols, 1), np.array(weights), names


def heldout_loss(p: Panel, known: np.ndarray, groups, strategy: str = "joint", max_joint: int = 4,
                 folds: int = 2, seed: int = 0) -> float:
    """Mean log-loss on known items (decoys, checked links) left out of the anchor, over folds.
    A grouping that sends the model the wrong way (calls decoys right) scores badly."""
    idx = np.nonzero(known != MISSING)[0]
    if len(idx) < 2 * folds:
        return float("nan")
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(idx)) % folds
    X, w, _ = _columns(p, groups, strategy, max_joint)
    loss = []
    for k in range(folds):
        kn = known.copy()
        out = idx[fold == k]
        kn[out] = MISSING
        f = ds.fit(X, kn, weights=w)
        pr = np.clip(f.post[out], 1e-4, 1 - 1e-4)
        y = known[out]
        loss.append(-np.mean(y * np.log(pr) + (1 - y) * np.log(1 - pr)))
    return float(np.mean(loss))


def fuse(votes, gold=None, *, strategy: str = "joint", groups: list[list[str]] | None = None,
         detectors=None, use_known: bool = True, alpha: float = 0.1, max_joint: int = 4,
         combine=None, rounds: int = 3, select: bool = False, n_boot: int = 99, seed: int = 0) -> FuseResult:
    """Dependence-aware fusion. Pass `groups` to skip detection (e.g. agents you know share a
    base model, or an analyst you know reviews an agent's output).

    rounds: detection is repeated with the truth from the previous round's fused model. A block
    of judges that is the majority drags the first fit toward its own answers, so in round one
    the honest judges can look like the odd ones out; once the block is merged, the second round
    sees it for what it is.

    detectors / combine: which tests run and how they are combined, per round (the last
    repeats); see detect(). With decoys or checked links the default trusts only the decoy test
    at first (it needs no model), then adds copy detection once a better truth is available.
    With neither, the default flags a pair only when copy detection and the learned structure
    both point at it, because each alone gives false alarms there.
    select: among the groupings the rounds produced (and none), keep the one whose fused model
    best predicts decoys and checked links held out of the anchor. Guards against a round that
    flips the model. Needs at least 10 known items."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    p = as_panel(votes, gold)
    known = p.known if use_known else np.full(p.n_items, MISSING, np.int8)
    q = p if use_known else p.without_known()
    notes = []
    if use_known and not (known != MISSING).any():
        notes.append("No decoys or checked items: nothing anchors the model, so a large block of judges that "
                     "err together can still be learned as the truth.")
    base = ds.fit(p.V, known)
    pairs = None
    anchored = bool((known != MISSING).any())
    if detectors is None:
        detectors = ("decoy", "copy") if anchored else ("copy", "structure")
        if combine is None:
            combine = ("decoy", "decoy_or_copy") if anchored else "two"
    if combine is None:
        combine = ("decoy", "decoy_or_copy")
    if groups is None:
        dets = tuple(d for d in detectors if d != "decoy" or anchored)
        post = None
        groups = []
        plan = [combine] if isinstance(combine, str) else list(combine)
        cands = [[]]
        for r in range(max(1, rounds) if dets else 0):
            rule = plan[min(r, len(plan) - 1)]
            if rule.startswith("decoy") and "decoy" not in dets:
                rule = "any" if rule == "decoy" else ("two" if rule == "decoy_or_two" else "any")
            pairs = _detect(q, methods=dets, alpha=alpha, n_boot=n_boot, seed=seed, post=post, combine=rule)
            groups = _groups(pairs)
            if groups not in cands:
                cands.append(groups)
            X, w, _ = _columns(p, groups, strategy, max_joint)
            post = ds.fit(X, known, init=base.post, weights=w).post
        if select and len(cands) > 1 and (known != MISSING).sum() >= 10:
            scores = [heldout_loss(p, known, g, strategy, max_joint, seed=seed) for g in cands]
            best = int(np.nanargmin(scores))
            if cands[best] != groups:
                notes.append(f"Kept the grouping from an earlier round: it fits the held-out decoys and checked "
                             f"links better ({scores[best]:.3f} vs {scores[cands.index(groups)]:.3f} log-loss).")
            groups = cands[best]
    X, w, _ = _columns(p, groups, strategy, max_joint)
    f = ds.fit(X, known, init=base.post, weights=w)
    items = pl.DataFrame({"item_id": p.items, "p_right": f.post, "verdict": f.predict().astype(np.int64),
                          "is_decoy": p.decoy, "known": p.known.astype(np.int64)})
    return FuseResult(items=items, groups=groups, pairs=pairs, fit=f, base=base, notes=notes)


def dawid_skene(votes, gold=None, *, use_known: bool = False) -> pl.DataFrame:
    """Plain Dawid-Skene (the independence baseline). item_id, p_right."""
    p = as_panel(votes, gold)
    known = p.known if use_known else np.full(p.n_items, MISSING, np.int8)
    f = ds.fit(p.V, known)
    return pl.DataFrame({"item_id": p.items, "p_right": f.post})
