"""Gromov-Wasserstein: match two corpora by their *shape*, when their vectors share no coordinates.

Plain optimal transport needs one cost between every source and every target, so both corpora must
live in one vector space. Often they don't: the US side was embedded by one model and the EU side
by another, or one side is in another language, or one model has been retrained. Each space still
knows which of its own clauses are close to each other. Gromov-Wasserstein (Memoli 2011; entropic
solver of Peyre, Cuturi & Solomon 2016) finds the plan T that makes the two sets of internal
distances agree:

    min_T  sum_ijkl (C1[i, k] - C2[j, l])^2 T_ij T_kl          C1, C2: distances inside each side

so clause i goes to clause j when i's distances to the other sources match j's distances to where
those sources go. No cross-space cost is needed.

Pure GW is only defined up to the symmetries of each shape, and a corpus of a hundred clauses has
near-symmetries everywhere, so on its own it rarely finds the right target. What makes it work:

  anchors           a few known links (part of an existing mapping). Fused GW (Vayer et al. 2019)
                    adds a linear cost M built from them: each clause is described by its
                    similarities to its own side's anchors (relative representations, Moschella et
                    al. 2023), which *are* comparable across spaces. GW then refines that start
                    using every clause's relations, not just the anchors.
  semi-relaxed      the target side need not be covered (Vincent-Cuaz et al. 2022, semi-relaxed
                    GW): most of a large rulebook is unrelated to the source, and balanced GW would
                    force mass onto all of it. Here the target marginal is a soft KL penalty (tau).
  annealing         eps starts large (a smooth, nearly convex problem) and shrinks, which avoids
                    many of GW's poor local minima (as in deterministic annealing).
  local geometry    distances are shortest paths on a k-nearest-neighbour graph (Isomap; Tenenbaum
                    et al. 2000), so two clauses are far when no chain of close clauses joins them.
                    Raw cosine distances in high dimensions crowd together and carry little shape.

Every inner step is one entropic (unbalanced) OT solve through lblkit.ot.backend, so it runs on
the Rust kernels when lblkit_ot_rs is installed and on NumPy otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import backend


@dataclass
class GWConfig:
    alpha: float = 0.5        # weight of the GW (shape) term; 1 - alpha on the anchor cost M
    eps: float = 0.05         # final entropic regularisation, relative to the cost's spread
    eps_start: float = 1.0    # annealing starts here (relative) and shrinks geometrically to eps
    anneal_steps: int = 8
    outer: int = 30           # GW linearisation steps at the final eps
    tau: float = 0.5          # KL weight on the target marginal (inf = balanced, small = semi-relaxed)
    knn: int = 10             # k of the neighbour graph for the intra-space distances (0 = raw cosine distance)
    geometry: str = "geodesic"  # geodesic (Isomap shortest paths) | diffusion (Coifman-Lafon)
    tol: float = 1e-5
    backend: str = "auto"
    readout: str = "auto"     # plan: rank targets by the transport plan (targets compete for mass, a
                              # one-to-one prior); cost: by the final fused cost row by row (no competition);
                              # auto: cost when the anchor links share targets (see choose_readout)


# ----------------------------------------------------------------------------- geometry


def _unit(X):
    X = np.asarray(X, float)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def cosine_distance(X: np.ndarray) -> np.ndarray:
    U = _unit(X)
    D = 1.0 - np.clip(U @ U.T, -1.0, 1.0)
    np.fill_diagonal(D, 0.0)
    return np.maximum(D, 0.0)


def _kernel_geodesic(D: np.ndarray, k: int) -> np.ndarray:
    """Shortest-path (Isomap) distances on the symmetric k-NN graph of D, by Floyd-Warshall
    (n vectorised O(n^2) relaxations). Pairs in different components get 1.5 x the largest
    finite distance."""
    n = len(D)
    if k <= 0 or k >= n - 1:
        return D.copy()
    G = np.full((n, n), np.inf)
    nn = np.argsort(D, axis=1)[:, 1: k + 1]
    rows = np.repeat(np.arange(n), k)
    G[rows, nn.ravel()] = D[rows, nn.ravel()]
    G = np.minimum(G, G.T)
    np.fill_diagonal(G, 0.0)
    for m in range(n):
        np.minimum(G, G[:, m, None] + G[None, m, :], out=G)
    fin = np.isfinite(G)
    big = G[fin].max() if fin.any() else 1.0
    G[~fin] = 1.5 * big
    return G


def _kernel_diffusion(D: np.ndarray, k: int, t: float = 2.0) -> np.ndarray:
    """Diffusion distance (Coifman & Lafon 2006) on the symmetric k-NN graph of D.

    Two clauses are close when random walks from them spread over the same neighbourhoods: a
    chain of close clauses joins them. Like geodesic (Isomap) distance, but one eigendecomposition
    instead of all-pairs shortest paths, and smooth under noise."""
    n = len(D)
    if k <= 0 or k >= n - 1:
        return D.copy()
    nn = np.argsort(D, axis=1)[:, 1: k + 1]
    sig = np.median(D[np.arange(n)[:, None], nn]) + 1e-12
    W = np.zeros((n, n))
    rows = np.repeat(np.arange(n), k)
    W[rows, nn.ravel()] = np.exp(-(D[rows, nn.ravel()] / sig) ** 2)
    W = np.maximum(W, W.T)
    d = W.sum(1) + 1e-12
    S = W / np.sqrt(d[:, None] * d[None, :])
    lam, phi = np.linalg.eigh(S)
    o = np.argsort(-lam)
    lam, phi = lam[o], phi[:, o]
    psi = phi / np.sqrt(d)[:, None]          # right eigenvectors of the walk matrix
    keep = slice(1, None)                    # drop the constant eigenvector
    Z = psi[:, keep] * (np.clip(lam[keep], 0, None) ** t)
    sq = (Z**2).sum(1)
    E = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * Z @ Z.T, 0.0))
    np.fill_diagonal(E, 0.0)
    return E


def intra_distance(X: np.ndarray, knn: int = 10, geometry: str = "geodesic") -> np.ndarray:
    """Distances inside one space, scaled to mean 1 (so the two spaces' scales do not matter)."""
    D = cosine_distance(X)
    if knn:
        D = _kernel_diffusion(D, knn) if geometry == "diffusion" else _kernel_geodesic(D, knn)
    m = D[np.triu_indices(len(D), 1)].mean() if len(D) > 1 else 1.0
    return D / (m if m > 0 else 1.0)


def relative_cost(X: np.ndarray, Y: np.ndarray, anchors: list[tuple[int, int]]) -> np.ndarray:
    """Anchor cost: 1 - cosine between the clauses' similarity profiles to their own side's anchors
    (relative representations). Comparable across spaces because each anchor pair is the same
    meaning on both sides. Profiles are centred per anchor so a generic clause is not close to all."""
    if not anchors:
        return np.zeros((len(X), len(Y)))
    ai = np.array([a for a, _ in anchors])
    bj = np.array([b for _, b in anchors])
    Rx = _unit(X) @ _unit(X)[ai].T
    Ry = _unit(Y) @ _unit(Y)[bj].T
    Rx = Rx - Rx.mean(0, keepdims=True)
    Ry = Ry - Ry.mean(0, keepdims=True)
    return 1.0 - _unit(Rx) @ _unit(Ry).T


# ----------------------------------------------------------------------------- solver


def _kernel_gw_grad(C1: np.ndarray, C2: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Linearised square-loss GW cost at plan T: sum_kl (C1[i,k] - C2[j,l])^2 T_kl, using the plan's
    own marginals (so it is right for unbalanced plans too)."""
    p, q = T.sum(1), T.sum(0)
    return (C1**2 @ p)[:, None] + (C2**2 @ q)[None, :] - 2.0 * (C1 @ T @ C2.T)


def _scale(A):
    s = A.std()
    return A / s if s > 0 else A


@dataclass
class GWResult:
    plan: np.ndarray
    gw_cost: float
    iters: int
    converged: bool
    backend: str
    cost: np.ndarray | None = None   # the final linearised fused cost (alpha x GW gradient + (1 - alpha) x M)
    eps: float = 0.05
    readout: str = "plan"

    def similarity(self, readout: str | None = None) -> np.ndarray:
        """Each source row as a distribution over targets (higher = more alike).

        readout "plan" reads the transport plan, where targets compete for mass: right when the mapping
        is close to one-to-one. "cost" takes a row-wise softmax of the final fused cost, so a target
        many sources map to is not rationed: right when many sources share a target."""
        how = readout or self.readout
        if how == "cost" and self.cost is not None:
            Z = -(self.cost - self.cost.min(1, keepdims=True)) / max(self.eps, 1e-12)
            E = np.exp(Z)
            return E / E.sum(1, keepdims=True)
        r = self.plan.sum(1, keepdims=True)
        return np.divide(self.plan, r, out=np.zeros_like(self.plan), where=r > 0)


def fused_gw(C1: np.ndarray, C2: np.ndarray, M: np.ndarray | None = None, a=None, b=None,
             cfg: GWConfig | None = None, T0: np.ndarray | None = None) -> GWResult:
    """Entropic fused (semi-relaxed) Gromov-Wasserstein by successive linearisation.

    C1 (n x n), C2 (m x m): distances inside each space. M (n x m): optional linear cost (anchors,
    text); with M None or alpha = 1 this is pure GW. a, b: masses (uniform by default)."""
    cfg = cfg or GWConfig()
    n, m = len(C1), len(C2)
    a = np.full(n, 1.0 / n) if a is None else np.asarray(a, float)
    b = np.full(m, 1.0 / m) if b is None else np.asarray(b, float)
    alpha = 1.0 if M is None else cfg.alpha
    Mz = np.zeros((n, m)) if M is None else _scale(np.asarray(M, float) - np.asarray(M, float).mean())
    T = np.outer(a, b) if T0 is None else np.asarray(T0, float)
    if M is not None and T0 is None and alpha < 1:
        # start from the anchor cost alone: a far better first guess than the product coupling
        pot = backend.sinkhorn(Mz, a, b, cfg.eps_start, np.inf, cfg.tau, backend=cfg.backend)
        T = pot.plan(Mz)
    eps_sched = list(np.geomspace(cfg.eps_start, cfg.eps, max(cfg.anneal_steps, 1))) + [cfg.eps] * cfg.outer
    used, conv, it = "numpy", False, 0
    for it, eps in enumerate(eps_sched, 1):
        G = _kernel_gw_grad(C1, C2, T)
        F = (1 - alpha) * Mz + alpha * _scale(G - G.mean())
        pot = backend.sinkhorn(F, a, b, float(eps), np.inf, cfg.tau, backend=cfg.backend)
        used = pot.backend
        Tn = pot.plan(F)
        delta = np.abs(Tn - T).sum()
        T = Tn
        if it > cfg.anneal_steps and delta < cfg.tol:
            conv = True
            break
    G = _kernel_gw_grad(C1, C2, T)
    F = (1 - alpha) * Mz + alpha * _scale(G - G.mean())
    return GWResult(T, float((G * T).sum()), it, conv, used, cost=F, eps=float(cfg.eps), readout=cfg.readout if cfg.readout != "auto" else "plan")


def _anchor_cost(X, Y, anchors):
    M = relative_cost(X, Y, anchors)
    lo, hi = M.min(), M.max()
    for i, j in anchors:  # a known link pins its source row
        M[i, :] = hi
    for i, j in anchors:
        M[i, j] = lo
    return M


def _mutual_best(S: np.ndarray, exclude: set, share: float) -> list[tuple[int, int, float]]:
    """Source rows whose best target also prefers them back, with the row's confidence."""
    out = []
    best_t = S.argmax(1)
    col = S / (S.sum(0, keepdims=True) + 1e-300)
    best_s = col.argmax(0)
    for i, j in enumerate(best_t):
        if i in exclude or best_s[j] != i:
            continue
        r = S[i] / (S[i].sum() + 1e-300)
        if r[j] >= share:
            out.append((i, int(j), float(r[j])))
    return out


def choose_readout(anchors, share: float = 1.2) -> str:
    """plan when the known links are close to one-to-one, cost when targets are shared.

    The plan rations each target's mass, which helps when every target has one counterpart and hurts
    when several sources map to the same target. The anchors show which case you are in: more than
    `share` anchor links per distinct anchored target means shared targets."""
    anchors = list(anchors or [])
    if not anchors:
        return "plan"
    return "cost" if len(anchors) / len({j for _, j in anchors}) > share else "plan"


def align_spaces(X: np.ndarray, Y: np.ndarray, anchors: list[tuple[int, int]] | None = None,
                 cfg: GWConfig | None = None, rounds: int = 0, grow: float = 0.25, share: float = 0.2) -> GWResult:
    """Align two embedding spaces (rows = clauses) that share no coordinates.

    anchors   known (source row, target row) links; a source may appear with several targets.
              With none, pure GW on the two shapes.
    rounds    self-learning rounds (as in Artetxe et al. 2018, VecMap): after each solve, the
              confident mutual best matches among the other sources join the anchors (at most
              `grow` x the number of real anchors per round, each with row share >= `share`), and
              the problem is solved again from the last plan. Pseudo-anchors only sharpen the anchor
              cost; the real anchors stay as given."""
    cfg = cfg or GWConfig()
    if cfg.readout == "auto":
        cfg = replace(cfg, readout=choose_readout(anchors))
    C1, C2 = intra_distance(X, cfg.knn, cfg.geometry), intra_distance(Y, cfg.knn, cfg.geometry)
    anchors = list(anchors or [])
    if not anchors:
        return fused_gw(C1, C2, None, cfg=cfg)
    res = fused_gw(C1, C2, _anchor_cost(X, Y, anchors), cfg=cfg)
    real = {i for i, _ in anchors}
    pseudo: list[tuple[int, int]] = []
    for _ in range(rounds):
        cand = _mutual_best(res.plan, real | {i for i, _ in pseudo}, share)
        cand.sort(key=lambda t: -t[2])
        add = [(i, j) for i, j, _ in cand[: max(1, int(grow * len(real)))]]
        if not add:
            break
        pseudo += add
        res = fused_gw(C1, C2, _anchor_cost(X, Y, anchors + pseudo), cfg=cfg, T0=res.plan)
    return res


__all__ = ["GWConfig", "GWResult", "fused_gw", "align_spaces", "choose_readout", "intra_distance", "relative_cost", "cosine_distance"]
