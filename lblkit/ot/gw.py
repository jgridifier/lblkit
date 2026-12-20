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

Options added after the first round (each off by default, see docs/content/techniques/gromov-wasserstein.md):

  structure         compare how the rulebooks are *organised*, not how they are worded: distances on
                    the section tree read from the clause ids, plus the cross-references found in the
                    text ("Article 11(2)", "paragraph (b) of this section", "AC-16"), blended with the
                    embedding distances (structure_weight).
  pin               anchors are fixed couplings, not just a cost: every other clause is placed by how
                    its distances to the pinned clauses carry over to the other side.
  mass              partial GW: only this share of the mass has to be transported, so clauses with no
                    counterpart can stay home instead of distorting everyone else.
  distortion        GWResult.distortion(): per clause, how badly its neighbourhood fails to carry over
                    under the plan; a candidate gap signal.

Every inner step is one entropic (unbalanced) OT solve through lblkit.ot.backend, so it runs on
the Rust kernels when lblkit_ot_rs is installed and on NumPy otherwise.
"""

from __future__ import annotations

import re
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
    structure: str = "none"   # none | tree | tree+xref: blend section-tree (+ cross-reference) distances into C1, C2
    structure_weight: float = 0.5  # share of the structural distance in the blend (1 = structure only)
    pin: bool = False         # anchors are fixed rows of the plan, not only a cost
    mass: float | None = None  # partial GW: share of the smaller side's mass that must move (None = semi-relaxed)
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


# ----------------------------------------------------------------------------- structure

_ID_PREFIX = re.compile(r"^\w+:(?=\S)")
_TOK = re.compile(r'"[^"]*"|\d+|[A-Za-z]+')
_REF = re.compile(r"(?:\b(?:Articles?|Art\.|sections?|Sections?|paragraphs?|subparagraphs?|points?|Annex)\s+|§+\s*)"
                  r"((?:\d+[\w.]*|\([a-z0-9]{1,4}\)|[a-z])(?:\([a-z0-9ivx]{1,5}\))*)"
                  r"|\b([A-Z]{2,3}-\d+(?:\(\d+\))?)")


def _norm(tokens) -> tuple:
    out = []
    for t in tokens:
        if t.startswith('"'):
            out.append(t.lower())
        elif t.isdigit():
            out.append(str(int(t)))
        elif len(t) <= 3:          # (b), (iv), ac: path parts; Article, Section, Annex: labels, dropped
            out.append(t.lower())
    return tuple(out)


def id_path(clause_id: str) -> tuple:
    """A clause id as a path in its document's tree: '§ 23.152(b)(1)' -> ('23', '152', 'b', '1'),
    'Article 11(2)' -> ('11', '2'), '53:ac-2.3' -> ('ac', '2', '3'). A leading 'corpus:' tag is dropped;
    words of four letters or more (Article, Section) are labels, not path parts. No rules for any one
    corpus: anything numbered the usual way parses."""
    return _norm(_TOK.findall(_ID_PREFIX.sub("", str(clause_id))))


def find_refs(text: str) -> list[tuple]:
    """Cross-references in a clause's text, as paths ('paragraph (b)' -> ('b',), 'AC-16' -> ('ac', '16'))."""
    out = []
    for m in _REF.finditer(text or ""):
        frag = m.group(1) or m.group(2)
        path = _norm(re.findall(r"\d+|[A-Za-z]+", frag.rstrip(".")))
        if path:
            out.append(path)
    return out


def _apsp(W: np.ndarray) -> np.ndarray:
    """All-pairs shortest paths (Floyd-Warshall, vectorised)."""
    G = W.copy()
    for k in range(len(G)):
        np.minimum(G, G[:, k, None] + G[None, k, :], out=G)
    return G


def structural_distance(ids: list[str], texts: list[str] | None = None, xref: bool = True,
                        xref_length: float = 1.0) -> np.ndarray:
    """Distances between clauses on their document's structure, scaled to mean 1.

    Graph: every prefix of every clause path is a node (so 'Article 11' exists even when only its
    paragraphs are clauses), joined to its parent by an edge of length 1. With xref, each
    cross-reference in a clause's text adds an edge of length xref_length to the node it cites; a
    reference is resolved relative to the citing clause first (deepest ancestor first: 'paragraph 1'
    inside Article 11 is Article 11(1)), then as an absolute path. Unresolved references are ignored.
    Distance = shortest path, so two clauses are close when they sit in the same section or one cites
    the other's section."""
    paths = [id_path(c) for c in ids]
    nodes: dict[tuple, int] = {(): 0}
    for p in paths:
        for d in range(1, len(p) + 1):
            nodes.setdefault(p[:d], len(nodes))
    V = len(nodes)
    W = np.full((V, V), np.inf)
    np.fill_diagonal(W, 0.0)
    for p, v in nodes.items():
        if p:
            u = nodes[p[:-1]]
            W[u, v] = W[v, u] = 1.0
    if xref and texts is not None:
        for p, t in zip(paths, texts):
            v = nodes[p]
            for r in find_refs(t):
                hit = next((nodes[p[:d] + r] for d in range(len(p) - 1, -1, -1) if p[:d] + r in nodes), None)
                if hit is not None and hit != v:
                    W[v, hit] = W[hit, v] = min(W[v, hit], xref_length)
    G = _apsp(W)
    idx = np.array([nodes[p] for p in paths])
    D = G[np.ix_(idx, idx)]
    D[~np.isfinite(D)] = np.nanmax(np.where(np.isfinite(D), D, np.nan)) + 1
    m = D[np.triu_indices(len(D), 1)].mean() if len(D) > 1 else 1.0
    return D / (m if m > 0 else 1.0)


def space_distance(X: np.ndarray, cfg: "GWConfig", ids=None, texts=None, graph=None) -> np.ndarray:
    """C for one side: embedding distances, blended with structural ones when cfg.structure asks.
    With a CorpusGraph (lblkit.graph), the structure comes from the graph, which a reader may have
    taken from the document's markup; without one, it is inferred from the ids and texts."""
    C = intra_distance(X, cfg.knn, cfg.geometry)
    if cfg.structure == "none":
        return C
    if ids is None:
        raise ValueError("GWConfig.structure needs the clause ids (src_ids / tgt_ids)")
    if graph is not None:
        S = graph.structural_distance(list(ids), xref=cfg.structure == "tree+xref")
    else:
        S = structural_distance(list(ids), list(texts) if texts is not None else None,
                                xref=cfg.structure == "tree+xref")
    w = float(cfg.structure_weight)
    return w * S + (1 - w) * C


def mirror_score(C1: np.ndarray, C2: np.ndarray, links: list[tuple[int, int]]) -> float:
    """Pre-flight check for GW: do the two geometries mirror each other on the links you trust?

    Over pairs of known links (i -> j, k -> l) with distinct ends, the Pearson correlation between
    C1[i, k] and C2[j, l]. GW can only use a geometry whose score is clearly above 0. On the test
    pairs: NIST 0.30 (embeddings) and 0.51 (section tree); CFTC to EU clauses 0.12 and 0.27."""
    I = np.array([i for i, _ in links])
    J = np.array([j for _, j in links])
    u = np.triu_indices(len(links), 1)
    k = (I[u[0]] != I[u[1]]) & (J[u[0]] != J[u[1]])
    a, b = C1[I][:, I][u][k], C2[J][:, J][u][k]
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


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
    grad: np.ndarray | None = None   # the final GW gradient (unscaled), for distortion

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

    def distortion(self, side: str = "source") -> np.ndarray:
        """Per clause, how badly its neighbourhood carries over: the GW loss its own transported mass
        causes, sum_jkl (C1[i,k] - C2[j,l])^2 T_ij T_kl / sum_j T_ij (source side), i.e. the mean squared
        mismatch between its distances and its images' distances. High = its place in its own
        rulebook has no counterpart in the other: a candidate gap."""
        if self.grad is None:
            raise ValueError("no gradient stored")
        T = self.plan
        if side == "source":
            r = T.sum(1)
            return np.divide((self.grad * T).sum(1), r, out=np.full(len(r), np.nan), where=r > 0)
        c = T.sum(0)
        return np.divide((self.grad * T).sum(0), c, out=np.full(len(c), np.nan), where=c > 0)


def _solve(F, a, b, eps, cfg):
    if cfg.mass is not None:
        pot = backend.partial(F, a, b, float(cfg.mass) * min(a.sum(), b.sum()), eps, backend=cfg.backend)
    else:
        pot = backend.sinkhorn(F, a, b, eps, np.inf, cfg.tau, backend=cfg.backend)
    return pot.plan(F), pot.backend


def fused_gw(C1: np.ndarray, C2: np.ndarray, M: np.ndarray | None = None, a=None, b=None,
             cfg: GWConfig | None = None, T0: np.ndarray | None = None,
             pinned: list[tuple[int, int]] | None = None) -> GWResult:
    """Entropic fused (semi-relaxed) Gromov-Wasserstein by successive linearisation.

    C1 (n x n), C2 (m x m): distances inside each space. M (n x m): optional linear cost (anchors,
    text); with M None or alpha = 1 this is pure GW. a, b: masses (uniform by default).
    pinned: (source, target) links held fixed in the plan (each pinned source's mass split evenly over
    its targets); only the other rows are solved, against the full plan, so their GW cost includes
    how their distances to the pinned clauses carry over. cfg.mass switches the inner solve to partial
    OT (only that share of the mass moves)."""
    cfg = cfg or GWConfig()
    n, m = len(C1), len(C2)
    a = np.full(n, 1.0 / n) if a is None else np.asarray(a, float)
    b = np.full(m, 1.0 / m) if b is None else np.asarray(b, float)
    alpha = 1.0 if M is None else cfg.alpha
    Mz = np.zeros((n, m)) if M is None else _scale(np.asarray(M, float) - np.asarray(M, float).mean())
    P = np.zeros((n, m))
    fixed = np.zeros(n, bool)
    for i, j in pinned or []:
        fixed[i] = True
        P[i, j] = 1.0
    if fixed.any():
        P[fixed] *= (a[fixed] / P[fixed].sum(1))[:, None]
    free = ~fixed
    af = a[free]
    bf = b * (af.sum() / b.sum())  # the free rows' share of the target mass
    T = np.outer(a, b) if T0 is None else np.asarray(T0, float).copy()
    T[fixed] = P[fixed]
    if M is not None and T0 is None and alpha < 1:
        # start from the anchor cost alone: a far better first guess than the product coupling
        T[free], _ = _solve(Mz[free], af, bf, cfg.eps_start, cfg)
    eps_sched = list(np.geomspace(cfg.eps_start, cfg.eps, max(cfg.anneal_steps, 1))) + [cfg.eps] * cfg.outer
    used, conv, it = "numpy", False, 0
    for it, eps in enumerate(eps_sched, 1):
        G = _kernel_gw_grad(C1, C2, T)
        F = (1 - alpha) * Mz + alpha * _scale(G - G.mean())
        Tn, used = _solve(F[free], af, bf, float(eps), cfg)
        delta = np.abs(Tn - T[free]).sum()
        T[free] = Tn
        if it > cfg.anneal_steps and delta < cfg.tol:
            conv = True
            break
    G = _kernel_gw_grad(C1, C2, T)
    F = (1 - alpha) * Mz + alpha * _scale(G - G.mean())
    return GWResult(T, float((G * T).sum()), it, conv, used, cost=F, eps=float(cfg.eps),
                    readout=cfg.readout if cfg.readout != "auto" else "plan", grad=G)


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
                 cfg: GWConfig | None = None, rounds: int = 0, grow: float = 0.25, share: float = 0.2,
                 src_ids=None, tgt_ids=None, src_texts=None, tgt_texts=None,
                 src_graph=None, tgt_graph=None) -> GWResult:
    """Align two embedding spaces (rows = clauses) that share no coordinates.

    anchors   known (source row, target row) links; a source may appear with several targets.
              With none, pure GW on the two shapes.
    rounds    self-learning rounds (as in Artetxe et al. 2018, VecMap): after each solve, the
              confident mutual best matches among the other sources join the anchors (at most
              `grow` x the number of real anchors per round, each with row share >= `share`), and
              the problem is solved again from the last plan. Pseudo-anchors only sharpen the anchor
              cost; the real anchors stay as given.
    src_ids, tgt_ids, src_texts, tgt_texts
              clause ids (and texts, for cross-references) of each side, row-aligned with X and Y;
              needed when cfg.structure is not "none".
    src_graph, tgt_graph
              optional CorpusGraph of each side (lblkit.readers.read); its tree and cross-references
              replace the ones inferred from ids and texts."""
    cfg = cfg or GWConfig()
    if cfg.readout == "auto":
        cfg = replace(cfg, readout=choose_readout(anchors))
    C1 = space_distance(X, cfg, src_ids, src_texts, src_graph)
    C2 = space_distance(Y, cfg, tgt_ids, tgt_texts, tgt_graph)
    anchors = list(anchors or [])
    if not anchors:
        return fused_gw(C1, C2, None, cfg=cfg)
    pin = anchors if cfg.pin else None
    res = fused_gw(C1, C2, _anchor_cost(X, Y, anchors), cfg=cfg, pinned=pin)
    real = {i for i, _ in anchors}
    pseudo: list[tuple[int, int]] = []
    for _ in range(rounds):
        cand = _mutual_best(res.plan, real | {i for i, _ in pseudo}, share)
        cand.sort(key=lambda t: -t[2])
        add = [(i, j) for i, j, _ in cand[: max(1, int(grow * len(real)))]]
        if not add:
            break
        pseudo += add
        res = fused_gw(C1, C2, _anchor_cost(X, Y, anchors + pseudo), cfg=cfg, T0=res.plan, pinned=pin)
    return res


__all__ = ["GWConfig", "GWResult", "fused_gw", "align_spaces", "choose_readout", "intra_distance", "relative_cost",
           "cosine_distance", "structural_distance", "space_distance", "id_path", "find_refs", "mirror_score"]
