"""Structure from the mapping, not the text: fused Gromov-Wasserstein whose intra-corpus geometry
is read off the mapping graph being audited.

A look-alike wrong target reads like the right one, so text cost cannot tell them apart. Its place
in the mapping can: the sources that share this source's other targets link targets that sit near
the right one, and far from the look-alike. Here both corpora get a geometry from the bipartite
link graph (Vayer et al. 2019 fused GW, linearised as in lblkit.ot.align):

    target-target affinity   co-citation: cosine of the targets' source profiles (who links them)
    source-source affinity   co-link: cosine of the sources' target profiles (what they link)
    diffusion                profiles extended by `steps` two-hop walks (target -> source -> target)
                             with weight `walk`, so two clauses are near when their neighbours are
    text blend               (1 - beta) * mapping affinity + beta * text affinity (beta = 1 is the
                             text-geometry control)

The GW term for source i and candidate target j is linearised around the mapping itself as the
reference coupling T (the other sources' links, normalised to mass 1):

    G_ij = sum_kl T_kl (D_s[i, k] - D_t[j, l])^2,     D = 1 - affinity

small when i's distances to the other sources match j's distances to the targets those sources
link: sources near i should link targets near j, and sources far from i targets far from j.

Leave-one-out (``loo="link"``, the default): the mapping under audit contains the wrong links, and a
link that supports itself proves nothing. For link (i, j) the coupling and the target geometry are
built without any of source i's links, and i's own profile is its *other* targets. With
``loo="none"`` the full mapping is used for everything (leaks: every link makes its own target look
co-cited with the source's siblings).

The fused cost is (1 - alpha) C_text + alpha z(G) with C_text as in lblkit.ot.transport and z a
per-row standardisation. With ``adapt=True`` alpha is scaled by the mapping's redundancy (share of
links whose source has another target and whose target another source): a one-to-one mapping has
no neighbourhoods, and the method falls back to text. A link's score is then

    score="plan"   1 - plan mass / fair share in the unbalanced OT plan on the fused cost
                   (Alignment.link_score). Each source's links are scored in rounds: round r uses the
                   leave-one-out row for every source's r-th link, so one solve per round.
    score="cost"   fused cost minus the row's best fused cost (no transport, no competition)

``rewire_mapping`` (degree-preserving double-edge swaps) is the kill test: geometry and coupling
from a random graph with the same degrees must not do the work.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from .align import Alignment, OTConfig, _solve, breadth_marginals, similarity_spread


@dataclass
class MapStructConfig:
    alpha: float = 0.5  # weight of the GW term in the fused cost, in [0, 1]
    adapt: bool = True  # scale alpha by the mapping's redundancy
    beta: float = 0.0  # share of text geometry in the intra-corpus affinities (1 = text only)
    steps: int = 0  # diffusion steps on the link graph (0 = plain co-link / co-citation)
    walk: float = 0.5  # weight of each diffusion step
    loo: str = "link"  # link | none
    score: str = "plan"  # plan | cost
    ot: OTConfig = field(default_factory=lambda: OTConfig(marginals="breadth"))


# ----------------------------------------------------------------------------- graph pieces


def adjacency(sids, tids, mapping: pl.DataFrame) -> np.ndarray:
    """0/1 link matrix (n sources x m targets); links to unknown ids are dropped."""
    si = {c: i for i, c in enumerate(sids)}
    tj = {c: j for j, c in enumerate(tids)}
    A = np.zeros((len(sids), len(tids)))
    for s, t in zip(mapping["source_id"].to_list(), mapping["target_id"].to_list()):
        if s in si and t in tj:
            A[si[s], tj[t]] = 1.0
    return A


def redundancy(A: np.ndarray) -> float:
    """Share of links whose source has another target and whose target has another source."""
    if A.sum() == 0:
        return 0.0
    r, c = A.sum(1), A.sum(0)
    ok = (r[:, None] > 1) & (c[None, :] > 1) & (A > 0)
    return float(ok.sum() / A.sum())


def rewire_mapping(A: np.ndarray, rng: np.random.Generator, swaps_per_edge: int = 10) -> np.ndarray:
    """Degree-preserving random rewiring of a bipartite 0/1 graph by double-edge swaps:
    (s1, t1), (s2, t2) -> (s1, t2), (s2, t1) when neither new edge exists."""
    A = (np.asarray(A) > 0).copy()
    edges = np.argwhere(A)
    E = len(edges)
    if E < 2:
        return A.astype(float)
    done, tries = 0, 0
    while done < swaps_per_edge * E and tries < 100 * swaps_per_edge * E:
        tries += 1
        x, y = rng.integers(E, size=2)
        (s1, t1), (s2, t2) = edges[x], edges[y]
        if s1 == s2 or t1 == t2 or A[s1, t2] or A[s2, t1]:
            continue
        A[s1, t1] = A[s2, t2] = False
        A[s1, t2] = A[s2, t1] = True
        edges[x], edges[y] = (s1, t2), (s2, t1)
        done += 1
    return A.astype(float)


def _rownorm(X):
    d = X.sum(1, keepdims=True)
    return np.divide(X, d, out=np.zeros_like(X), where=d > 0)


def _cos(X, Y):
    nx = np.linalg.norm(X, axis=1, keepdims=True)
    ny = np.linalg.norm(Y, axis=1, keepdims=True)
    K = X @ Y.T
    return np.divide(K, nx * ny.T, out=np.zeros_like(K), where=(nx * ny.T) > 0)


def _walk(Q, steps: int, walk: float):
    """Y -> Y + walk Y Q + walk^2 Y Q^2 + ... (`steps` terms): a profile extended by two-hop walks."""
    def f(Y):
        Z, acc = Y, Y.copy()
        for _ in range(steps):
            Z = walk * (Z @ Q)
            acc = acc + Z
        return acc
    return f


def gw_rows(A: np.ndarray, rows: list[tuple[int, np.ndarray]], cfg: MapStructConfig,
            text_src: np.ndarray | None = None, text_tgt: np.ndarray | None = None) -> np.ndarray:
    """Linearised GW cost G[r, :] over all targets for each (i, context) in rows.

    `context` is the 0/1 vector of targets that make up source i's own profile (its other targets
    under loo="link"). The coupling and target geometry leave out source i's row when
    cfg.loo == "link". text_src (n x n) and text_tgt (m x m) are needed when cfg.beta > 0.

    Only targets the coupling links (L) carry mapping geometry: a walk on the link graph never
    reaches the others, so everything is computed on the n x |L| block."""
    _, m = A.shape
    out = np.zeros((len(rows), m))
    beta = cfg.beta
    if beta > 0 and (text_src is None or text_tgt is None):
        raise ValueError("beta > 0 needs text_src and text_tgt")
    cache: dict[int, tuple] = {}

    def geometry(i):
        key = i if cfg.loo == "link" else -1
        if key in cache:
            return cache[key]
        B = A.copy()
        if cfg.loo == "link":
            B[i] = 0.0
        tot = B.sum()
        L = np.flatnonzero(B.sum(0) > 0)  # targets the coupling puts mass on
        BL = B[:, L]
        P_st, P_ts = _rownorm(BL), _rownorm(BL.T)
        # two-hop operator on the linked targets, and the diffusion of a target profile
        Q_t = P_ts @ P_st
        tgt_side = _walk(Q_t, cfg.steps, cfg.walk)
        # the linked targets' source profiles diffused over sources, without forming the n x n
        # source operator: BL.T Q_s^k = (BL.T P_st) Q_t^(k-1) P_ts for k >= 1
        XL = BL.T.copy()
        if cfg.steps > 0:
            Mk, acc = BL.T @ P_st, np.zeros((L.size, L.size))
            for k in range(cfg.steps):
                acc += cfg.walk ** (k + 1) * Mk
                if k + 1 < cfg.steps:
                    Mk = Mk @ Q_t
            XL += acc @ P_ts
        Kt = np.zeros((m, L.size))  # affinity of every target to each linked target
        Kt[L] = _cos(XL, XL)
        Kt[L, np.arange(L.size)] = 1.0
        if beta > 0:
            Kt = (1 - beta) * Kt + beta * np.clip(text_tgt[:, L], 0, 1)
        Dt = 1.0 - np.clip(Kt, 0, 1)
        T = BL / tot if tot > 0 else BL
        p, q = T.sum(1), T.sum(0)
        term2 = (Dt ** 2) @ q  # (m,)
        Yb = tgt_side(BL)  # sources' profiles over linked targets
        nb = np.linalg.norm(Yb, axis=1)
        cache[key] = (L, Yb, nb, tgt_side, Dt, T, p, term2)
        return cache[key]

    # rows that share a geometry (the same source under loo="link", all of them otherwise) are
    # done together: one diffusion and one product with the coupling per group
    groups: dict[int, list[int]] = {}
    for r, (i, _) in enumerate(rows):
        groups.setdefault(i if cfg.loo == "link" else -1, []).append(r)
    for rs in groups.values():
        i0 = rows[rs[0]][0]
        L, Yb, nb, tgt_side, Dt, T, p, term2 = geometry(i0)
        if L.size == 0:
            continue
        idx = np.array([rows[r][0] for r in rs])
        C = np.array([np.asarray(rows[r][1], float) for r in rs])  # contexts (g x m)
        YL = tgt_side(C[:, L])
        rest = C.sum(1) - C[:, L].sum(1)  # i's own targets nobody else links: in its norm only
        ny = np.sqrt(np.einsum("gl,gl->g", YL, YL) + rest)
        den = ny[:, None] * nb[None, :]
        KS = np.divide(YL @ Yb.T, den, out=np.zeros_like(den), where=den > 0)  # (g x n)
        if beta > 0:
            KS = (1 - beta) * KS + beta * np.clip(text_src[idx], 0, 1)
        DS = 1.0 - np.clip(KS, 0, 1)
        DS[np.arange(len(rs)), idx] = 0.0
        term1 = (DS ** 2) @ p
        term3 = (DS @ T) @ Dt.T  # (g x m)
        out[rs] = term1[:, None] + term2[None, :] - 2.0 * term3
    return out


def _z(G):
    mu = G.mean(1, keepdims=True)
    sd = G.std(1, keepdims=True)
    return np.divide(G - mu, sd, out=np.zeros_like(G), where=sd > 1e-12)


# ----------------------------------------------------------------------------- scorer


def mapstruct_scores(S: np.ndarray, sids, tids, mapping: pl.DataFrame, cfg: MapStructConfig | None = None, *,
                     geometry_mapping: np.ndarray | None = None, text_src=None, text_tgt=None,
                     keep_parts: bool = False):
    """Wrong-link scores for the links of `mapping` (in its row order, unknown ids dropped).

    S                 (n, m) text similarity, higher = more alike
    geometry_mapping  optional 0/1 (n, m) graph to build geometry and coupling from instead of the
                      mapping (the rewiring kill test passes a rewired copy)
    keep_parts        also return, in info["parts"], what lblkit.ot.explain needs to split each
                      link's plan mass exactly into text, structure and target demand
    Returns (pairs DataFrame[source_id, target_id], scores, info dict)."""
    cfg = cfg or MapStructConfig()
    S = np.asarray(S, float)
    n, m = S.shape
    si = {c: i for i, c in enumerate(sids)}
    tj = {c: j for j, c in enumerate(tids)}
    mp = mapping.select("source_id", "target_id").filter(
        pl.col("source_id").is_in(list(si)) & pl.col("target_id").is_in(list(tj)))
    I = np.array([si[s] for s in mp["source_id"]], int)
    J = np.array([tj[t] for t in mp["target_id"]], int)
    A = adjacency(sids, tids, mp)
    Ag = A if geometry_mapping is None else np.asarray(geometry_mapping, float)
    rho = redundancy(Ag)
    al = cfg.alpha * (rho if cfg.adapt else 1.0)
    spread = similarity_spread(S)
    C = (float(np.median(S.max(axis=1))) - S) / spread

    # round r: every source's r-th link is left out of its own context
    rnd = np.zeros(len(I), int)
    seen: dict[int, int] = {}
    for k, i in enumerate(I):
        rnd[k] = seen.get(i, 0)
        seen[i] = rnd[k] + 1
    R = int(rnd.max()) + 1 if len(I) else 0

    def context(i, j):
        c = Ag[i].copy()
        if cfg.loo == "link":
            c[j] = 0.0
        return c

    scores = np.zeros(len(I))
    link_rows = None
    if al <= 0 or len(I) == 0:
        F_rounds = [(C, np.arange(len(I)))] if len(I) else []
    else:
        # one GW row per link; a source with no link in a round keeps the row of its first link
        # (sources the mapping does not link get a context-free row)
        link_rows = _z(gw_rows(Ag, [(i, context(i, j)) for i, j in zip(I, J)], cfg, text_src, text_tgt))
        unl = [i for i in range(n) if i not in seen]
        base = np.zeros((n, m))
        if unl:
            base[unl] = _z(gw_rows(Ag, [(i, Ag[i] if cfg.loo == "none" else np.zeros(m)) for i in unl], cfg,
                                   text_src, text_tgt))
        first = np.flatnonzero(rnd == 0)
        base[I[first]] = link_rows[first]
        F_rounds = []
        for r in range(R):
            Z = base.copy()
            ks = np.flatnonzero(rnd == r)
            Z[I[ks]] = link_rows[ks]
            F_rounds.append(((1 - al) * C + al * Z, ks))
    ot = cfg.ot
    if ot.marginals == "breadth":
        a, b = breadth_marginals(sids, tids, mp, ot.breadth_smooth)
    else:
        a, b = np.ones(n), np.full(m, n / m)
    tau_b = ot.tau if ot.tau_b is None else ot.tau_b
    iters = 0
    h_rounds, row_mass = [], np.zeros(len(I))
    for F, ks in F_rounds:
        if cfg.score == "cost":
            scores[ks] = F[I[ks], J[ks]] - F[I[ks]].min(1)
            continue
        T, P = _solve(F, a, b, ot.eps, ot.tau, tau_b, ot)
        iters += P.iters
        if keep_parts:  # the plan is T_ij = a_i b_j exp((f_i + g_j - F_ij) / eps): a softmax over j per row
            h_rounds.append((ks, P.g + ot.eps * np.log(b)))
            row_mass[ks] = T[I[ks]].sum(1)
        aln = Alignment(plan=T, a=a, b=b, source_gap=1 - T.sum(1) / a, target_gap=1 - T.sum(0) / b,
                        spread=spread, eps=ot.eps, iters=P.iters, converged=P.converged, backend=P.backend)
        scores[ks] = aln.link_score(I, J)[ks]  # fair share uses each source's full link count
    info = {"alpha_effective": al, "redundancy": rho, "rounds": R, "iters": iters}
    if keep_parts:
        demand = np.zeros((len(I), m))
        for ks, h in h_rounds:
            demand[ks] = h
        info["parts"] = {"I": I, "J": J, "text_cost": C, "alpha": al, "eps": ot.eps, "a": a,
                         "structure": link_rows if link_rows is not None else np.zeros((len(I), m)),
                         "demand": demand, "row_mass": row_mass, "score_kind": cfg.score,
                         "topk": ot.topk, "mode": ot.mode}
    return mp, scores, info


def score_links(src: pl.DataFrame, tgt: pl.DataFrame, mapping: pl.DataFrame, cfg: MapStructConfig | None = None,
                *, similarity=None, rewire_seed: int | None = None) -> pl.DataFrame:
    """link_scorer front end: text similarity (lblkit TF-IDF unless given), optional rewiring kill
    test, and DataFrame[source_id, target_id, score] out (higher = more likely wrong)."""
    from ..methods.tfidf_word import tfidf_word

    cfg = cfg or MapStructConfig()
    a_txt, b_txt = src["text"].to_list(), tgt["text"].to_list()
    sim = similarity or tfidf_word
    S = np.asarray(sim(a_txt, b_txt), float)
    sids, tids = src["clause_id"].to_list(), tgt["clause_id"].to_list()
    ts = tt = None
    if cfg.beta > 0:
        ts, tt = np.asarray(sim(a_txt, a_txt), float), np.asarray(sim(b_txt, b_txt), float)
    geo = None
    if rewire_seed is not None:
        geo = rewire_mapping(adjacency(sids, tids, mapping), np.random.default_rng(rewire_seed))
    mp, sc, _ = mapstruct_scores(S, sids, tids, mapping, cfg, geometry_mapping=geo, text_src=ts, text_tgt=tt)
    return mp.with_columns(pl.Series("score", sc))
