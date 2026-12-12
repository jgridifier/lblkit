"""Hierarchical (concept-level) optimal transport: transport between concept clusters first, then
between the clauses of matched cluster pairs.

    from lblkit.ot.hier import HierConfig, hier_transport
    al = hier_transport(S, HierConfig(k=8), texts=(src_texts, tgt_texts))
    al.source_gap, al.link_score(si, ti), al.cluster_plan

In the spirit of hierarchical OT between documents and topics (Yurochkin et al. 2019, HOTT;
Lee, Dabagia, Dyer, Rozell 2019, hierarchical OT for multimodal alignment):

1. concept clusters. Each clause gets membership weights over k clusters (U: n x k for the
   sources, V: m x k for the targets). Clusters come from a joint embedding of both corpora:
   ``spectral`` (Dhillon 2001 co-clustering embedding of the cross-similarity, as
   ``cocluster_strata``) or ``lsa`` (joint TF-IDF -> truncated SVD; needs the texts). With
   ``soft=r`` each clause sits in its r nearest clusters with equal weight.
2. cluster measures. A_k = sum_i U_ik a_i, B_l = sum_j V_jl b_j.
3. cluster cost D_kl from the clause costs C (C as in ``transport``: label-free normalised):
     chamfer  0.5 * (weighted mean over k's clauses of their cheapest clause in l
                     + the same from l to k)
     mean     weighted mean of C over all pairs (k's clauses x l's clauses)
     w        cost of the entropic balanced OT between the two clusters' clauses (HOTT's W1)
   D is in C's units; it is shifted so that a typical cluster's best partner costs 0, as a
   typical clause's best match does in C, so eps_c / tau_c are in comparable units.
4. cluster plan P: entropic unbalanced OT between A and B with cost D (solved on shares, so the
   KL(P | A x B) reference does not depend on the corpus size; P is then rescaled to mass units).
5. clause plan. For each cluster pair with real mass, an unbalanced OT between k's clauses
   (masses U_ik a_i) and l's clauses (V_jl b_j A_k / B_l: the same total, so a small cluster is
   not flooded by a big one's surplus) on C gives T_kl. Combined (``combine``):
     product    T = sum_kl (P_kl / A_k) T_kl: a clause is placed when its cluster is placed AND it
                is placed inside the matched pair (unplaced mass at either level is a gap)
     normalise  T = sum_kl P_kl T_kl / |T_kl| (HOTT's T = sum P_kl T_kl with unit inner plans)
     prior      one flat solve with C' = C + prior_weight * (max_j' log lift_ij' - log lift_ij),
                lift_ij = sum_kl U_ik V_jl p_kl / (alpha_k beta_l) (p, alpha, beta: P, A, B as
                shares, lift floored at 1e-3): the cluster plan becomes a soft concept mask

Kill test built in: ``shuffle=seed`` permutes the rows of U and of V (random cluster assignment,
same cluster sizes); k=1 is flat OT with the same cost and solver.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .align import Alignment, OTConfig, _kmeans, _solve, breadth_marginals, similarity_spread  # noqa: F401


@dataclass
class HierConfig:
    k: int | None = None  # clusters; None = round(k_scale * sqrt(n + m) / 2) (cocluster_strata's default)
    k_scale: float = 1.0
    cluster: str = "spectral"  # spectral | lsa (needs texts)
    soft: int = 1  # each clause in its `soft` nearest clusters (equal weight)
    cluster_cost: str = "chamfer"  # chamfer | mean | w
    eps_c: float = 0.1  # cluster-level entropic regularisation (rescaled cost units)
    tau_c: float = 0.3  # cluster-level marginal relaxation
    eps: float = 0.1  # clause-level (inner) eps, as OTConfig
    tau: float = 0.3  # clause-level (inner) tau
    combine: str = "product"  # product | normalise | prior
    prior_weight: float = 1.0  # combine="prior": cost added per unit of log-lift below the row best
    marginals: str = "uniform"  # uniform | breadth (needs sids, tids, mapping)
    lsa_dim: int = 64
    shuffle: int | None = None  # kill test: permute cluster memberships with this seed
    seed: int = 0
    min_pair_share: float = 1e-4  # skip cluster pairs with P_kl below this share of P.max()
    max_iter: int = 3000
    tol: float = 1e-6
    backend: str = "auto"

    def n_clusters(self, n: int, m: int) -> int:
        k = self.k or int(round(self.k_scale * np.sqrt(n + m) / 2))
        return int(max(1, min(k, n, m)))


@dataclass
class HierAlignment(Alignment):
    cluster_plan: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # P (k_s, k_t)
    cluster_cost: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # D (rescaled)
    src_members: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # U (n, k)
    tgt_members: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # V (m, k)
    cluster_source_gap: np.ndarray = field(default_factory=lambda: np.zeros(0))  # 1 - P 1 / A


# ----------------------------------------------------------------------------- embeddings and clusters


def spectral_embedding(S: np.ndarray, k: int) -> np.ndarray:
    """Dhillon (2001) co-clustering embedding of both corpora, stacked (n + m, l), rows unit length."""
    S = np.clip(np.asarray(S, float), 0, None) + 1e-9
    d1, d2 = S.sum(1), S.sum(0)
    A = S / np.sqrt(d1)[:, None] / np.sqrt(d2)[None, :]
    l = max(1, int(np.ceil(np.log2(max(k, 2)))))
    U, _, Vt = np.linalg.svd(A, full_matrices=False)
    l = min(l, U.shape[1] - 1) or 1
    Z = np.vstack([U[:, 1:l + 1] / np.sqrt(d1)[:, None], Vt[1:l + 1].T / np.sqrt(d2)[:, None]])
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)


def lsa_embedding(src_texts: list[str], tgt_texts: list[str], dim: int = 64) -> np.ndarray:
    """Joint TF-IDF (lblkit's vectoriser, fitted on both corpora) -> truncated SVD via the Gram
    matrix; rows unit length, sources first."""
    from ..gaps.text import Vectorizer

    docs = list(src_texts) + list(tgt_texts)
    X = Vectorizer().fit(docs).transform(docs).astype(np.float64)
    G = X @ X.T
    w, Q = np.linalg.eigh(G)
    o = np.argsort(w)[::-1][: min(dim, len(w))]
    Z = Q[:, o] * np.sqrt(np.clip(w[o], 0, None))[None, :]
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)


def memberships(Z: np.ndarray, n: int, k: int, soft: int = 1, seed: int = 0):
    """k-means on the stacked embedding; each row's `soft` nearest centres share its weight
    equally. Returns U (n, k), V (m, k), rows summing to 1."""
    _, cen = _kmeans(Z, k, seed)
    dist = ((Z[:, None, :] - cen[None]) ** 2).sum(-1)
    r = max(1, min(soft, k))
    near = np.argsort(dist, axis=1)[:, :r]
    W = np.zeros((len(Z), k))
    W[np.arange(len(Z))[:, None], near] = 1.0 / r
    return W[:n], W[n:]


def shuffle_memberships(U: np.ndarray, V: np.ndarray, seed: int):
    """Random cluster assignment with the same cluster sizes: permute clauses' membership rows."""
    rng = np.random.default_rng(seed)
    return U[rng.permutation(len(U))], V[rng.permutation(len(V))]


# ----------------------------------------------------------------------------- cluster cost


def _rescale(D: np.ndarray) -> np.ndarray:
    """D - median row min: a typical concept's best partner costs 0, as a typical clause's best
    match does in C. D is already in C's units, so it is shifted, not divided (a spread taken over a
    handful of clusters can be near zero and would blow the cluster plan up)."""
    return D - float(np.median(D.min(axis=1)))


def cluster_costs(C, a, b, U, V, how: str = "chamfer", eps: float = 0.1, backend: str = "auto") -> np.ndarray:
    ks, kt = U.shape[1], V.shape[1]
    D = np.zeros((ks, kt))
    wa, wb = U * a[:, None], V * b[:, None]  # (n, ks), (m, kt) clause mass inside each cluster
    if how == "mean":
        return (wa.T @ C @ wb) / np.outer(wa.sum(0), wb.sum(0))
    for k in range(ks):
        I = np.flatnonzero(U[:, k] > 0)
        for l in range(kt):
            J = np.flatnonzero(V[:, l] > 0)
            Ck = C[np.ix_(I, J)]
            x, y = wa[I, k], wb[J, l]
            if how == "chamfer":
                D[k, l] = 0.5 * (x @ Ck.min(1) / x.sum() + y @ Ck.min(0) / y.sum())
            elif how == "w":
                from .plans import balanced

                T = balanced(Ck, x / x.sum(), y / y.sum(), eps=eps, backend=backend)
                D[k, l] = float((T * Ck).sum() / max(T.sum(), 1e-300))
            else:
                raise ValueError(f"cluster_cost must be chamfer, mean or w, not {how!r}")
    return D


# ----------------------------------------------------------------------------- solve


def hier_transport(S: np.ndarray, cfg: HierConfig | None = None, *, sids=None, tids=None, mapping=None,
                   texts=None, members=None, embedding=None) -> HierAlignment:
    """Two-level OT on a similarity matrix S (n x m). ``texts=(src_texts, tgt_texts)`` for
    cluster="lsa"; ``embedding`` a precomputed stacked (n + m, d) embedding to cluster (skips the
    cluster="..." embedding); ``members=(U, V)`` to bring your own (soft) concept memberships."""
    cfg = cfg or HierConfig()
    S = np.asarray(S, float)
    n, m = S.shape
    ot = OTConfig(eps=cfg.eps, tau=cfg.tau, max_iter=cfg.max_iter, tol=cfg.tol, backend=cfg.backend)
    if cfg.marginals == "breadth":
        a, b = breadth_marginals(sids, tids, mapping)
    else:
        a, b = np.ones(n), np.full(m, n / m)
    spread = similarity_spread(S)
    C = (float(np.median(S.max(axis=1))) - S) / spread

    k = cfg.n_clusters(n, m)
    if members is not None:
        U, V = (np.asarray(x, float) for x in members)
    elif k == 1:
        U, V = np.ones((n, 1)), np.ones((m, 1))
    else:
        if embedding is not None:
            Z = np.asarray(embedding, float)
        elif cfg.cluster == "lsa":
            if texts is None:
                raise ValueError("cluster='lsa' needs texts=(src_texts, tgt_texts)")
            Z = lsa_embedding(texts[0], texts[1], cfg.lsa_dim)
        elif cfg.cluster == "spectral":
            Z = spectral_embedding(S, k)
        else:
            raise ValueError(f"cluster must be spectral or lsa, not {cfg.cluster!r}")
        U, V = memberships(Z, n, k, cfg.soft, cfg.seed)
    if cfg.shuffle is not None:
        U, V = shuffle_memberships(U, V, cfg.shuffle)
    # a cluster may hold clauses of one corpus only: it lives on that side alone
    U, V = U[:, U.sum(0) > 0], V[:, V.sum(0) > 0]
    A, Bm = U.T @ a, V.T @ b

    D = cluster_costs(C, a, b, U, V, cfg.cluster_cost, cfg.eps, cfg.backend)
    Dn = _rescale(D)
    # cluster level on shares (A, B summing to 1), then back to clause mass units
    P, _ = _solve(Dn, A / A.sum(), Bm / Bm.sum(), cfg.eps_c, cfg.tau_c, cfg.tau_c, ot)
    P = P * A.sum()

    iters, conv, be = 0, True, "numpy"
    if cfg.combine == "prior":
        p = P / max(P.sum(), 1e-300)
        lift = np.log(np.clip(U @ (p / np.outer(A / A.sum(), Bm / Bm.sum())) @ V.T, 1e-3, None))
        Cp = C + cfg.prior_weight * (lift.max(1, keepdims=True) - lift)  # >= 0: a soft concept mask
        T, Pt = _solve(Cp, a, b, cfg.eps, cfg.tau, cfg.tau, ot)
        iters, conv, be = Pt.iters, Pt.converged, Pt.backend
    else:
        T = np.zeros((n, m))
        thr = cfg.min_pair_share * P.max() if P.size else 0.0
        for kk, ll in zip(*np.nonzero(P > thr)):
            I = np.flatnonzero(U[:, kk] > 0)
            J = np.flatnonzero(V[:, ll] > 0)
            # inner problem balanced in total (l's capacity rescaled to k's mass), per-source mass
            # as in the flat problem: T_kl says how much of each source of k finds a match in l
            Tk, Pt = _solve(C[np.ix_(I, J)], U[I, kk] * a[I], V[J, ll] * b[J] * A[kk] / Bm[ll],
                            cfg.eps, cfg.tau, cfg.tau, ot)
            iters += Pt.iters
            conv &= bool(Pt.converged)
            be = Pt.backend
            if cfg.combine == "product":
                w = P[kk, ll] / A[kk]
            elif cfg.combine == "normalise":
                w = P[kk, ll] / max(Tk.sum(), 1e-300)
            else:
                raise ValueError(f"combine must be product, normalise or prior, not {cfg.combine!r}")
            T[np.ix_(I, J)] += w * Tk
    rm, cm = T.sum(1), T.sum(0)
    return HierAlignment(
        plan=T, a=a, b=b, source_gap=np.minimum(1.0 - rm / a, 1.0), target_gap=np.minimum(1.0 - cm / b, 1.0),
        spread=spread, eps=cfg.eps, iters=iters, converged=conv, backend=be, params=asdict(cfg),
        cluster_plan=P, cluster_cost=Dn, src_members=U, tgt_members=V,
        cluster_source_gap=1.0 - P.sum(1) / A,
    )


def hier_link_scores(src, tgt, mapping, cfg: HierConfig | None = None, similarity=None):
    """Wrong-link score for each (source_id, target_id) of `mapping` (higher = more likely wrong):
    1 - plan mass on the link / its fair share, as Alignment.link_score. Returns (pairs, scores)."""
    import polars as pl

    from ..methods.tfidf_word import tfidf_word

    cfg = cfg or HierConfig(marginals="breadth")
    a_txt, b_txt = src["text"].to_list(), tgt["text"].to_list()
    S = np.asarray((similarity or tfidf_word)(a_txt, b_txt), float)
    sids, tids = src["clause_id"].to_list(), tgt["clause_id"].to_list()
    si = {c: i for i, c in enumerate(sids)}
    tj = {c: j for j, c in enumerate(tids)}
    mp = mapping.select("source_id", "target_id").filter(
        pl.col("source_id").is_in(list(si)) & pl.col("target_id").is_in(list(tj)))
    al = hier_transport(S, cfg, sids=sids, tids=tids, mapping=mp, texts=(a_txt, b_txt))
    sc = al.link_score(np.array([si[s] for s in mp["source_id"]], int), np.array([tj[t] for t in mp["target_id"]], int))
    return mp, sc
