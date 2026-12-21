"""Partial and unbalanced optimal transport between two corpora: alignment, gaps on both sides,
and a wrong-link score for an existing mapping.

    from lblkit.ot import align, OTConfig
    res = align(src, tgt, mapping)                 # Result: findings + res.plan / res.source_gap ...
    res = align(src, tgt, mapping, OTConfig(mode="partial", mass=0.8))

Every enhancement on the scout card is a switch on ``OTConfig`` so the eval can score it alone:

    mode        "unbalanced" (KL-relaxed marginals, default), "partial" (mass budget) or "balanced"
    marginals   "uniform", or "breadth": each target's capacity from how often the mapping uses it,
                each source's mass from how many targets it links (learned breadth marginals)
    mask        None, or "cocluster": label-free concept strata from a spectral co-clustering of
                the similarity matrix; transport across strata pays a penalty (ontology-masked
                cost; pass your own strata with ``strata=(src_tags, tgt_tags)``)
    structure   0..1 weight of a fused Gromov-Wasserstein term: linked clauses' neighbourhoods
                should line up too (intra-corpus geometry or a clause hierarchy)
    topk        None, or k: solve only on each clause's k cheapest pairs (sparse kernel)
    backend     "auto" (Rust if installed), "rust" or "numpy"

Gap inference: unmatched source mass is a gap score; a conformal p-value against the sources the
mapping links (treated as covered) and Benjamini-Hochberg at ``alpha`` turn it into likely-gap
calls with a false-discovery target. The same on the target side gives holes in the other corpus.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import polars as pl

from ..schema import Finding, Result
from . import backend as B
from . import core


@dataclass
class OTConfig:
    mode: str = "unbalanced"  # unbalanced | partial | balanced
    eps: float = 0.1  # entropic regularisation, in cost units (see transport: cost is normalised; dev seeds 100-104)
    tau: float = 0.3  # marginal relaxation (unbalanced), in cost units (chosen on dev seeds 100-104)
    tau_b: float | None = None  # target-side relaxation if different (None = tau)
    mass: float = 0.8  # partial: share of min(sum a, sum b) that must move
    marginals: str = "uniform"  # uniform | breadth
    breadth_smooth: float = 1.0  # Laplace count added to every target's in-degree
    mask: str | None = None  # None | cocluster
    mask_clusters: int | None = None  # co-clusters (None = about sqrt(n + m) / 2)
    mask_penalty: float = 3.0  # added cost across strata, in cost units
    structure: float = 0.0  # fused GW weight alpha in [0, 1)
    structure_from: str = "text"  # text (intra-corpus similarity) | groups (same-group = near)
    structure_iters: int = 8
    topk: int | None = None
    max_iter: int = 3000
    tol: float = 1e-6
    backend: str = "auto"

    def tag(self) -> str:
        parts = [self.mode]
        if self.marginals != "uniform":
            parts.append(self.marginals)
        if self.mask:
            parts.append(self.mask)
        if self.structure:
            parts.append(f"fgw{self.structure:g}")
        if self.topk:
            parts.append(f"top{self.topk}")
        return "+".join(parts)


@dataclass
class Alignment:
    """What align() computes, before it becomes findings."""

    plan: np.ndarray  # (n, m) dense plan (zeros off the kept pairs when topk)
    a: np.ndarray
    b: np.ndarray
    source_gap: np.ndarray  # 1 - row mass / a (<= 1; negative when a clause attracts more than its mass)
    target_gap: np.ndarray  # 1 - column mass / b
    spread: float
    eps: float
    iters: int
    converged: bool
    backend: str
    params: dict = field(default_factory=dict)

    def link_score(self, si: np.ndarray, ti: np.ndarray) -> np.ndarray:
        """Wrong-link score in [0, 1] for the links (si[k], ti[k]) of one mapping.

        A source with k links in the mapping should send each about a_s / k of its mass; the score
        is 1 - (plan mass on the link) / (that fair share), clipped. 0 = the plan fully supports the
        link, 1 = the plan sends nothing along it."""
        si, ti = np.asarray(si, int), np.asarray(ti, int)
        k = np.bincount(si, minlength=len(self.a))[si]
        v = self.plan[si, ti] * k / self.a[si]
        return 1.0 - np.clip(v, 0.0, 1.0)


# ----------------------------------------------------------------------------- pieces


def similarity_spread(S: np.ndarray) -> float:
    """Label-free scale of a similarity matrix: median over sources of (best - median) similarity.
    Costs are divided by it, so one eps / tau setting carries across corpus pairs."""
    S = np.asarray(S, float)
    s = np.median(S.max(axis=1) - np.median(S, axis=1))
    return float(s) if s > 1e-9 else 1.0


def breadth_marginals(sids, tids, mapping: pl.DataFrame | None, smooth: float = 1.0):
    """Source mass = number of targets it links (unlinked: the median); target capacity = in-degree
    + smooth, rescaled to the same total. Uniform when there is no mapping."""
    n, m = len(sids), len(tids)
    if mapping is None or mapping.height == 0:
        return np.ones(n), np.full(m, n / m)
    si = {c: i for i, c in enumerate(sids)}
    tj = {c: j for j, c in enumerate(tids)}
    out = np.zeros(n)
    ind = np.zeros(m)
    for s, t in zip(mapping["source_id"].to_list(), mapping["target_id"].to_list()):
        if s in si and t in tj:
            out[si[s]] += 1
            ind[tj[t]] += 1
    med = np.median(out[out > 0]) if (out > 0).any() else 1.0
    a = np.where(out > 0, out, med)
    b = ind + smooth
    return a, b * a.sum() / b.sum()


def _kmeans(X: np.ndarray, k: int, seed: int = 0, iters: int = 50) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cen = X[rng.choice(len(X), 1)]
    for _ in range(1, k):  # k-means++
        d = np.min(((X[:, None, :] - cen[None]) ** 2).sum(-1), axis=1)
        cen = np.vstack([cen, X[rng.choice(len(X), 1, p=d / d.sum() if d.sum() > 0 else None)]])
    for _ in range(iters):
        lab = np.argmin(((X[:, None, :] - cen[None]) ** 2).sum(-1), axis=1)
        new = np.array([X[lab == c].mean(0) if (lab == c).any() else cen[c] for c in range(k)])
        if np.allclose(new, cen):
            break
        cen = new
    return lab, cen


def cocluster_strata(S: np.ndarray, k: int | None = None, top: int = 2, seed: int = 0):
    """Spectral co-clustering of the bipartite similarity graph (Dhillon 2001, KDD): both corpora
    get concept strata from the same embedding. Each clause keeps its `top` nearest strata, so a
    pair is 'related' when they share one. Returns (src_tags, tgt_tags) as boolean (n, k), (m, k)."""
    S = np.clip(np.asarray(S, float), 0, None) + 1e-9
    n, m = S.shape
    k = k or max(2, int(round(np.sqrt(n + m) / 2)))
    d1, d2 = S.sum(1), S.sum(0)
    A = S / np.sqrt(d1)[:, None] / np.sqrt(d2)[None, :]
    l = max(1, int(np.ceil(np.log2(k))))
    U, _, Vt = np.linalg.svd(A, full_matrices=False)
    Z = np.vstack([U[:, 1:l + 1] / np.sqrt(d1)[:, None], Vt[1:l + 1].T / np.sqrt(d2)[:, None]])
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    _, cen = _kmeans(Z, k, seed)
    dist = ((Z[:, None, :] - cen[None]) ** 2).sum(-1)
    near = np.argsort(dist, axis=1)[:, :top]
    tags = np.zeros((n + m, k), bool)
    tags[np.arange(n + m)[:, None], near] = True
    return tags[:n], tags[n:]


def _structure_mats(src_sim, tgt_sim, src_groups, tgt_groups, how: str):
    if how == "groups" and src_groups is not None and tgt_groups is not None:
        g1, g2 = np.asarray(src_groups), np.asarray(tgt_groups)
        return (g1[:, None] != g1[None, :]).astype(float), (g2[:, None] != g2[None, :]).astype(float)
    if src_sim is None or tgt_sim is None:
        raise ValueError("structure needs intra-corpus similarities (src_sim, tgt_sim) or groups")
    return 1.0 - np.clip(src_sim, 0, 1), 1.0 - np.clip(tgt_sim, 0, 1)


def _solve(C, a, b, eps, tau_a, tau_b, cfg: OTConfig):
    """One (un)balanced or partial solve with the KL(T | a x b) reference: the cost is shifted by
    -eps log(a_i b_j), which is what makes the result independent of how many clauses each side has."""
    Cs = C - eps * (np.log(a)[:, None] + np.log(b)[None, :])
    if cfg.topk:
        ip, ix, cv = core.topk_csr(C, cfg.topk)  # sparsify on the raw cost, solve on the shifted one
        rows = np.repeat(np.arange(len(a)), np.diff(ip))
        cs = Cs[rows, ix]
        if cfg.mode == "partial":
            mass = cfg.mass * min(a.sum(), b.sum())
            P = B.partial_sparse(ip, ix, cs, a, b, mass, eps, cfg.max_iter, cfg.tol, cfg.backend)
        else:
            P = B.sinkhorn_sparse(ip, ix, cs, a, b, eps, tau_a, tau_b, cfg.max_iter, cfg.tol, cfg.backend)
        T = np.zeros(C.shape)
        T[rows, ix] = P.plan_sparse(ip, ix, cs)
        return T, P
    if cfg.mode == "partial":
        mass = cfg.mass * min(a.sum(), b.sum())
        P = B.partial(Cs, a, b, mass, eps, cfg.max_iter, cfg.tol, cfg.backend)
    else:
        P = B.sinkhorn(Cs, a, b, eps, tau_a, tau_b, cfg.max_iter, cfg.tol, cfg.backend)
    return P.plan(Cs), P


def transport(S: np.ndarray, cfg: OTConfig | None = None, *, sids=None, tids=None, mapping=None,
              strata=None, src_sim=None, tgt_sim=None, src_groups=None, tgt_groups=None) -> Alignment:
    """Solve OT on a similarity matrix S (n sources x m targets, higher = more alike)."""
    cfg = cfg or OTConfig()
    S = np.asarray(S, float)
    n, m = S.shape
    spread = similarity_spread(S)
    eps = cfg.eps
    if cfg.mode == "balanced":
        tau_a = tau_b = np.inf
    else:
        tau_a = cfg.tau
        tau_b = cfg.tau if cfg.tau_b is None else cfg.tau_b
    if cfg.marginals == "breadth":
        a, b = breadth_marginals(sids, tids, mapping, cfg.breadth_smooth)
    else:
        a, b = np.ones(n), np.full(m, n / m)
    if cfg.mode == "balanced":
        b = b * a.sum() / b.sum()
    # label-free cost scale: 0 = as good as a typical source's best match, 1 = one 'spread' worse.
    # Without it an absolute 1 - S makes 'is any match good enough to move mass' depend on the
    # corpus pair's overall similarity level (paraphrased EU-US text sits far below NIST-NIST).
    ref = float(np.median(S.max(axis=1)))
    C = (ref - S) / spread
    if cfg.mask or strata is not None:
        st, tt = strata if strata is not None else cocluster_strata(S, cfg.mask_clusters)
        related = (st.astype(float) @ tt.astype(float).T) > 0
        C = C + np.where(related, 0.0, cfg.mask_penalty)
    T, P = _solve(C, a, b, eps, tau_a, tau_b, cfg)
    iters = P.iters
    if cfg.structure > 0:
        # fused Gromov-Wasserstein by linearisation (Vayer et al. 2019; the unbalanced inner solve
        # follows the block-coordinate scheme of Thual et al. 2022): with square loss
        # L(D1, D2) (x) T = D1^2 p 1' + 1 q' D2^2' - 2 D1 T D2', p = T 1, q = T' 1
        D1, D2 = _structure_mats(src_sim, tgt_sim, src_groups, tgt_groups, cfg.structure_from)
        al = cfg.structure
        for _ in range(cfg.structure_iters):
            p, q = T.sum(1), T.sum(0)
            tot = max(T.sum(), 1e-12)
            G = ((D1 ** 2) @ p)[:, None] + ((D2 ** 2) @ q)[None, :] - 2.0 * D1 @ T @ D2.T
            G = G / tot
            G = (G - G.mean()) / (G.std() + 1e-12) if G.std() > 0 else G * 0  # same units as C
            Cf = (1 - al) * C + al * G
            Tn, P = _solve(Cf, a, b, eps, tau_a, tau_b, cfg)
            iters += P.iters
            delta = np.abs(Tn - T).sum() / tot
            T = Tn
            if delta < 1e-4:
                break
    rm, cm = T.sum(1), T.sum(0)
    return Alignment(
        plan=T, a=a, b=b,
        source_gap=np.minimum(1.0 - rm / a, 1.0), target_gap=np.minimum(1.0 - cm / b, 1.0),
        spread=spread, eps=eps, iters=iters, converged=P.converged, backend=P.backend,
        params=asdict(cfg),
    )


def conformal_gap_pvalues(score: np.ndarray, calib: np.ndarray) -> np.ndarray:
    """p_i = (1 + #{calibration >= score_i}) / (1 + n_cal): small when clause i is less matched than
    the clauses the mapping covers."""
    cal = np.sort(np.asarray(calib, float))
    ge = len(cal) - np.searchsorted(cal, score, side="left")
    return (1.0 + ge) / (1.0 + len(cal))


def bh(p: np.ndarray, alpha: float) -> np.ndarray:
    p = np.asarray(p, float)
    if p.size == 0:
        return np.zeros(0, bool)
    o = np.argsort(p)
    thr = alpha * np.arange(1, p.size + 1) / p.size
    ok = p[o] <= thr
    k = np.max(np.nonzero(ok)[0]) + 1 if ok.any() else 0
    out = np.zeros(p.size, bool)
    out[o[:k]] = True
    return out


# ----------------------------------------------------------------------------- public API


def _corpus(x):
    from ..io import load_corpus

    return x if isinstance(x, pl.DataFrame) else load_corpus(x)


def align(source, target, mapping=None, config: OTConfig | None = None, *, similarity="tfidf",
          alpha: float = 0.1, strata=None, structure_sims=None, groups=None, keep_alignment: bool = True) -> Result:
    """Align two corpora by optimal transport and report gaps on both sides and weak links.

    source, target   clause tables (clause_id, text) or anything lblkit.io.load_corpus reads
    mapping          optional existing links (source_id, target_id): scored for weak links, and used
                     as the 'covered' calibration set and for breadth marginals
    similarity       "tfidf" (lblkit's own), a precomputed (n, m) matrix, or f(texts_a, texts_b)
    alpha            false-discovery target for likely-gap calls
    strata           optional (src_tags, tgt_tags) boolean concept matrices (e.g. EuroVoc / FIBO)
    groups           optional (src_groups, tgt_groups) clause hierarchy labels for structure="groups"
    """
    from ..methods.tfidf_word import tfidf_word as tfidf_matrix

    cfg = config or OTConfig()
    src, tgt = _corpus(source), _corpus(target)
    sids, tids = src["clause_id"].to_list(), tgt["clause_id"].to_list()
    a_txt, b_txt = src["text"].to_list(), tgt["text"].to_list()
    if isinstance(similarity, np.ndarray):
        S = similarity
    elif callable(similarity):
        S = np.asarray(similarity(a_txt, b_txt), float)
    else:
        S = tfidf_matrix(a_txt, b_txt)
    mp = None
    id_warnings: list[str] = []
    if mapping is not None:
        from ..io import load_mapping

        mp = mapping if isinstance(mapping, pl.DataFrame) else load_mapping(mapping)
        mp = mp.select("source_id", "target_id")
        from ..io import reconcile_ids

        mp = reconcile_ids(mp, sids, tids, id_warnings)
    ssim = tsim = None
    if cfg.structure and cfg.structure_from == "text":
        if structure_sims is not None:
            ssim, tsim = structure_sims
        elif callable(similarity):
            ssim, tsim = similarity(a_txt, a_txt), similarity(b_txt, b_txt)
        else:
            ssim, tsim = tfidf_matrix(a_txt, a_txt), tfidf_matrix(b_txt, b_txt)
    al = transport(S, cfg, sids=sids, tids=tids, mapping=mp, strata=strata, src_sim=ssim, tgt_sim=tsim,
                   src_groups=groups[0] if groups else None, tgt_groups=groups[1] if groups else None)
    method = f"ot:{cfg.tag()}"
    findings: list[Finding] = []
    linked_s = set(mp["source_id"].to_list()) if mp is not None else set()
    linked_t = set(mp["target_id"].to_list()) if mp is not None else set()
    from ..gaps.text import is_placeholder

    for side, ids, gap, linked, kind, txt in (("source", sids, al.source_gap, linked_s, "uncovered", a_txt),
                                              ("target", tids, al.target_gap, linked_t, "unmapped_target", b_txt)):
        hold = {i for i, t in enumerate(txt) if is_placeholder(t)}  # a skipped table or figure: nothing to test
        for i in sorted(hold):
            findings.append(Finding(kind=kind, score=0.0, severity="info", label="placeholder", method=method,
                                    reason="A placeholder for content the reader skipped (a table or figure), so there "
                                           "is no text to compare. Check the original document.",
                                    source=[ids[i]] if side == "source" else [], target=[ids[i]] if side == "target" else []))
        cal_idx = np.array([i for i, c in enumerate(ids) if c in linked and i not in hold], int)
        test_idx = np.array([i for i, c in enumerate(ids) if c not in linked and i not in hold], int)
        if mp is None or len(cal_idx) < 1 / alpha or len(test_idx) == 0:
            for i in test_idx if mp is not None else [i for i in range(len(ids)) if i not in hold]:
                findings.append(_gap_finding(kind, side, ids[i], gap[i], None, False, method, al))
            continue
        p = conformal_gap_pvalues(gap[test_idx], gap[cal_idx])
        rej = bh(p, alpha)
        for i, pi, r in zip(test_idx, p, rej):
            findings.append(_gap_finding(kind, side, ids[i], gap[i], float(pi), bool(r), method, al))
    if mp is not None:
        si = {c: i for i, c in enumerate(sids)}
        tj = {c: j for j, c in enumerate(tids)}
        pairs = [(s, t) for s, t in zip(mp["source_id"].to_list(), mp["target_id"].to_list()) if s in si and t in tj]
        if pairs:
            sc = al.link_score(np.array([si[s] for s, _ in pairs]), np.array([tj[t] for _, t in pairs]))
            for (s, t), v in zip(pairs, sc):
                if v >= 0.5:
                    findings.append(Finding(
                        kind="weak_link", score=float(v), method=method, source=[s], target=[t],
                        severity="medium" if v >= 0.9 else "low",
                        reason=(f"The transport plan sends {s} only {1 - v:.0%} of the mass an even split over "
                                f"its linked targets would give {t}, so the link has little support."),
                        evidence={"plan_share_of_fair_share": float(1 - v)}))
    res = Result(
        tool="ot", findings=findings,
        inputs={"source": f"{len(sids)} clauses", "target": f"{len(tids)} clauses",
                "mapping": f"{mp.height} links" if mp is not None else "none"},
        params={**asdict(cfg), "alpha": alpha},
        # an unbalanced plan may move more than a clause's own mass to a near-duplicate (its row sum
        # exceeds a_i); the shares count each clause's mass at most once, so they stay in [0, 1], and
        # mass_moved_ratio reports the plan's total against the source mass
        summary={"transported_share_source": float(np.minimum(al.plan.sum(1), al.a).sum() / al.a.sum()),
                 "transported_share_target": float(np.minimum(al.plan.sum(0), al.b).sum() / al.b.sum()),
                 "mass_moved_ratio": float(al.plan.sum() / al.a.sum()),
                 "gap_test": "conformal + BH against the linked clauses" if mp is not None else
                             "none (no mapping to calibrate against): rank clauses by score",
                 "likely_gaps_source": sum(f.label == "likely_gap" and f.kind == "uncovered" for f in findings),
                 "likely_holes_target": sum(f.label == "likely_gap" and f.kind == "unmapped_target" for f in findings)},
        metrics={"iters": al.iters, "converged": al.converged, "backend": al.backend, "spread": al.spread},
        warnings=id_warnings,
    ).finalize()
    if keep_alignment:
        res.alignment = al  # type: ignore[attr-defined]
    return res


def _gap_finding(kind, side, cid, g, p, rejected, method, al):
    other = "target" if side == "source" else "source"
    if p is None:
        label, reason = None, (f"{max(g, 0):.0%} of {cid}'s mass found no counterpart in the {other} corpus "
                               f"(untested: no mapping to compare against).")
    else:
        label = "likely_gap" if rejected else "undetermined"
        reason = (f"{max(g, 0):.0%} of {cid}'s mass found no counterpart in the {other} corpus; clauses the mapping "
                  f"covers leave this much unmatched with probability {p:.2f}.")
    return Finding(kind=kind, score=float(min(max(g, 0.0), 1.0)), reason=reason, method=method,
                   source=[cid] if side == "source" else [], target=[cid] if side == "target" else [],
                   label=label, severity="high" if rejected else "info",
                   evidence={"unmatched_share": float(g), **({"p": p} if p is not None else {})})
