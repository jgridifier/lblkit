"""Sheaf consistency for corpus-to-corpus mappings.

The picture
-----------
Put a small vector on every source clause: its *landing distribution*, a weight on every target
clause saying where that source clause lands. The mapping gives one such vector per mapped source
(its linked targets). A cellular sheaf asks these local pieces to agree along edges: two source
clauses that sit together (siblings in the section tree, or clauses that share targets) should
land near each other, where "near" is read in the target corpus (its section tree and which
targets get cited together). A *global section* is an assignment that agrees everywhere; the
sheaf Laplacian measures how far the observed mapping is from one, and the harmonic extension
fills in a clause's landing spot from its neighbours.

A link (s, t) is then scored by asking the rest of the sheaf where s should land, with every link
of s removed from the evidence (leave-one-source-out), and comparing that with t. Four channels
give s a predicted landing distribution over the candidate targets:

    text      tf-idf similarity of s to each target (row-normalised to max 1)
    tree      s's *other* targets, blurred along the target section tree (ids such as ac-2.3 sit
              under ac-2 under ac; the tree is read off the clause ids, idf-weighted so a prefix
              every clause shares says nothing)
    cocite    s's other targets, blurred along co-citation (targets the *other* sources cite
              together with them)
    section   the harmonic extension: the landing spots of s's neighbours (section-tree siblings
              and sources that share s's other targets), smoothed over the source graph by solving
              (D + lam L) Z = D Y, where L is the source-graph Laplacian and Y the other sources'
              landing spots blurred along the target structure

Each structural channel is put on a log scale, log(eps + v / max v). The channels are combined as a
conditional-logit model, p(t | s) proportional to exp(sum_k w_k f_k(t)), over the candidate targets
(every target except s's other linked targets). The weights w >= 0 are fitted on the mapping
itself by maximum likelihood: no labels, no tuning per corpus. A channel that does not predict
the mapping's own links (a flat section tree, a one-to-one mapping with no co-citation) gets a
weight near zero, and the method falls back to text.

A link's discord is -log p(t | s) relative to the best candidate (log-sum-exp minus the link's own
logit). The per-channel breakdown w_k (f_k(best other) - f_k(t)) says which kind of evidence
disagrees with the link: wording, the section tree, co-citation, or the neighbours.

The mapping-level consistency index is the mean discord, set against the same mean for the text
channel alone, so it reads "how much worse does this mapping glue together than its wording
predicts".

Hot loops are plain NumPy over dense arrays (_kernel_*); corpora of a few thousand clauses fit in
memory. Nothing here reads labels.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import polars as pl

CHANNELS = ("text", "tree", "cocite", "section")

_TOK = re.compile(r'"[^"]*"|[A-Za-z]+|\d+')


@dataclass(frozen=True)
class SheafConfig:
    eps: float = 0.05  # floor inside log(eps + v): how hard a structural channel can veto a target
    lam: float = 1.0  # smoothing strength of the harmonic extension over the source graph
    harmonic: bool = True  # False: the section channel uses the neighbours' own landing spots, no solve
    channels: tuple[str, ...] = CHANNELS  # drop a channel by leaving it out
    ridge: float = 1e-2  # L2 penalty on the channel weights
    order: float = 0.0  # weight of reading-order edges (clause i -- clause i+1) in the source graph
    score: str = "lse"  # "lse": -log p(t | s); "max": best candidate logit minus the link's


# ----------------------------------------------------------------------------- structure


def _ancestors(cid: str) -> list[str]:
    segs = [s.lower().lstrip("0") or "0" for s in _TOK.findall(str(cid))]
    return ["/".join(segs[:k]) for k in range(1, len(segs) + 1)]


def id_tree_kernel(ids: Sequence[str]) -> np.ndarray:
    """Section-tree affinity read off clause ids: cosine of idf-weighted ancestor sets.

    '53:ac-2.3' has ancestors 53, 53/ac, 53/ac/2, 53/ac/2/3. A prefix every clause shares has idf 0,
    and a clause's own leaf (shared with no one) is dropped, so the kernel says "same branch" and
    nothing else. Flat ids ('Article 7') give a zero kernel: the channel then carries no weight."""
    anc = [_ancestors(c) for c in ids]
    vocab: dict[str, int] = {}
    for a in anc:
        for x in a:
            vocab.setdefault(x, len(vocab))
    n = len(ids)
    A = np.zeros((n, max(len(vocab), 1)))
    for i, a in enumerate(anc):
        for x in a:
            A[i, vocab[x]] = 1.0
    df = A.sum(0)
    keep = df > 1
    idf = np.where(keep, np.log(n / np.maximum(df, 1.0)), 0.0)
    A = A * idf
    nrm = np.linalg.norm(A, axis=1, keepdims=True)
    A = np.divide(A, nrm, out=np.zeros_like(A), where=nrm > 0)
    return A @ A.T


def _kernel_cosine_rows(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = np.divide(X, n, out=np.zeros_like(X), where=n > 0)
    return Xn @ Xn.T


def _kernel_harmonic(W: np.ndarray, Y: np.ndarray, has: np.ndarray, lam: float) -> np.ndarray:
    """Harmonic extension on a graph: argmin sum_i has_i |z_i - y_i|^2 + lam sum_ij W_ij |z_i - z_j|^2."""
    L = np.diag(W.sum(1)) - W
    D = np.diag(has.astype(float) + 1e-6)
    return np.linalg.solve(D + lam * L, D @ Y)


def _norm_log(v: np.ndarray, eps: float) -> np.ndarray:
    m = v.max()
    return np.log(eps + (v / m if m > 0 else v))


# ----------------------------------------------------------------------------- features


def _similarity(src: pl.DataFrame, tgt: pl.DataFrame, similarity) -> np.ndarray:
    if similarity is None:
        from lblkit.methods.tfidf_word import tfidf_word

        return tfidf_word(src["text"].to_list(), tgt["text"].to_list())
    if callable(similarity):
        return np.asarray(similarity(src["text"].to_list(), tgt["text"].to_list()), float)
    return np.asarray(similarity, float)


def link_features(S: np.ndarray, sids: Sequence[str], tids: Sequence[str], a: np.ndarray, b: np.ndarray,
                  cfg: SheafConfig = SheafConfig(), extra_sources: Sequence[int] = (), blind: bool = False):
    """Channel features for every link (a[i], b[i]) and, optionally, for unmapped sources.

    Returns (F, cand, F_extra): F is (n_links, n_channels, n_targets), cand the candidate mask per
    link (all targets except the source's other linked targets), F_extra the features of each
    source in extra_sources predicted from its neighbours alone (no links of its own). With
    blind=True every mapped source is also treated as unmapped (own links ignored, all targets are
    candidates): the training set for placing unmapped clauses."""
    ns, nt = len(sids), len(tids)
    S = np.asarray(S, float)
    M = np.zeros((ns, nt))
    M[a, b] = 1.0
    Sm = S / np.maximum(S.max(1, keepdims=True), 1e-12)
    Kt_tree = id_tree_kernel(tids)
    Ks_tree = id_tree_kernel(sids)
    if cfg.order > 0:
        i = np.arange(ns - 1)
        Ks_tree[i, i + 1] += cfg.order
        Ks_tree[i + 1, i] += cfg.order
    np.fill_diagonal(Ks_tree, 0.0)
    P_tree = M @ Kt_tree
    C = M.T @ M
    d = np.diag(C).copy()
    chans = cfg.channels
    K = len(chans)
    F = np.zeros((len(a), K, nt))
    cand = np.ones((len(a), nt), bool)

    # co-link cosine between sources: removing source s from the graph only deletes its row and
    # column, so it is computed once (was recomputed per source)
    Wco_full = _kernel_cosine_rows(M)
    np.fill_diagonal(Wco_full, 0.0)
    W_full = Ks_tree + Wco_full
    has_full = M.sum(1) > 0

    def per_source(s: int, links: list[int]):
        ds = d - M[s]
        rs = np.where(ds > 0, 1.0 / np.sqrt(np.maximum(ds, 1e-12)), 0.0)
        others = np.array([i for i in range(ns) if i != s], dtype=int)
        Mo = M[others]
        Xo = Mo * rs
        W = W_full[np.ix_(others, others)]
        Dh = has_full[others].astype(float) + 1e-6
        A = np.diag(Dh) + cfg.lam * (np.diag(W.sum(1)) - W)  # harmonic system, symmetric positive definite

        def landing(ws: np.ndarray) -> np.ndarray:
            """ws @ Z with Z = A^-1 D Y and Y = (P_tree + co-citation) / 2 on the other sources, without
            forming Z: one solve with ws, then vector products (A is symmetric)."""
            v = (np.linalg.solve(A, ws) if cfg.harmonic else ws) * (Dh if cfg.harmonic else 1.0)
            q = v @ Xo
            yco = ((q @ M.T) @ M - (q @ M[s]) * M[s]) * rs
            return 0.5 * (v @ P_tree[others] + yco)

        out = []
        for e in links:
            own = M[s].copy() if e != -2 else np.zeros(nt)  # -2: as if s were unmapped
            if e >= 0:
                own[b[e]] = 0.0
            n_own = own.sum()
            col = (Mo @ own) / max(n_own, 1.0)
            ws = Ks_tree[s, others] + col
            nb = landing(ws) / ws.sum() if ws.sum() > 0 else np.zeros(nt)
            f = []
            for ch in chans:
                if ch == "text":
                    f.append(Sm[s])
                elif ch == "tree":
                    f.append(_norm_log(own @ Kt_tree, cfg.eps))
                elif ch == "cocite":
                    w = own * rs
                    v = (w @ C - (w @ M[s]) * M[s]) * rs
                    f.append(_norm_log(v, cfg.eps))
                elif ch == "section":
                    f.append(_norm_log(nb, cfg.eps))
                else:
                    raise ValueError(f"unknown channel {ch!r}; use {CHANNELS}")
            out.append((np.stack(f), own == 0))
        return out

    for s in np.unique(a):
        links = [int(e) for e in np.where(a == s)[0]]
        if blind:
            f, _ = per_source(int(s), [-2])[0]
            for e in links:
                F[e] = f
            continue
        for e, (f, c) in zip(links, per_source(int(s), links)):
            F[e] = f
            cand[e] = c
    F_extra = np.stack([per_source(int(s), [-1])[0][0] for s in extra_sources]) if len(extra_sources) else \
        np.zeros((0, K, nt))
    return F, cand, F_extra


# ----------------------------------------------------------------------------- weights


def _kernel_loglik(w: np.ndarray, F: np.ndarray, cand: np.ndarray, b: np.ndarray, ridge: float):
    K = len(w)
    ll = -0.5 * ridge * w @ w
    g = -ridge * w
    H = -ridge * np.eye(K)
    for i in range(F.shape[0]):
        X = F[i][:, cand[i]]
        u = w @ X
        mx = u.max()
        p = np.exp(u - mx)
        z = p.sum()
        p /= z
        ft = F[i][:, b[i]]
        ll += w @ ft - (mx + np.log(z))
        m = X @ p
        g += ft - m
        H -= (X * p) @ X.T - np.outer(m, m)
    return ll, g, H


def fit_channel_weights(F: np.ndarray, cand: np.ndarray, b: np.ndarray, ridge: float = 1e-2,
                        iters: int = 60) -> np.ndarray:
    """Channel weights w >= 0 maximising the conditional likelihood of the mapping's own links
    (projected Newton with backtracking). Label-free: a few wrong links barely move it."""
    K = F.shape[1]
    w = np.ones(K)
    if F.shape[0] == 0:
        return w
    ll, g, H = _kernel_loglik(w, F, cand, b, ridge)
    for _ in range(iters):
        free = ~((w <= 0) & (g < 0))
        step = np.zeros(K)
        if free.any():
            step[free] = -np.linalg.solve(H[np.ix_(free, free)], g[free])
        t, nw, nll = 1.0, w, ll
        while t > 1e-6:
            nw = np.maximum(w + t * step, 0.0)
            nll, ng, nH = _kernel_loglik(nw, F, cand, b, ridge)
            if nll >= ll - 1e-10:
                break
            t *= 0.5
        if t <= 1e-6 or nll - ll < 1e-7:
            if nll > ll:
                w = nw
            break
        w, ll, g, H = nw, nll, ng, nH
    return w


# ----------------------------------------------------------------------------- public API


def _index(src, tgt, mapping):
    sids = src["clause_id"].cast(pl.Utf8).to_list()
    tids = tgt["clause_id"].cast(pl.Utf8).to_list()
    si = {x: i for i, x in enumerate(sids)}
    tj = {x: j for j, x in enumerate(tids)}
    mp = mapping.select(pl.col("source_id").cast(pl.Utf8), pl.col("target_id").cast(pl.Utf8))
    mp = mp.filter(pl.col("source_id").is_in(list(si)) & pl.col("target_id").is_in(list(tj)))
    mp = mp.unique(maintain_order=True)
    a = np.array([si[s] for s in mp["source_id"]], dtype=int)
    b = np.array([tj[t] for t in mp["target_id"]], dtype=int)
    return sids, tids, mp, a, b


def _discord(w, F, cand, b, mode):
    n = F.shape[0]
    score = np.zeros(n)
    best = np.zeros(n, dtype=int)
    parts = np.zeros((n, F.shape[1]))
    for i in range(n):
        u = w @ F[i]
        uc = np.where(cand[i], u, -np.inf)
        j = int(np.argmax(np.where(np.arange(len(u)) == b[i], -np.inf, uc)))
        mx = uc.max()
        lse = mx + np.log(np.exp(uc[cand[i]] - mx).sum())
        score[i] = (lse if mode == "lse" else mx) - u[b[i]]
        best[i] = j
        parts[i] = w * (F[i][:, j] - F[i][:, b[i]])
    return score, best, parts


def score_links(src: pl.DataFrame, tgt: pl.DataFrame, mapping: pl.DataFrame, cfg: SheafConfig = SheafConfig(),
                similarity: Callable | np.ndarray | None = None) -> pl.DataFrame:
    """Per-link discord (higher = more likely wrong) with what disagrees.

    Columns: source_id, target_id, score, p (probability of the link's target among the
    candidates), best_alternative (the candidate the rest of the mapping prefers), and one
    disagree_<channel> column per channel (how much that channel prefers best_alternative)."""
    sids, tids, mp, a, b = _index(src, tgt, mapping)
    S = _similarity(src, tgt, similarity)
    F, cand, _ = link_features(S, sids, tids, a, b, cfg)
    w = fit_channel_weights(F, cand, b, cfg.ridge)
    score, best, parts = _discord(w, F, cand, b, cfg.score)
    lse_score = score if cfg.score == "lse" else _discord(w, F, cand, b, "lse")[0]
    out = mp.with_columns(
        pl.Series("score", score),
        pl.Series("p", np.exp(-lse_score)),
        pl.Series("best_alternative", [tids[j] for j in best]),
        *[pl.Series(f"disagree_{c}", parts[:, k]) for k, c in enumerate(cfg.channels)],
    )
    return out


def consistency(src: pl.DataFrame, tgt: pl.DataFrame, mapping: pl.DataFrame, cfg: SheafConfig = SheafConfig(),
                similarity: Callable | np.ndarray | None = None) -> dict:
    """One number for the whole mapping, plus where it tears.

    index        mean link discord (-log p) under the fitted sheaf; lower = glues together better
    text_index   the same mean with the text channel alone (its own fitted weight)
    excess       index - text_index (negative when structure explains the links better than wording)
    weights      fitted channel weights, a readout of which structure the mapping actually follows
    sources      per source clause: mean discord of its links, worst first"""
    sids, tids, mp, a, b = _index(src, tgt, mapping)
    S = _similarity(src, tgt, similarity)
    F, cand, _ = link_features(S, sids, tids, a, b, cfg)
    w = fit_channel_weights(F, cand, b, cfg.ridge)
    sc, _, _ = _discord(w, F, cand, b, "lse")
    k = list(cfg.channels).index("text") if "text" in cfg.channels else None
    text_index = float("nan")
    if k is not None:
        Ft = F[:, [k], :]
        wt = fit_channel_weights(Ft, cand, b, cfg.ridge)
        text_index = float(_discord(wt, Ft, cand, b, "lse")[0].mean())
    per = (mp.with_columns(pl.Series("discord", sc)).group_by("source_id")
           .agg(pl.col("discord").mean(), pl.len().alias("links")).sort("discord", descending=True))
    idx = float(sc.mean()) if len(sc) else float("nan")
    return {"index": idx, "text_index": text_index, "excess": idx - text_index,
            "weights": dict(zip(cfg.channels, map(float, w))), "sources": per}


def suggest_targets(src: pl.DataFrame, tgt: pl.DataFrame, mapping: pl.DataFrame, k: int = 5,
                    sources: Sequence[str] | None = None, cfg: SheafConfig = SheafConfig(),
                    similarity: Callable | np.ndarray | None = None) -> pl.DataFrame:
    """Where should an unmapped source clause land? Text plus the harmonic landing spot of its
    section-tree neighbours. The channel weights are fitted on the mapped clauses with their own
    links hidden (the same task: place a clause from its wording and its neighbours alone).

    sources: ids to place (default: every source clause with no link). Returns source_id, rank,
    target_id, p."""
    sids, tids, mp, a, b = _index(src, tgt, mapping)
    S = _similarity(src, tgt, similarity)
    mapped = set(a.tolist())
    want = [s for s in (sources if sources is not None else sids)]
    idx = [sids.index(s) for s in want if s in sids and sids.index(s) not in mapped]
    F, cand, Fx = link_features(S, sids, tids, a, b, cfg, extra_sources=idx, blind=True)
    w = fit_channel_weights(F, cand, b, cfg.ridge)
    rows = []
    for r, s in enumerate(idx):
        u = w @ Fx[r]
        p = np.exp(u - u.max())
        p /= p.sum()
        top = np.argsort(-u)[:k]
        rows += [{"source_id": sids[s], "rank": i + 1, "target_id": tids[j], "p": float(p[j])} for i, j in enumerate(top)]
    schema = {"source_id": pl.Utf8, "rank": pl.Int64, "target_id": pl.Utf8, "p": pl.Float64}
    return pl.DataFrame(rows, schema=schema)
