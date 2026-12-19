"""Coverage holes: whole regions of one corpus that the other side does not cover.

What's ours
-----------
The starting point is sensor-network coverage (de Silva & Ghrist 2007): sensors each cover a
disc, and a hole in coverage shows up as a loop of sensors that rings an empty middle. Applied
to two rulebooks that picture breaks in three places, and each fix below is ours:

1. **The middle is observed.** Sensors never see the hole's interior; we do: the uncovered
   source clauses are right there. So instead of hunting for H1 loops around an empty middle we
   take H0 (connected regions) of the *superlevel sets of a coverage field* on the source graph.
   The covered clauses that touch a region are its ring, the de Silva-Ghrist fence.
2. **"Covered" is calibrated, not a radius.** A sensor's disc has a radius; a clause's coverage
   has none. The field is each clause's split-conformal p-value (lblkit.gaps): how unlike real
   matches its best counterpart is, measured against the pair's own linked clauses. So the same
   code works on a same-drafter pair (NIST, similarities near 1) and a separately drafted one
   (EU-US, similarities near 0.2) with no threshold to set.
3. **The merge tree is the search space of a scan statistic.** Epidemiology's spatial scan
   (Kulldorff 1997) finds clusters of excess cases by scanning circles of every radius and
   calibrating the best one by permutation. Circles need a metric and a radius list; we scan the
   components of the superlevel filtration instead (every region the topology says is a
   connected blob of low coverage, at every level), score each with the exact tail of a Gamma
   sum of -log p (Fisher's method for a region), and calibrate with Kulldorff's max statistic,
   so a reported hole comes with a p-value that already pays for the search. The null draws are
   not shuffles of the observed values (which would lose all power when the unlinked clauses
   are mostly the hole) but fresh conformal p-values made the same way as the real ones, so the
   hole's p-value is valid under the same exchangeability the per-clause test relies on.
4. **Pooling finds the region the clause test cannot.** One clause with p = 0.15 is nothing;
   five neighbouring clauses at p = 0.15 each are a hole (p about 0.05 before the search
   correction). That is what lets the method name a topic gap on pairs where the per-clause test
   flags none of its clauses.
5. **Two layers, each with its own error rate.** A hole's q-value is a claim about the region
   ("this region holds real gaps"), not about every clause in it, so the two are kept apart:
   clause verdicts stay the per-clause conformal test with BH (FDR at the clause level), and
   hole membership is reported beside them as a place to look. Lone gaps are never pushed down
   the list by a neighbour's evidence. (Our first version lifted every member by its hole's
   evidence; on practice pairs that hid lone gaps behind look-alike members, so we dropped it.)
6. **The shore says where the missing topic would sit.** The targets the ring's links land on
   are where the other side would have covered the hole; reported with every hole.

Which of these hold up on held-out pairs, and where it loses, is on the docs page
(docs/content/techniques/coverage-holes.md) and in eval/scores/coverage_holes.json.

The construction
----------------
    S_st   similarity of every source clause to every target (tf-idf by default)
    p_i    conformal p-value of max_t S_st[i, t] against the best linked similarity of each linked
           source (higher similarity = less strange); linked clauses are covered, e_i = 0
    e_i    -log p_i  (>= 0; under "this clause has a real match", p is super-uniform, so e_i is
           stochastically below an Exp(1) variable)
    G      source graph: k nearest neighbours by wording, plus section-tree siblings read off the
           clause ids (lblkit.sheaf.id_tree_kernel); undirected, unweighted for the topology
    filtration  add unlinked clauses in decreasing e; after each addition the component holding
           the new clause is a candidate region R (its members, its level, its peak)
    stat(R)  -log P(Gamma(|R|, 1) >= sum_{i in R} e_i), the exact Fisher-style tail
    holes  disjoint candidates of size >= 2, best stat first; p-value = rank of stat(R) among
           the maxima of null draws (graph and unlinked set fixed; each draw makes fresh
           conformal p-values exactly as the real ones are made, so the null is the conformal
           null itself); BH q
    clause flag  per-clause BH q <= alpha (the region layer never changes a clause verdict)
    in_hole      member of a hole with q <= alpha (region layer)

Hot loops are plain Python/NumPy; corpora of a few thousand clauses run in seconds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import polars as pl

from lblkit.gaps.calibrate import benjamini_hochberg, conformal_pvalues


@dataclass(frozen=True)
class HolesConfig:
    k: int = 5  # wording neighbours per clause in the source graph
    tree_min: float = 0.5  # id-tree kernel at or above which two clauses are section neighbours
    use_text: bool = True  # wording edges
    use_tree: bool = True  # section-tree edges
    field: str = "conformal"  # "conformal" (default) or "raw" (z-score of best similarity; ablation)
    search: str = "merge_tree"  # "merge_tree" (default), "balls" (fixed-size neighbourhoods; ablation)
    min_size: int = 2  # smallest region reported as a hole; singletons are the per-clause test's job
    max_holes: int = 25
    n_perm: int = 199
    null: str = "conformal"  # "conformal": Monte Carlo under the conformal null; "permute": shuffle e (ablation)
    alpha: float = 0.1
    seed: int = 0


@dataclass
class HolesResult:
    clauses: pl.DataFrame  # source_id, linked, best_sim, p, e, hole, hole_q, in_hole, clause_q, flag
    holes: pl.DataFrame  # hole, size, members, ring, shore, candidates, stat, persistence, p, q, level, peak
    params: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_result(self):
        """lblkit Result with one `coverage_hole` finding per hole at q <= alpha."""
        from lblkit.schema import Finding, Result

        alpha = self.params.get("alpha", 0.1)
        out = []
        for r in self.holes.iter_rows(named=True):
            if r["q"] > alpha:
                continue
            ring = ", ".join(r["ring"][:3]) or "no covered neighbour"
            shore = ", ".join(r["shore"][:3])
            reason = (f"{r['size']} neighbouring clauses all lack a convincing counterpart (q={r['q']:.3f}); "
                      f"covered clauses around them: {ring}"
                      + (f"; their links land on {shore}, where this topic would sit." if shore else "."))
            out.append(Finding(kind="coverage_hole", score=float(1 - r["q"]), reason=reason, method="coverage_holes",
                               source=list(r["members"]), target=list(r["shore"][:3]), label="likely_gap_region",
                               severity="high" if r["q"] <= alpha / 2 else "medium",
                               evidence={k: r[k] for k in ("ring", "shore", "candidates", "stat", "persistence", "p", "q")}))
        return Result(tool="holes", findings=out, params=self.params,
                      summary={"holes": len(out), "unlinked": int((~self.clauses["linked"]).sum()),
                               "flagged": int(self.clauses["flag"].sum()),
                               "in_holes": int(self.clauses["in_hole"].sum())},
                      warnings=self.warnings).finalize()


# ----------------------------------------------------------------------------- tails


def _log_factorials(n: int) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1, dtype=float)))])


def gamma_logsf(k: np.ndarray, x: np.ndarray) -> np.ndarray:
    """log P(Gamma(k, 1) >= x) for integer k >= 1, x >= 0: log(e^-x sum_{j<k} x^j / j!)."""
    k = np.asarray(k, int)
    x = np.asarray(x, float)
    if k.size == 0:
        return np.zeros(0)
    kmax = int(k.max())
    lf = _log_factorials(kmax)
    j = np.arange(kmax)
    lx = np.log(np.maximum(x, 1e-300))[:, None]
    T = j[None, :] * lx - lf[:kmax][None, :]
    T = np.where(j[None, :] < k[:, None], T, -np.inf)
    T[:, 0] = 0.0  # x^0 / 0! = 1, also when x = 0
    m = T.max(1, keepdims=True)
    return (m[:, 0] + np.log(np.exp(T - m).sum(1))) - x


def region_stat(k, x) -> np.ndarray:
    """Fisher-style region statistic: -log P(Gamma(k) >= sum of -log p)."""
    return -gamma_logsf(k, x)


# ----------------------------------------------------------------------------- inputs


def _similarity(a: list[str], b: list[str], similarity) -> np.ndarray:
    if similarity is None:
        from lblkit.methods.tfidf_word import tfidf_word

        return tfidf_word(a, b)
    if callable(similarity):
        return np.asarray(similarity(a, b), float)
    return np.asarray(similarity, float)


def source_graph(src: pl.DataFrame, cfg: HolesConfig = HolesConfig(), similarity=None) -> np.ndarray:
    """Boolean adjacency over source clauses: k nearest by wording, plus section-tree siblings."""
    from lblkit.sheaf import id_tree_kernel

    n = src.height
    A = np.zeros((n, n), bool)
    if cfg.use_text and n > 1:
        texts = src["text"].to_list()
        S = _similarity(texts, texts, similarity).copy()
        np.fill_diagonal(S, -np.inf)
        k = min(cfg.k, n - 1)
        nn = np.argpartition(-S, k - 1, axis=1)[:, :k]
        for i in range(n):
            for j in nn[i]:
                if S[i, j] > 0:
                    A[i, j] = A[j, i] = True
    if cfg.use_tree and n > 1:
        T = id_tree_kernel(src["clause_id"].to_list())
        np.fill_diagonal(T, 0.0)
        A |= T >= cfg.tree_min
    np.fill_diagonal(A, False)
    return A


def coverage_field(S: np.ndarray, sids: Sequence[str], tids: Sequence[str], mapping: pl.DataFrame,
                   kind: str = "conformal"):
    """Per source clause: linked?, best similarity, conformal p (1 for linked) and e = -log p (0 for linked)."""
    si = {c: i for i, c in enumerate(sids)}
    ti = {c: j for j, c in enumerate(tids)}
    linked = np.zeros(len(sids), bool)
    best_linked: dict[int, float] = {}
    for s, t in zip(mapping["source_id"].to_list(), mapping["target_id"].to_list()):
        if s in si and t in ti:
            i = si[s]
            linked[i] = True
            best_linked[i] = max(best_linked.get(i, -np.inf), float(S[i, ti[t]]))
    best = S.max(1) if S.shape[1] else np.zeros(len(sids))
    cal = np.array(list(best_linked.values()))
    p = np.ones(len(sids))
    un = ~linked
    if un.any() and len(cal):
        if kind == "raw":
            # ablation: how many spreads below the typical real match, mapped to a pseudo p
            med, mad = float(np.median(cal)), float(np.median(np.abs(cal - np.median(cal)))) * 1.4826 + 1e-9
            z = np.maximum(0.0, (med - best[un]) / mad)
            p[un] = np.exp(-z)
        else:
            p[un] = conformal_pvalues(best[un], cal, higher_is_stranger=False)
    e = np.where(un, -np.log(p), 0.0)
    return linked, best, p, e, len(cal)


# ----------------------------------------------------------------------------- the filtration


def _neighbours(A: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(A[i]) for i in range(A.shape[0])]


def _kernel_superlevel(e: np.ndarray, nbrs: list[np.ndarray], nodes: np.ndarray):
    """Add `nodes` in decreasing e; after each addition return (size, sum, root) of the new node's
    component. Union-find with path halving; only nodes in `nodes` ever become active."""
    n = len(e)
    parent = np.arange(n)
    size = np.ones(n, int)
    ssum = e.copy()
    active = np.zeros(n, bool)
    order = nodes[np.argsort(-e[nodes], kind="stable")]
    sizes = np.empty(len(order), int)
    sums = np.empty(len(order))
    roots = np.empty(len(order), int)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for step, v in enumerate(order):
        active[v] = True
        rv = v
        for u in nbrs[v]:
            if not active[u]:
                continue
            ru = find(u)
            if ru == rv:
                continue
            if size[ru] > size[rv]:
                ru, rv = rv, ru
            parent[ru] = rv
            size[rv] += size[ru]
            ssum[rv] += ssum[ru]
        sizes[step], sums[step], roots[step] = size[rv], ssum[rv], rv
    return order, sizes, sums, roots


def merge_tree_candidates(e: np.ndarray, A: np.ndarray, nodes: np.ndarray):
    """Every superlevel component (after each addition), with members, level and peak."""
    nbrs = _neighbours(A)
    order, sizes, sums, roots = _kernel_superlevel(e, nbrs, nodes)
    # rebuild member lists by replaying the unions (cheap next to the scoring)
    members: dict[int, list[int]] = {}
    peak: dict[int, float] = {}
    parent = {int(v): int(v) for v in nodes}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    active: set[int] = set()
    cands = []
    for v in order:
        v = int(v)
        active.add(v)
        members[v], peak[v] = [v], float(e[v])
        rv = v
        for u in nbrs[v]:
            u = int(u)
            if u not in active:
                continue
            ru = find(u)
            if ru == rv:
                continue
            if len(members[ru]) > len(members[rv]):
                ru, rv = rv, ru
            parent[ru] = rv
            members[rv] += members.pop(ru)
            peak[rv] = max(peak[rv], peak.pop(ru))
        cands.append((np.array(members[rv]), float(e[v]), peak[rv]))
    return cands


def ball_candidates(e: np.ndarray, A: np.ndarray, nodes: np.ndarray, radii=(1, 2, 3, 4, 5, 6, 8)):
    """Ablation: Kulldorff-style circles on the graph, the r unlinked clauses nearest (BFS) each one."""
    nbrs = _neighbours(A)
    pool = set(int(v) for v in nodes)
    cands = []
    for c in nodes:
        seen, frontier, ball = {int(c)}, [int(c)], [int(c)]
        while frontier and len(ball) < max(radii) + 1:
            nxt = []
            for v in frontier:
                for u in nbrs[v]:
                    u = int(u)
                    if u in pool and u not in seen:
                        seen.add(u)
                        nxt.append(u)
            nxt.sort(key=lambda u: -e[u])
            for u in nxt:
                if len(ball) < max(radii) + 1:
                    ball.append(u)
            frontier = nxt
        for r in radii:
            if r + 1 <= len(ball):
                mem = np.array(ball[: r + 1])
                cands.append((mem, float(e[mem].min()), float(e[mem].max())))
    return cands


def _null_e(e: np.ndarray, nodes: np.ndarray, n_cal: int, cfg: HolesConfig, rng: np.random.Generator) -> np.ndarray:
    """One draw of the evidence field under the null "every unlinked clause has a real match".

    conformal: the unlinked clauses' best similarities are exchangeable with the calibration
    clauses', so draw n_cal + m uniforms, rank the last m against the first n_cal, exactly as the
    real p-values were made (this keeps the dependence that a shared calibration set induces).
    permute: shuffle the observed e over the unlinked clauses (conditions on the values; ablation)."""
    eb = e.copy()
    if cfg.null == "permute" or cfg.field != "conformal":
        eb[nodes] = rng.permutation(e[nodes])
        return eb
    u = rng.random(n_cal + len(nodes))
    cal, test = np.sort(u[:n_cal]), u[n_cal:]
    p = (1.0 + np.searchsorted(cal, test, side="right")) / (n_cal + 1.0)
    eb[nodes] = -np.log(p)
    return eb


def _null_max(e: np.ndarray, A: np.ndarray, nodes: np.ndarray, n_cal: int, cfg: HolesConfig,
              rng: np.random.Generator) -> np.ndarray:
    """Largest region statistic (size >= min_size) in each null draw: Kulldorff's max statistic,
    so a hole's p-value pays for the search over every candidate region."""
    nbrs = _neighbours(A)
    out = np.zeros(cfg.n_perm)
    for b in range(cfg.n_perm):
        eb = _null_e(e, nodes, n_cal, cfg, rng)
        if cfg.search == "balls":
            cs = ball_candidates(eb, A, nodes)
            ks = np.array([len(m) for m, _, _ in cs])
            xs = np.array([eb[m].sum() for m, _, _ in cs])
        else:
            _, ks, xs, _ = _kernel_superlevel(eb, nbrs, nodes)
        keep = ks >= cfg.min_size
        out[b] = region_stat(ks[keep], xs[keep]).max() if keep.any() else 0.0
    return out


# ----------------------------------------------------------------------------- main entry


def find_holes(src: pl.DataFrame, tgt: pl.DataFrame, mapping: pl.DataFrame, cfg: HolesConfig = HolesConfig(), *,
               similarity=None, graph: np.ndarray | None = None) -> HolesResult:
    """Coverage holes of `src` against `tgt` under `mapping` (source_id, target_id).

    similarity  callable (a, b) -> matrix, a precomputed source x target matrix, or None (tf-idf)
    graph       optional boolean source adjacency (overrides the built-in graph; used by kill tests)
    """
    sids, tids = src["clause_id"].to_list(), tgt["clause_id"].to_list()
    S = _similarity(src["text"].to_list(), tgt["text"].to_list(), similarity)
    linked, best, p, e, n_cal = coverage_field(S, sids, tids, mapping, cfg.field)
    # a precomputed matrix is source x target, so the source graph then falls back to tf-idf
    A = source_graph(src, cfg, similarity if callable(similarity) else None) if graph is None else np.asarray(graph, bool)
    warnings = []
    if n_cal == 0:
        warnings.append("No linked clauses: coverage cannot be calibrated, nothing is scored.")
    nodes = np.flatnonzero(~linked)
    hole_of = np.full(len(sids), -1)
    hole_q = np.ones(len(sids))
    rows = []
    if len(nodes) and n_cal:
        cands = ball_candidates(e, A, nodes) if cfg.search == "balls" else merge_tree_candidates(e, A, nodes)
        ks = np.array([len(m) for m, _, _ in cands])
        xs = np.array([e[m].sum() for m, _, _ in cands])
        st = region_stat(ks, xs)
        multi = [i for i in np.argsort(-st) if ks[i] >= cfg.min_size]
        taken = np.zeros(len(sids), bool)
        chosen = []
        for i in multi:
            m = cands[i][0]
            if taken[m].any():
                continue
            taken[m] = True
            chosen.append(i)
            if len(chosen) >= cfg.max_holes:
                break
        if chosen:
            rng = np.random.default_rng(cfg.seed)
            null = _null_max(e, A, nodes, n_cal, cfg, rng)
            pv = np.array([(1 + (null >= st[i] - 1e-12).sum()) / (cfg.n_perm + 1) for i in chosen])
            qv = benjamini_hochberg(pv)
            ti = {c: j for j, c in enumerate(tids)}
            si = {c: i for i, c in enumerate(sids)}
            tgt_of: dict[int, list[int]] = {}
            for s_, t_ in zip(mapping["source_id"].to_list(), mapping["target_id"].to_list()):
                if s_ in si and t_ in ti:
                    tgt_of.setdefault(si[s_], []).append(ti[t_])
            for h, (i, pv_i, qv_i) in enumerate(zip(chosen, pv, qv)):
                m, level, pk = cands[i]
                m = m[np.argsort(-e[m])]
                ring_w = A[m][:, linked].sum(0)
                ring_idx = np.flatnonzero(linked)[np.argsort(-ring_w)]
                ring_idx = [r for r in ring_idx if A[m, r].any()]
                shore_count: dict[int, int] = {}
                for r in ring_idx:
                    for t in tgt_of.get(int(r), []):
                        shore_count[t] = shore_count.get(t, 0) + int(A[m, r].sum())
                shore = [tids[t] for t, _ in sorted(shore_count.items(), key=lambda kv: -kv[1])][:5]
                cand_t = [tids[t] for t in np.argsort(-S[m].sum(0))[:3]] if S.shape[1] else []
                rows.append(dict(hole=h, size=len(m), members=[sids[j] for j in m],
                                 ring=[sids[r] for r in ring_idx[:5]], shore=shore, candidates=cand_t,
                                 stat=float(st[i]), persistence=float(pk - level), level=float(level), peak=float(pk),
                                 p=float(pv_i), q=float(qv_i)))
                hole_of[m] = h
                hole_q[m] = qv_i
    pc_q = np.ones(len(sids))
    if len(nodes):
        pc_q[nodes] = benjamini_hochberg(p[nodes])
    flag = (~linked) & (pc_q <= cfg.alpha)
    in_hole = (~linked) & (hole_q <= cfg.alpha)
    clauses = pl.DataFrame({"source_id": sids, "linked": linked, "best_sim": best, "p": p, "e": e,
                            "hole": hole_of, "hole_q": hole_q, "in_hole": in_hole, "clause_q": pc_q, "flag": flag})
    schema = {"hole": pl.Int64, "size": pl.Int64, "members": pl.List(pl.Utf8), "ring": pl.List(pl.Utf8),
              "shore": pl.List(pl.Utf8), "candidates": pl.List(pl.Utf8), "stat": pl.Float64,
              "persistence": pl.Float64, "level": pl.Float64, "peak": pl.Float64, "p": pl.Float64, "q": pl.Float64}
    holes = pl.DataFrame(rows, schema=schema)
    params = dict(k=cfg.k, tree_min=cfg.tree_min, field=cfg.field, search=cfg.search, min_size=cfg.min_size,
                  n_perm=cfg.n_perm, alpha=cfg.alpha, seed=cfg.seed, n_calibration=n_cal)
    return HolesResult(clauses=clauses, holes=holes, params=params, warnings=warnings)


def hole_scores(src: pl.DataFrame, tgt: pl.DataFrame, mapping: pl.DataFrame, cfg: HolesConfig = HolesConfig(),
                **kw) -> pl.DataFrame:
    """Per unlinked source clause: its own evidence (e, clause_q, flag) and the hole it sits in, if any."""
    r = find_holes(src, tgt, mapping, cfg, **kw)
    return r.clauses.filter(~pl.col("linked")).select("source_id", "e", "clause_q", "flag", "hole", "hole_q", "in_hole")
