"""A word bridge learned from the mapping itself, for finding the target an unlinked clause should have.

Two documents written for different purposes use different words for the same thing: an ATT&CK
technique says "phishing", the 800-53 control that mitigates it says "awareness training". Text
similarity cannot see that link. But the mapping someone already drew can: every linked pair is
an example of which source words go with which target words. This is the idea behind word
alignment in statistical translation (IBM Model 1, Brown et al. 1993), with the existing links as
the parallel text.

    from lblkit.gaps import suggest
    res = suggest("attack.md", "800-53.md", "mapping.csv")       # candidates for every unlinked source
    res.candidates                                                 # source_id, target_id, rank, score, tfidf, bridge
    res.why("T1566", "AT-2")                                       # the word pairs behind the suggestion

How it works:

  1. Count, over the mapping's links, how often source word x and target word y appear in a
     linked pair, against how often each appears at all. Keep word pairs seen in at least two
     links with positive pointwise mutual information, shrunk toward zero when seen rarely, and
     the strongest `topk` target words per source word.
  2. A source clause becomes a bag of the target words its words point to; candidates are
     ranked by cosine against the targets (idf-weighted), and blended with plain tf-idf
     similarity after standardising both per source.
  3. The blend weight is chosen per pair by cross-validation on the mapping's own links: hide a
     fifth of the linked sources, learn the bridge from the rest, see which weight puts their
     real targets highest; repeat. No labels beyond the mapping you already have. Where the
     two documents already share vocabulary (NIST 800-171 vs 800-53), the bridge adds nothing
     and the weight falls to 0.

  4. Neighbours (collaborative filtering on the mapping). Clauses that read alike tend to be
     filed under the same targets: a sub-technique and its siblings, a contract clause and the
     other clauses of its category. Each unlinked clause's 10 most similar *linked* clauses vote
     for their targets, weighted by similarity. Cross-validation picks its weight too, and on
     one-to-one mappings (NIST), where a look-alike's target is never yours, it falls to 0.

Every suggestion is explainable: `why()` lists the word pairs that carried it, with how many
links taught each one, and `neighbours()` the linked look-alikes that vote for it.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from .text import Vectorizer, _kernel_cosine, is_general, surface, terms

WEIGHTS = (0.0, 0.3, 0.5, 0.7)
NEIGHBOUR_WEIGHTS = (0.0, 0.3, 0.5, 0.7)
NEIGHBOURS = 10  # linked look-alike sources whose targets vote for an unlinked source's target


@dataclass
class Bridge:
    """Word associations learned from linked pairs. fit() then scores()."""

    topk: int = 20
    min_links: int = 2
    pairs: dict[str, dict[str, tuple[float, int]]] = field(default_factory=dict)  # x -> {y: (weight, links)}

    def fit(self, s_terms: dict[str, set[str]], t_terms: dict[str, set[str]], links) -> "Bridge":
        n = 0
        cs: Counter = Counter()
        ct: Counter = Counter()
        cst: Counter = Counter()
        for s, t in links:
            a, b = s_terms[s], t_terms[t]
            n += 1
            cs.update(a)
            ct.update(b)
            for x in a:
                for y in b:
                    cst[(x, y)] += 1
        M: dict[str, dict[str, tuple[float, int]]] = defaultdict(dict)
        for (x, y), c in cst.items():
            if c < self.min_links:
                continue
            pmi = math.log((c * n) / (cs[x] * ct[y]))
            if pmi > 0:
                M[x][y] = (pmi * (1 - 1 / (1 + c)), c)
        self.pairs = {x: dict(sorted(d.items(), key=lambda kv: -kv[1][0])[: self.topk]) for x, d in M.items()}
        return self

    def scores(self, s_terms: dict[str, set[str]], sources: list[str], T: np.ndarray, wi: dict[str, int]) -> np.ndarray:
        """Cosine between each source's bridged bag and the target matrix T (rows L2-normalised)."""
        out = np.zeros((len(sources), T.shape[0]))
        for k, s in enumerate(sources):
            v = np.zeros(T.shape[1])
            for x in s_terms[s]:
                for y, (w, _) in self.pairs.get(x, {}).items():
                    j = wi.get(y)
                    if j is not None:
                        v[j] += w
            nv = np.linalg.norm(v)
            if nv > 0:
                out[k] = T @ (v / nv)
        return out


def _z(M: np.ndarray) -> np.ndarray:
    return (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-9)


def _neighbour_scores(SS: np.ndarray, rows: list[int], Y: np.ndarray, k: int = NEIGHBOURS) -> np.ndarray:
    """Targets voted for by each row's k most similar *linked* sources (Y: sources x targets, 0/1
    from the training links), each vote weighted by the neighbour's similarity: nearest-neighbour
    collaborative filtering on the mapping."""
    has = Y.sum(1) > 0
    sim = SS[rows].copy()
    sim[:, ~has] = -np.inf
    sim[np.arange(len(rows)), rows] = -np.inf  # never your own links
    out = np.zeros((len(rows), Y.shape[1]))
    kk = min(k, int(has.sum()))
    if kk == 0:
        return out
    idx = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
    w = np.take_along_axis(sim, idx, 1)
    w = np.where(np.isfinite(w), np.clip(w, 0, None), 0.0)
    for r in range(len(rows)):
        out[r] = w[r] @ Y[idx[r]]
    return out


@dataclass
class Suggestions:
    candidates: pl.DataFrame
    weight: float  # weight of the word bridge in the blend
    cv: dict[float, float]  # best hit@3 for each bridge weight (over neighbour weights)
    bridge: Bridge
    s_terms: dict[str, set[str]]
    t_terms: dict[str, set[str]]
    neighbour_weight: float = 0.0  # weight of the linked look-alikes' targets in the blend
    cv_grid: dict[str, float] = field(default_factory=dict)  # hit@3 for every (bridge, neighbour) weight
    _nb: dict = field(default_factory=dict, repr=False)
    # conformal candidate sets: for a clause whose right target is in the corpus, the set holds it
    # with probability >= 1 - set_alpha (split conformal, calibrated on the mapping's own links)
    sets: dict = field(default_factory=dict)          # source_id -> [target_id, ...], best first
    set_alpha: float = 0.1
    set_margin: float = float("nan")                  # targets within this much of the top score are in
    set_calibration: int = 0                          # linked clauses the margin was calibrated on

    def neighbours(self, source_id: str, target_id: str, top: int = 3) -> list[dict]:
        """Linked look-alike source clauses that link this target, most similar first: the
        neighbour votes behind a suggestion."""
        return [d for d in self._nb.get(source_id, []) if target_id in d["targets"]][:top]

    def why(self, source_id: str, target_id: str, top: int = 8) -> list[dict]:
        """Word pairs (source word -> target word) behind a suggestion, strongest first, with
        how many of the mapping's links taught each pair."""
        out = []
        for x in self.s_terms[source_id]:
            if is_general(x):
                continue
            for y, (w, c) in self.bridge.pairs.get(x, {}).items():
                if y in self.t_terms[target_id] and not is_general(y):
                    out.append({"source_word": surface(x), "target_word": surface(y), "weight": w, "links": c})
        return sorted(out, key=lambda d: -d["weight"])[:top]


def suggest(source, target, mapping, *, sources: list[str] | None = None, k: int = 5,
            weight: float | None = None, neighbour_weight: float | None = None, folds: int = 5, seed: int = 0,
            topk: int = 20, set_alpha: float = 0.1) -> Suggestions:
    """Rank targets for source clauses (default: every source with no link) by tf-idf similarity
    blended with a word bridge learned from the mapping's links and with the targets of the
    clause's linked look-alikes (`neighbours`). `weight` / `neighbour_weight` = None pick the
    blend by cross-validation on the mapping's own links (hit@3 of hidden sources); `cv_grid`
    reports every pair of weights' score so the choice can be checked. Pass both as 0.0 for
    plain tf-idf.

    `sets` gives each clause a conformal candidate set: every target whose blended score is
    within `set_margin` of the clause's best. The margin is the (1 - set_alpha) quantile, with
    the finite-sample correction, of the same gap measured on the mapping's own linked clauses
    with their links hidden (top score minus their best right target's score). If the clause's
    right target is in the corpus and it was forgotten like those, the set holds it with
    probability at least 1 - set_alpha. A clause with a clear match gets a small set; an unclear
    one a larger set, which is the point. Needs at least 10 linked clauses."""
    from .core import _as_corpus, _as_mapping

    src = _as_corpus(source, "source")
    tgt = _as_corpus(target, "target")
    links = _as_mapping(mapping)
    pairs = [(s, t) for s, t in zip(links["source_id"], links["target_id"])]
    sids, tids = src["clause_id"].to_list(), tgt["clause_id"].to_list()
    sset, tset = set(sids), set(tids)
    pairs = [(s, t) for s, t in pairs if s in sset and t in tset]
    s_terms = {c: set(terms(x)) for c, x in zip(sids, src["text"].to_list())}
    t_terms = {c: set(terms(x)) for c, x in zip(tids, tgt["text"].to_list())}
    vec = Vectorizer().fit(src["text"].to_list() + tgt["text"].to_list())
    S = _kernel_cosine(vec.transform(src["text"].to_list()), vec.transform(tgt["text"].to_list())).astype(float)
    sidx = {c: i for i, c in enumerate(sids)}
    tvocab = sorted(set().union(*t_terms.values())) if t_terms else []
    wi = {w: j for j, w in enumerate(tvocab)}
    df = Counter(w for c in tids for w in t_terms[c])
    T = np.zeros((len(tids), len(tvocab)))
    for r, c in enumerate(tids):
        for w in t_terms[c]:
            T[r, wi[w]] = math.log((1 + len(tids)) / (1 + df[w])) + 1
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    gold: dict[str, set[str]] = defaultdict(set)
    for s, t in pairs:
        gold[s].add(t)

    sids_all = sids
    A = vec.transform(src["text"].to_list())
    SS = _kernel_cosine(A, A).astype(float)
    tj = {c: j for j, c in enumerate(tids)}

    def ymat(prs) -> np.ndarray:
        Y = np.zeros((len(sids_all), len(tids)))
        for a_, b_ in prs:
            Y[sidx[a_], tj[b_]] = 1.0
        return Y

    cv: dict[float, float] = {}
    cv_grid: dict[str, float] = {}
    grid = [(wb, wk) for wb in WEIGHTS for wk in NEIGHBOUR_WEIGHTS if wb + wk <= 1.0 + 1e-9]
    if weight is not None:
        grid = [(float(weight), wk) for wk in (NEIGHBOUR_WEIGHTS if neighbour_weight is None else (float(neighbour_weight),))
                if float(weight) + wk <= 1.0 + 1e-9]
    elif neighbour_weight is not None:
        grid = [(wb, float(neighbour_weight)) for wb in WEIGHTS if wb + float(neighbour_weight) <= 1.0 + 1e-9]
    linked = sorted(gold)
    if len(grid) > 1 and len(linked) >= 10:
        rng = np.random.default_rng(seed)
        order = list(rng.permutation(len(linked)))
        hit: dict[tuple[float, float], list[bool]] = {g: [] for g in grid}
        for f in range(folds):
            hide = {linked[i] for i in order[f::folds]}
            train = [(a_, b_) for a_, b_ in pairs if a_ not in hide]
            br = Bridge(topk).fit(s_terms, t_terms, train)
            hs = sorted(hide)
            Bm = br.scores(s_terms, hs, T, wi)
            Sm = S[[sidx[x] for x in hs]]
            Km = _neighbour_scores(SS, [sidx[x] for x in hs], ymat(train))
            zS, zB, zK = _z(Sm), _z(Bm), _z(Km)
            for wb, wk in grid:
                sc = (1 - wb - wk) * zS + wb * zB + wk * zK
                top3 = np.argsort(-sc, axis=1)[:, :3]
                hit[(wb, wk)] += [len({tids[j] for j in row} & gold[x]) > 0 for x, row in zip(hs, top3)]
        score = {g: float(np.mean(v)) for g, v in hit.items()}
        cv_grid = {f"bridge={wb:g},neighbours={wk:g}": v for (wb, wk), v in score.items()}
        for (wb, wk), v in score.items():
            cv[wb] = max(cv.get(wb, 0.0), v)
        best = max(score.values())
        weight, neighbour_weight = min((g for g, v in score.items() if v >= best - 1e-9),
                                       key=lambda g: (g[0] + g[1], g[1]))  # ties: the least added, text first
    elif len(grid) == 1:
        weight, neighbour_weight = grid[0]
    else:
        weight, neighbour_weight = 0.0, 0.0
    # conformal calibration: hide each fold of linked clauses, score them with the chosen blend, and
    # record how far each one's best right target sits below its top score
    nc: list[float] = []
    if len(linked) >= 10:
        rng = np.random.default_rng(seed + 1)
        order = list(rng.permutation(len(linked)))
        for f in range(folds):
            hide = {linked[i] for i in order[f::folds]}
            if not hide:
                continue
            train = [(a_, b_) for a_, b_ in pairs if a_ not in hide]
            hs = sorted(hide)
            Sm = S[[sidx[x] for x in hs]]
            sc = (1 - weight - neighbour_weight) * _z(Sm)
            if weight > 0:
                sc = sc + weight * _z(Bridge(topk).fit(s_terms, t_terms, train).scores(s_terms, hs, T, wi))
            if neighbour_weight > 0:
                sc = sc + neighbour_weight * _z(_neighbour_scores(SS, [sidx[x] for x in hs], ymat(train)))
            for r, x in enumerate(hs):
                nc.append(float(sc[r].max() - max(sc[r, tj[t]] for t in gold[x])))
    margin = float("nan")
    if nc:
        n = len(nc)
        kq = int(math.ceil((n + 1) * (1 - set_alpha)))
        margin = float(np.sort(nc)[kq - 1]) if kq <= n else float("inf")
    br = Bridge(topk).fit(s_terms, t_terms, pairs)
    want = sources if sources is not None else [x for x in sids if x not in gold]
    want = [x for x in want if x in sset]
    rows = []
    sets_out: dict[str, list[str]] = {}
    nb_info: dict[str, list[dict]] = {}
    if want:
        Bm = br.scores(s_terms, want, T, wi)
        Sm = S[[sidx[x] for x in want]]
        Yall = ymat(pairs)
        Km = _neighbour_scores(SS, [sidx[x] for x in want], Yall)
        sc = (1 - weight - neighbour_weight) * _z(Sm) + weight * _z(Bm) + neighbour_weight * _z(Km)
        has = Yall.sum(1) > 0
        for r, x in enumerate(want):
            if margin == margin:
                in_set = np.flatnonzero(sc[r] >= sc[r].max() - margin - 1e-12)
                sets_out[x] = [tids[j] for j in in_set[np.argsort(-sc[r, in_set])]]
            i = sidx[x]
            sim = np.where(has, SS[i], -np.inf)
            sim[i] = -np.inf
            near = [int(u) for u in np.argsort(-sim)[:NEIGHBOURS] if np.isfinite(sim[u])]
            nb_info[x] = [{"source_id": sids[u], "similarity": float(SS[i, u]), "targets": sorted(gold[sids[u]])}
                          for u in near]
            for rank, j in enumerate(np.argsort(-sc[r])[:k]):
                rows.append({"source_id": x, "target_id": tids[j], "rank": rank + 1, "score": float(sc[r, j]),
                             "tfidf": float(Sm[r, j]), "bridge": float(Bm[r, j]), "neighbours": float(Km[r, j]),
                             "linked": tids[j] in gold.get(x, set())})
    schema = {"source_id": pl.String, "target_id": pl.String, "rank": pl.Int64, "score": pl.Float64,
              "tfidf": pl.Float64, "bridge": pl.Float64, "neighbours": pl.Float64, "linked": pl.Boolean}
    return Suggestions(pl.DataFrame(rows, schema=schema), float(weight), cv, br, s_terms, t_terms,
                       float(neighbour_weight), cv_grid, nb_info, sets_out, float(set_alpha), margin, len(nc))
