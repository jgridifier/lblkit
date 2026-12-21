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
ORDER_WEIGHTS = (0.0, 0.3)
NEIGHBOURS = 10  # linked look-alike sources whose targets vote for an unlinked source's target


@dataclass
class Bridge:
    """Word associations learned from linked pairs. fit() then scores()."""

    topk: int = 20
    min_links: int = 2
    pairs: dict[str, dict[str, tuple[float, int]]] = field(default_factory=dict)  # x -> {y: (weight, links)}

    def fit(self, s_terms: dict[str, set[str]], t_terms: dict[str, set[str]], links) -> "Bridge":
        """Count every (source word, target word) pair over the links, keep pairs seen in at least
        `min_links` links with positive PMI, weight them by PMI x (1 - 1/(1 + count)), and keep
        each source word's `topk` strongest. Counted with NumPy in one pass (ties keep the order
        in which pairs are first met, as a word-by-word loop would)."""
        links = list(links)
        n = len(links)
        xs_v: dict[str, int] = {}
        ys_v: dict[str, int] = {}
        xcodes, ycodes = [], []
        sc: dict[str, np.ndarray] = {}  # each clause's words encoded once, however many links it has
        tc: dict[str, np.ndarray] = {}
        for s, t in links:
            if s not in sc:
                sc[s] = np.fromiter((xs_v.setdefault(x, len(xs_v)) for x in s_terms[s]), dtype=np.int64)
            if t not in tc:
                tc[t] = np.fromiter((ys_v.setdefault(y, len(ys_v)) for y in t_terms[t]), dtype=np.int64)
            xcodes.append(sc[s])
            ycodes.append(tc[t])
        self.pairs = {}
        if not n or not xs_v or not ys_v:
            return self
        nx, ny = len(xs_v), len(ys_v)
        cs = np.bincount(np.concatenate(xcodes), minlength=nx)
        ct = np.bincount(np.concatenate(ycodes), minlength=ny)
        pair = np.concatenate([(a[:, None] * ny + b[None, :]).ravel() for a, b in zip(xcodes, ycodes)])
        if not pair.size:
            return self
        uniq, first, c = np.unique(pair, return_index=True, return_counts=True)
        keep = c >= self.min_links
        uniq, first, c = uniq[keep], first[keep], c[keep]
        x, y = uniq // ny, uniq % ny
        pmi = np.log((c * n) / (cs[x] * ct[y]).astype(float))
        pos = pmi > 0
        x, y, c, first, pmi = x[pos], y[pos], c[pos], first[pos], pmi[pos]
        w = pmi * (1 - 1 / (1 + c))
        order = np.lexsort((first, -w, x))  # per source word: strongest first, ties in first-met order
        x, y, c, w = x[order], y[order], c[order], w[order]
        start = np.r_[0, np.flatnonzero(np.diff(x)) + 1]
        rank = np.arange(len(x)) - np.repeat(start, np.diff(np.r_[start, len(x)]))
        sel = rank < self.topk
        xname, yname = list(xs_v), list(ys_v)
        out: dict[str, dict[str, tuple[float, int]]] = defaultdict(dict)
        for xi, yi, wi, ci in zip(x[sel].tolist(), y[sel].tolist(), w[sel].tolist(), c[sel].tolist()):
            out[xname[xi]][yname[yi]] = (wi, int(ci))
        self.pairs = dict(out)
        return self

    def scores(self, s_terms: dict[str, set[str]], sources: list[str], T: np.ndarray, wi: dict[str, int]) -> np.ndarray:
        """Cosine between each source's bridged bag and the target matrix T (rows L2-normalised)."""
        out = np.zeros((len(sources), T.shape[0]))
        # each source word's bridged target words as index and weight arrays, built once per call
        bag: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for x, d in self.pairs.items():
            js = [(wi[y], w) for y, (w, _) in d.items() if y in wi]
            if js:
                bag[x] = (np.fromiter((j for j, _ in js), np.int64, len(js)), np.fromiter((w for _, w in js), float, len(js)))
        CH = 256  # sources per block: one matrix product per block instead of one per source
        for b0 in range(0, len(sources), CH):
            block = sources[b0:b0 + CH]
            V = np.zeros((len(block), T.shape[1]))
            for k, s in enumerate(block):
                got = [bag[x] for x in s_terms[s] if x in bag]
                if got:
                    # bincount adds in array order, as adding word by word would
                    V[k] = np.bincount(np.concatenate([j for j, _ in got]), weights=np.concatenate([w for _, w in got]),
                                       minlength=T.shape[1])
            nv = np.linalg.norm(V, axis=1, keepdims=True)
            out[b0:b0 + len(block)] = np.divide(V, nv, out=np.zeros_like(V), where=nv > 0) @ T.T
        return out


def _z(M: np.ndarray) -> np.ndarray:
    return (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-9)


def _order_scores(rows: list[int], Y: np.ndarray, near: int = 2, spread: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Reading order: documents are mostly mapped in order, so a clause's right target tends to sit
    near the targets of the linked clauses just before and after it in its own document. Each of
    the `near` linked clauses on either side (closer ones count more) votes for the target as many
    places along from its own target as the clause is from it, and more weakly for the targets up
    to `spread` places either side of that. Rows of Y are source
    clauses in document order, columns target clauses in document order.

    Also returns each row's trust in the vote, 1 / (distance to its nearest linked clause): a clause
    in the middle of an unlinked stretch (a new section) gets almost no say from reading order."""
    linked = np.flatnonzero(Y.sum(1) > 0)
    out = np.zeros((len(rows), Y.shape[1]))
    trust = np.zeros(len(rows))
    if not len(linked):
        return out, trust
    offs = np.arange(-spread, spread + 1)
    bump = np.exp(-np.abs(offs) / 2.0)
    for r, i in enumerate(rows):
        k = int(np.searchsorted(linked, i))
        d = [abs(int(nb) - i) for nb in linked[max(0, k - 1):k + 2] if nb != i]
        trust[r] = 1.0 / min(d) if d else 0.0
        right = linked[int(np.searchsorted(linked, i, side="right")):][:near]
        for nb in [*linked[max(0, k - near):k], *right]:
            if nb == i:
                continue
            w = 1.0 / (1 + abs(int(nb) - i))
            for j in np.flatnonzero(Y[nb]):
                cols = j + (i - int(nb)) + offs  # as far along the target as the clause is from its neighbour
                ok = (cols >= 0) & (cols < Y.shape[1])
                out[r, cols[ok]] += w * bump[ok]
    return out, trust


def _z_order(rows: list[int], Y: np.ndarray) -> np.ndarray:
    """Reading-order votes on the blend's scale, damped by how far the nearest linked clause is."""
    O, trust = _order_scores(rows, Y)
    return _z(O) * trust[:, None]


def _runs(rows: list[int]) -> list[int]:
    """Lengths of the stretches of consecutive positions among these rows (document order)."""
    rows = sorted(set(rows))
    out, n = [], 0
    for a, b in zip(rows, rows[1:] + [None]):
        n += 1
        if b is None or b != a + 1:
            out.append(n)
            n = 0
    return out or [1]


def _run_folds(ids: list[str], pos: dict[str, int], runs: list[int], folds: int, rng) -> list[set[str]]:
    """Split linked clauses into `folds` hide-sets made of stretches of consecutive clauses, the
    stretch lengths drawn from `runs` (how the clauses being asked about sit in the document). If the
    unlinked clauses are scattered, so are the hidden ones; if they come as whole new sections, the
    rehearsal hides whole stretches too, and reading order gets no credit it would not get for real."""
    order = sorted(ids, key=lambda x: pos[x])
    chunks, i = [], 0
    while i < len(order):
        # never a stretch longer than a fold's share, so every fold hides something
        L = min(int(runs[int(rng.integers(len(runs)))]), max(1, len(order) // folds))
        chunks.append(order[i:i + L])
        i += L
    out: list[set[str]] = [set() for _ in range(folds)]
    for f, c in zip(rng.permutation(len(chunks)) % folds, chunks):
        out[int(f)].update(c)
    return out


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
    cv_grid: dict[str, float] = field(default_factory=dict)  # hit@3 for every (bridge, neighbour, order) weight
    _nb: dict = field(default_factory=dict, repr=False)
    # conformal candidate sets: for a clause whose right target is in the corpus, the set holds it
    # with probability >= 1 - set_alpha (split conformal, calibrated on the mapping's own links)
    sets: dict = field(default_factory=dict)          # source_id -> [target_id, ...], best first
    set_alpha: float = 0.1
    set_margin: float = float("nan")                  # the chosen rule's threshold (score gap, scaled gap or rank)
    set_calibration: int = 0                          # linked clauses the threshold was calibrated on
    set_rule: str = ""                                # "margin", "scaled" or "rank" (see suggest)
    set_rule_sizes: dict = field(default_factory=dict)  # rehearsed mean set size of each rule
    set_exact: bool = False                           # True: split conformal (exact), else K-fold
    order_weight: float = 0.0  # weight of reading order (targets near those of the clauses around it)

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


SET_RULES = ("margin", "scaled", "rank")


def _spread(row: np.ndarray, top: int = 20) -> float:
    """How far the top `top` scores of a row fall: a clause with many close candidates has a small spread."""
    t = np.partition(row, -min(top, len(row)))[-min(top, len(row)):]
    return max(float(t.max() - t.min()), 1e-6)


def _set_score(rule: str, row: np.ndarray, right: list[int]) -> float:
    """Nonconformity of a clause whose right targets are `right`: how far down its best right target sits."""
    if rule == "rank":
        return float(min(int((row > row[j]).sum()) for j in right))
    gap = float(row.max() - max(row[j] for j in right))
    return gap / _spread(row) if rule == "scaled" else gap


def _set_members(rule: str, row: np.ndarray, q: float) -> np.ndarray:
    """Targets in the set at threshold q, best first."""
    if not np.isfinite(q):
        keep = np.arange(len(row))
    elif rule == "rank":  # every target with at most q targets above it, so ties at the cut-off are all in
        k = min(int(q), len(row) - 1)
        keep = np.flatnonzero(row >= -np.partition(-row, k)[k] - 1e-12)
    else:
        cut = q * _spread(row) if rule == "scaled" else q
        keep = np.flatnonzero(row >= row.max() - cut - 1e-12)
    return keep[np.argsort(-row[keep], kind="stable")]


def _conformal_q(v: list[float], alpha: float) -> float:
    """Split-conformal quantile with the finite-sample correction (inf when too few points)."""
    n = len(v)
    kq = int(math.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(v)[kq - 1]) if kq <= n else float("inf")


def _pick_set_rule(cal: list, alpha: float, seed: int) -> tuple[str, dict[str, float]]:
    """Rehearse each rule: calibrate on half the linked clauses, measure the mean set size on the
    other half, and swap. The rule with the smallest sets wins (ties go to the earlier rule).
    Too few rows for a half to cut below everything: "margin", unrehearsed."""
    if len(cal) < 2 * math.ceil(1 / alpha):
        return "margin", {}
    idx = np.random.default_rng(seed).permutation(len(cal))
    halves = [[cal[i] for i in idx[: len(cal) // 2]], [cal[i] for i in idx[len(cal) // 2:]]]
    size = {}
    for rule in SET_RULES:
        z = []
        for a, b in ((0, 1), (1, 0)):
            q = _conformal_q([_set_score(rule, r, g) for r, g in halves[a]], alpha)
            z += [len(_set_members(rule, r, q)) for r, _ in halves[b]]
        size[rule] = float(np.mean(z))
    return min(SET_RULES, key=lambda r: size[r]), size


def suggest(source, target, mapping, *, sources: list[str] | None = None, k: int = 5,
            weight: float | None = None, neighbour_weight: float | None = None, folds: int = 5, seed: int = 0,
            topk: int = 20, set_alpha: float = 0.1, set_rule: str = "auto",
            set_exact: bool = False, order_weight: float | None = None) -> Suggestions:
    """Rank targets for source clauses (default: every source with no link) by tf-idf similarity
    blended with a word bridge learned from the mapping's links and with the targets of the
    clause's linked look-alikes (`neighbours`). `weight` / `neighbour_weight` = None pick the
    blend by cross-validation on the mapping's own links (hit@3 of hidden sources); `cv_grid`
    reports every pair of weights' score so the choice can be checked. Pass both as 0.0 for
    plain tf-idf.

    `sets` gives each clause a conformal candidate set. The mapping's own linked clauses are
    scored with their links hidden, and for each one lblkit records how far down its best right
    target sits. Three ways to measure that (`set_rule`):

    - "margin": score gap to the top; the set is every target within that gap of the best.
    - "scaled": the same gap divided by how spread out the clause's top 20 scores are, so a
      clause with a crowd of near-ties gets a wider net and a clear winner a narrow one.
    - "rank": how many targets outscore the right one; the set is a fixed top-k.

    The threshold is the (1 - set_alpha) quantile of that measure, with the finite-sample
    correction. If the clause's right target is in the corpus and it was forgotten like those,
    the set holds it with probability about 1 - set_alpha. With plain similarity (both weights
    0) and a fixed `set_rule` that is exact split-conformal coverage. When the bridge or the neighbours learn from the
    links, each calibration clause is scored by a model fitted without its fold, as a forgotten
    link would be: the K-fold shortcut, which is not exact (the exact jackknife+/CV+ bound is
    1 - 2 * set_alpha; Barber et al. 2021) but held the promise on seven held-out pairs.
    `set_exact=True` makes it exact: a fifth of the linked clauses (at least 10; needs 20
    linked) is set aside before the blend weights or the rule are chosen and never trains the
    model the sets are built from; it only calibrates. The ranking still learns from every link.
    `set_exact` on the result says whether the sets carry the exact guarantee (also true with
    plain similarity and a fixed rule). "auto" (default) rehearses all
    three on halves of the linked clauses and keeps the one with the smallest sets; the choice
    and each rule's rehearsed size are in `set_rule` and `set_rule_sizes`. Needs at least 10
    linked clauses."""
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
    wbs = WEIGHTS if weight is None else (float(weight),)
    wks = NEIGHBOUR_WEIGHTS if neighbour_weight is None else (float(neighbour_weight),)
    # both other weights given and order left open: keep the old meaning (0.0, 0.0 = plain tf-idf)
    wos = ((0.0,) if weight is not None and neighbour_weight is not None else ORDER_WEIGHTS) \
        if order_weight is None else (float(order_weight),)
    grid = [(wb, wk, wo) for wb in wbs for wk in wks for wo in wos if wb + wk + wo <= 1.0 + 1e-9]
    linked = sorted(gold)
    if not 0 < set_alpha < 1:
        raise ValueError("set_alpha must be between 0 and 1")
    # set_exact: a fifth of the linked clauses (at least 10) is set aside before anything is
    # learned or chosen; it only sets the candidate sets' cut-off
    held_set: set[str] = set()
    if set_exact and len(linked) >= 20:
        hord = np.random.default_rng(seed + 1).permutation(len(linked))
        held_set = {linked[i] for i in hord[: max(10, len(linked) // 5)]}
    cv_linked = [x for x in linked if x not in held_set]
    cv_pairs = [(a_, b_) for a_, b_ in pairs if a_ not in held_set]
    asked = [sidx[x] for x in (sources if sources is not None else [x for x in sids if x not in gold]) if x in sidx]
    runs = _runs(asked) if asked else [1]
    if len(grid) > 1 and len(cv_linked) >= 10:
        rng = np.random.default_rng(seed)
        fold_sets = _run_folds(cv_linked, sidx, runs, folds, rng)
        hit: dict[tuple[float, float, float], list[bool]] = {g: [] for g in grid}
        for f in range(folds):
            hide = fold_sets[f]
            if not hide:
                continue
            train = [(a_, b_) for a_, b_ in cv_pairs if a_ not in hide]
            br = Bridge(topk).fit(s_terms, t_terms, train)
            hs = sorted(hide)
            Bm = br.scores(s_terms, hs, T, wi)
            Sm = S[[sidx[x] for x in hs]]
            Ytr = ymat(train)
            Km = _neighbour_scores(SS, [sidx[x] for x in hs], Ytr)
            zO = _z_order([sidx[x] for x in hs], Ytr) if any(g[2] for g in grid) else np.zeros_like(Sm)
            zS, zB, zK = _z(Sm), _z(Bm), _z(Km)
            for wb, wk, wo in grid:
                sc = (1 - wb - wk - wo) * zS + wb * zB + wk * zK + wo * zO
                top3 = np.argsort(-sc, axis=1)[:, :3]
                hit[(wb, wk, wo)] += [len({tids[j] for j in row} & gold[x]) > 0 for x, row in zip(hs, top3)]
        score = {g: float(np.mean(v)) for g, v in hit.items()}
        cv_grid = {f"bridge={wb:g},neighbours={wk:g}" + (f",order={wo:g}" if wo else ""): v
                   for (wb, wk, wo), v in score.items()}
        for (wb, wk, wo), v in score.items():
            cv[wb] = max(cv.get(wb, 0.0), v)
        best = max(score.values())
        weight, neighbour_weight, order_weight = min(
            (g for g, v in score.items() if v >= best - 1e-9),
            key=lambda g: (g[0] + g[1] + g[2], g[1], g[2]))  # ties: the least added, text first
    elif len(grid) == 1:
        weight, neighbour_weight, order_weight = grid[0]
    else:
        weight, neighbour_weight, order_weight = 0.0, 0.0, 0.0
    # conformal calibration: hide each fold of linked clauses, score them with the chosen blend, and
    # record how far each one's best right target sits below its top score
    if set_rule not in ("auto",) + SET_RULES:
        raise ValueError(f"set_rule must be 'auto' or one of {SET_RULES}")
    def blend(ids: list[str], train: list) -> np.ndarray:
        """Blended scores of these source clauses with the bridge and neighbours fitted on `train`."""
        sc = (1 - weight - neighbour_weight - order_weight) * _z(S[[sidx[x] for x in ids]])
        if weight > 0:
            sc = sc + weight * _z(Bridge(topk).fit(s_terms, t_terms, train).scores(s_terms, ids, T, wi))
        if neighbour_weight > 0:
            sc = sc + neighbour_weight * _z(_neighbour_scores(SS, [sidx[x] for x in ids], ymat(train)))
        if order_weight > 0:
            sc = sc + order_weight * _z_order([sidx[x] for x in ids], ymat(train))
        return sc

    learned = weight > 0 or neighbour_weight > 0 or order_weight > 0
    cal: list = []
    rule_rows: list = []
    set_train = None  # links the sets' own model is fitted on, when it differs from the ranking's
    if len(linked) >= 10:
        rng = np.random.default_rng(seed + 1)
        order = list(rng.permutation(len(linked)))
        def rehearse(ids: list[str], links: list) -> list:
            """Each fold of these clauses scored by a model fitted on `links` without that fold."""
            out = []
            for hide in _run_folds(ids, sidx, runs, folds, np.random.default_rng(seed + 3)):
                if hide:
                    hs = sorted(hide)
                    sc = blend(hs, [(a_, b_) for a_, b_ in links if a_ not in hide])
                    out += [(sc[r].copy(), [tj[t] for t in gold[x]]) for r, x in enumerate(hs)]
            return out

        shuffled = [linked[i] for i in order]
        if held_set:
            # split conformal: the held clauses never train the sets' model, choose the blend or
            # pick the rule; they only set the cut-off
            held = [x for x in shuffled if x in held_set]
            set_train = cv_pairs
            if set_rule == "auto":
                rule_rows = rehearse([x for x in shuffled if x not in held_set], set_train)
            sc = blend(held, set_train)
            cal = [(sc[r].copy(), [tj[t] for t in gold[x]]) for r, x in enumerate(held)]
        else:
            cal = rehearse(shuffled, pairs)
            rule_rows = cal
    margin, rule, rule_sizes = float("nan"), "", {}
    if cal:
        rule, rule_sizes = _pick_set_rule(rule_rows, set_alpha, seed + 2) if set_rule == "auto" else (set_rule, {})
        margin = _conformal_q([_set_score(rule, r, g) for r, g in cal], set_alpha)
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
        Om, trust = _order_scores([sidx[x] for x in want], Yall)  # shown in `candidates` either way
        zO = _z(Om) * trust[:, None]
        sc = ((1 - weight - neighbour_weight - order_weight) * _z(Sm) + weight * _z(Bm) + neighbour_weight * _z(Km)
              + order_weight * zO)
        has = Yall.sum(1) > 0
        sc_set = blend(want, set_train) if (rule and set_train is not None) else None
        for r, x in enumerate(want):
            if rule:
                row = sc_set[r] if sc_set is not None else sc[r]
                sets_out[x] = [tids[j] for j in _set_members(rule, row, margin)]
            i = sidx[x]
            sim = np.where(has, SS[i], -np.inf)
            sim[i] = -np.inf
            near = [int(u) for u in np.argsort(-sim)[:NEIGHBOURS] if np.isfinite(sim[u])]
            nb_info[x] = [{"source_id": sids[u], "similarity": float(SS[i, u]), "targets": sorted(gold[sids[u]])}
                          for u in near]
            for rank, j in enumerate(np.argsort(-sc[r])[:k]):
                rows.append({"source_id": x, "target_id": tids[j], "rank": rank + 1, "score": float(sc[r, j]),
                             "tfidf": float(Sm[r, j]), "bridge": float(Bm[r, j]), "neighbours": float(Km[r, j]),
                             "order": float(Om[r, j]), "linked": tids[j] in gold.get(x, set())})
    schema = {"source_id": pl.String, "target_id": pl.String, "rank": pl.Int64, "score": pl.Float64,
              "tfidf": pl.Float64, "bridge": pl.Float64, "neighbours": pl.Float64,
              "order": pl.Float64, "linked": pl.Boolean}
    return Suggestions(pl.DataFrame(rows, schema=schema), float(weight), cv, br, s_terms, t_terms,
                       float(neighbour_weight), cv_grid, nb_info, sets_out, float(set_alpha), margin, len(cal), rule,
                       rule_sizes, bool(held_set) or (bool(cal) and not learned and set_rule != "auto"),
                       float(order_weight))
