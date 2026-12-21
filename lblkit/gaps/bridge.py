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

Every suggestion is explainable: `why()` lists the word pairs that carried it, with how many
links taught each one.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from .text import Vectorizer, _kernel_cosine, is_general, surface, terms

WEIGHTS = (0.0, 0.3, 0.5, 0.7)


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


@dataclass
class Suggestions:
    candidates: pl.DataFrame
    weight: float
    cv: dict[float, float]
    bridge: Bridge
    s_terms: dict[str, set[str]]
    t_terms: dict[str, set[str]]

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
            weight: float | None = None, folds: int = 5, seed: int = 0, topk: int = 20) -> Suggestions:
    """Rank targets for source clauses (default: every source with no link) by tf-idf similarity
    blended with a word bridge learned from the mapping's links. `weight=None` picks the blend by
    cross-validation on the mapping's own links (hit@3 of hidden sources); `cv` reports each
    weight's score so the choice can be checked."""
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

    cv: dict[float, float] = {}
    if weight is None:
        linked = sorted(gold)
        rng = np.random.default_rng(seed)
        order = list(rng.permutation(len(linked)))
        hit = {w: [] for w in WEIGHTS}
        if len(linked) >= 10:
            for f in range(folds):
                hide = {linked[i] for i in order[f::folds]}
                br = Bridge(topk).fit(s_terms, t_terms, [(s, t) for s, t in pairs if s not in hide])
                hs = sorted(hide)
                Bm = br.scores(s_terms, hs, T, wi)
                Sm = S[[sidx[s] for s in hs]]
                for w in WEIGHTS:
                    sc = (1 - w) * _z(Sm) + w * _z(Bm)
                    top3 = np.argsort(-sc, axis=1)[:, :3]
                    hit[w] += [len({tids[j] for j in row} & gold[s]) > 0 for s, row in zip(hs, top3)]
            cv = {w: float(np.mean(v)) for w, v in hit.items()}
            best = max(cv.values())
            weight = min(w for w, v in cv.items() if v >= best - 1e-9)  # ties go to less bridge
        else:
            weight = 0.0
    br = Bridge(topk).fit(s_terms, t_terms, pairs)
    want = sources if sources is not None else [s for s in sids if s not in gold]
    want = [s for s in want if s in sset]
    rows = []
    if want:
        Bm = br.scores(s_terms, want, T, wi)
        Sm = S[[sidx[s] for s in want]]
        sc = (1 - weight) * _z(Sm) + weight * _z(Bm)
        for r, s in enumerate(want):
            for rank, j in enumerate(np.argsort(-sc[r])[:k]):
                rows.append({"source_id": s, "target_id": tids[j], "rank": rank + 1, "score": float(sc[r, j]),
                             "tfidf": float(Sm[r, j]), "bridge": float(Bm[r, j]),
                             "linked": tids[j] in gold.get(s, set())})
    schema = {"source_id": pl.String, "target_id": pl.String, "rank": pl.Int64, "score": pl.Float64,
              "tfidf": pl.Float64, "bridge": pl.Float64, "linked": pl.Boolean}
    return Suggestions(pl.DataFrame(rows, schema=schema), float(weight), cv, br, s_terms, t_terms)
