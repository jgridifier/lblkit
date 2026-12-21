"""Clause alignment between two document versions.

Steps
1. Exact anchors: clauses whose normalised body is identical (renumbering ignored).
   Duplicate bodies ("[Reserved]") are paired in document order.
2. Fuzzy pairs among the rest: TF-IDF cosine (unigrams + bigrams), plus a small bonus for
   sitting where the anchors predict and for keeping the same citation path. Short
   clauses use a character ratio instead. One-to-one, best first, above `threshold`.
3. Moves: matched pairs off the longest increasing subsequence of new positions.
4. Splits / merges: an unmatched clause whose words are mostly inside one clause on the
   other side is tagged as split from / merged into it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from ._kernels import (
    _kernel_candidate_scores,
    _kernel_char_ratio,
    _kernel_containment,
    _kernel_greedy_assign,
    _kernel_lis_mask,
    _kernel_tfidf_vectors,
)
from .text import norm_key, words

ALIGN_SCHEMA = {
    "old_idx": pl.Int64,
    "new_idx": pl.Int64,
    "op": pl.String,  # equal | modified | added | deleted | reseg (old clause re-split, same words)
    "score": pl.Float64,  # alignment similarity, 1.0 for exact
    "certainty": pl.Float64,  # how sure the pairing is: similarity plus lead over the runner-up
    "method": pl.String,  # exact | fuzzy | none
    "moved": pl.Boolean,
    "renumbered": pl.Boolean,
    "related_idx": pl.Int64,  # split source / merge target on the other side
    "relation": pl.String,  # split_from | merged_into | None
    "order": pl.Float64,  # position in the merged redline
}


@dataclass
class AlignParams:
    threshold: float = 0.42
    short_words: int = 6
    short_threshold: float = 0.72
    locality_bonus: float = 0.10
    locality_width: float = 6.0
    path_bonus: float = 0.05
    containment: float = 0.85
    min_split_words: int = 6
    reseg_max: int = 40
    extra: dict = field(default_factory=dict)


def _exact_anchors(old_keys: list[str], new_keys: list[str]) -> list[tuple[int, int]]:
    pos_new: dict[str, list[int]] = {}
    for j, k in enumerate(new_keys):
        pos_new.setdefault(k, []).append(j)
    pos_old: dict[str, list[int]] = {}
    for i, k in enumerate(old_keys):
        pos_old.setdefault(k, []).append(i)
    pairs = []
    for k, olds in pos_old.items():
        news = pos_new.get(k)
        if not news or not k:
            continue
        if len(olds) == 1 and len(news) == 1:
            pairs.append((olds[0], news[0]))
    # resolve duplicates in order, only within gaps between unique anchors
    pairs.sort()
    if pairs:
        mask = _kernel_lis_mask(np.array([j for _, j in pairs]))
        unique = [p for p, m in zip(pairs, mask) if m]
    else:
        unique = []
    taken_old = {i for i, _ in pairs}
    taken_new = {j for _, j in pairs}
    # duplicates: pair k-th occurrence with k-th occurrence inside the same anchor gap
    def gap_of(x: int, side: int) -> int:
        lo = 0
        for a in unique:
            if a[side] < x:
                lo += 1
        return lo

    for k, olds in pos_old.items():
        news = pos_new.get(k)
        if not news or not k or (len(olds) == 1 and len(news) == 1):
            continue
        by_gap_old: dict[int, list[int]] = {}
        for i in olds:
            if i not in taken_old:
                by_gap_old.setdefault(gap_of(i, 0), []).append(i)
        by_gap_new: dict[int, list[int]] = {}
        for j in news:
            if j not in taken_new:
                by_gap_new.setdefault(gap_of(j, 1), []).append(j)
        for g, oi in by_gap_old.items():
            for i, j in zip(oi, by_gap_new.get(g, [])):
                pairs.append((i, j))
                taken_old.add(i)
                taken_new.add(j)
        # leftovers across gaps: pair in order
        rest_old = [i for i in olds if i not in taken_old]
        rest_new = [j for j in news if j not in taken_new]
        for i, j in zip(rest_old, rest_new):
            pairs.append((i, j))
            taken_old.add(i)
            taken_new.add(j)
    return sorted(pairs)


def _predict_positions(anchors: list[tuple[int, int]], n_old: int) -> np.ndarray:
    """Expected new position for every old index, interpolated between ordered anchors."""
    if not anchors:
        return np.arange(n_old, dtype=float)
    a = sorted(anchors)
    mask = _kernel_lis_mask(np.array([j for _, j in a]))
    a = [p for p, m in zip(a, mask) if m]
    xs = np.array([i for i, _ in a], dtype=float)
    ys = np.array([j for _, j in a], dtype=float)
    return np.interp(np.arange(n_old, dtype=float), xs, ys)


def _moved_across(w: list[str], host: list[str], other_side: list[list[str]], host_was: int | None,
                  share: float = 0.5) -> bool:
    """Did an unmatched clause's text really move into (or out of) `host`, or does `host` only look like it?

    Containment alone says a deleted clause was merged whenever its words are inside some new clause.
    Two sibling provisions ("margin posted by ..." / "margin collected by ...") share nearly every word,
    so deleting one read as "folded into the other (text still there)". Compare instead with what the
    host was in the other version (`host_was`, its aligned counterpart): the words that set the unmatched
    clause apart from that counterpart must have arrived in (or left) the host. If the clause adds nothing
    over the counterpart, the merge claim stands: its text really is still there."""
    if host_was is None:
        return True
    from collections import Counter

    before = Counter(other_side[host_was])
    distinct = Counter(w) - before  # what the unmatched clause says that the host's counterpart did not
    if not distinct:
        return True
    change = Counter(host) - before  # what the host gained (merge) or what moved out of it (split)
    got = sum(min(k, change[t]) for t, k in distinct.items())
    return got >= share * sum(distinct.values())


def align(old: pl.DataFrame, new: pl.DataFrame, params: AlignParams | None = None) -> pl.DataFrame:
    """Align two structured clause tables (output of structure.add_structure)."""
    p = params or AlignParams()
    old_body = old["body"].to_list()
    new_body = new["body"].to_list()
    old_keys = [norm_key(t) for t in old_body]
    new_keys = [norm_key(t) for t in new_body]
    n_old, n_new = len(old_keys), len(new_keys)

    anchors = _exact_anchors(old_keys, new_keys)
    matched: dict[int, tuple[int, float, str]] = {i: (j, 1.0, "exact") for i, j in anchors}
    certainty: dict[int, float] = {}
    used_new = {j for _, j in anchors}

    rest_old = [i for i in range(n_old) if i not in matched]
    rest_new = [j for j in range(n_new) if j not in used_new]
    if rest_old and rest_new:
        pred = _predict_positions(anchors, n_old)
        old_tok = [words(old_body[i]) for i in rest_old]
        new_tok = [words(new_body[j]) for j in rest_new]
        vecs = _kernel_tfidf_vectors(old_tok + new_tok)
        ov, nv = vecs[: len(rest_old)], vecs[len(rest_old):]
        cands = _kernel_candidate_scores(ov, nv, min_score=0.15)
        old_path = old["path"].to_list()
        new_path = new["path"].to_list()
        scored: list[tuple[int, int, float]] = []
        seen = set()
        for a, b, s in cands:
            i, j = rest_old[a], rest_new[b]
            seen.add((a, b))
            short = min(len(old_tok[a]), len(new_tok[b])) < p.short_words
            if short:
                s = _kernel_char_ratio(old_keys[i], new_keys[j])
            s += p.locality_bonus * float(np.exp(-abs(j - pred[i]) / p.locality_width))
            if old_path[i] and old_path[i] == new_path[j]:
                s += p.path_bonus
            thr = p.short_threshold if short else p.threshold
            # store margin above threshold so short and long compete on one scale
            scored.append((i, j, s - thr))
        # very short clauses may share no feature at all ("(1) [Reserved]" vs "(1) Reserved."):
        # compare them by characters within a local window
        short_old = [k for k, a in enumerate(rest_old) if len(old_tok[k]) < p.short_words]
        short_new_by_pos = sorted((j, k) for k, j in enumerate(rest_new) if len(new_tok[k]) < p.short_words)
        for k in short_old:
            i = rest_old[k]
            for j, kk in short_new_by_pos:
                if abs(j - pred[i]) > 3 * p.locality_width or (k, kk) in seen:
                    continue
                s = _kernel_char_ratio(old_keys[i], new_keys[j])
                s += p.locality_bonus * float(np.exp(-abs(j - pred[i]) / p.locality_width))
                scored.append((i, j, s - p.short_threshold))
        best_i: dict[int, list[float]] = {}
        best_j: dict[int, list[float]] = {}
        for i, j, m in scored:
            best_i.setdefault(i, []).append(m)
            best_j.setdefault(j, []).append(m)
        for i, j, margin in _kernel_greedy_assign(scored, threshold=0.0):
            raw = margin + p.threshold
            matched[i] = (j, float(min(1.0, raw)), "fuzzy")
            # runner-up: the best competing margin for either clause (floor: no rival at all)
            rivals = sorted(best_i.get(i, []), reverse=True)[1:2] + sorted(best_j.get(j, []), reverse=True)[1:2]
            lead = margin - max(rivals + [-p.threshold])
            certainty[i] = float(min(1.0, max(0.0, raw + 0.5 * lead)))
            used_new.add(j)

    # moves: pairs off the LIS of new positions (by old order)
    pairs = sorted((i, j) for i, (j, _, _) in matched.items())
    lis = _kernel_lis_mask(np.array([j for _, j in pairs])) if pairs else np.zeros(0, bool)
    moved = {i for (i, _), m in zip(pairs, lis) if not m}

    # re-segmentation: between two anchors, if the old and new runs hold the same words in
    # the same order, the clauses were only split differently (page breaks, line wraps)
    reseg_old: set[int] = set()
    reseg_new: set[int] = set()
    if p.reseg_max > 0:
        anch = [(i, j) for (i, j), m in zip(pairs, lis) if m and matched[i][2] == "exact"]
        anch = [(-1, -1)] + anch + [(n_old, n_new)]
        new_of = {i: j for i, (j, _, _) in matched.items()}
        old_of = {j: i for i, (j, _, _) in matched.items()}
        for (i1, j1), (i2, j2) in zip(anch, anch[1:]):
            ro = list(range(i1 + 1, i2))
            rn = list(range(j1 + 1, j2))
            if not ro or not rn or len(ro) > p.reseg_max or len(rn) > p.reseg_max:
                continue
            # only regions whose clauses are not matched outside the region
            if any(new_of.get(i, j1 + 1) not in rn for i in ro if i in new_of):
                continue
            if any(old_of.get(j, i1 + 1) not in ro for j in rn if j in old_of):
                continue
            if all(i in new_of and old_keys[i] == new_keys[new_of[i]] for i in ro) and len(ro) == len(rn):
                continue
            wo = norm_key(" ".join(old["text"][i] for i in ro)).replace(" ", "")
            wn = norm_key(" ".join(new["text"][j] for j in rn)).replace(" ", "")
            if wo == wn:
                reseg_old.update(ro)
                reseg_new.update(rn)
        for i in list(matched):
            if i in reseg_old:
                del matched[i]
        used_new -= reseg_new

    old_path = old["path"].to_list()
    new_path = new["path"].to_list()
    old_markers = old["markers"].to_list()
    new_markers = new["markers"].to_list()

    rows = []
    for i, (j, s, method) in matched.items():
        op = "equal" if old_keys[i] == new_keys[j] else "modified"
        renum = (old_markers[i] or "") != (new_markers[j] or "") or (old_path[i] or "") != (new_path[j] or "")
        rows.append(
            {"old_idx": i, "new_idx": j, "op": op, "score": s, "certainty": certainty.get(i, s), "method": method, "moved": i in moved,
             "renumbered": renum, "related_idx": None, "relation": None}
        )

    # splits / merges for the leftovers
    new_words_all = [words(t) for t in new_body]
    old_words_all = [words(t) for t in old_body]
    old_of_new = {j: i for i, (j, _, _) in matched.items()}
    new_of_old = {i: j for i, (j, _, _) in matched.items()}
    for j in sorted(reseg_new):
        rows.append({"old_idx": None, "new_idx": j, "op": "equal", "score": 1.0, "certainty": 1.0, "method": "reseg", "moved": False,
                     "renumbered": False, "related_idx": None, "relation": "resegmented"})
    for i in sorted(reseg_old):
        rows.append({"old_idx": i, "new_idx": None, "op": "reseg", "score": 1.0, "certainty": 1.0, "method": "reseg", "moved": False,
                     "renumbered": False, "related_idx": None, "relation": "resegmented"})
    for j in range(n_new):
        if j in used_new or j in reseg_new:
            continue
        rel, best = None, 0.0
        w = new_words_all[j]
        if len(w) >= p.min_split_words:
            lo = max(0, int(np.searchsorted(sorted(old_of_new), j)) - 3)
            # look at old clauses near where this one sits, and all old clauses if few
            cand = range(n_old) if n_old <= 4000 else range(max(0, lo - 50), min(n_old, lo + 50))
            for i in cand:
                c = _kernel_containment(w, old_words_all[i])
                if c > best:
                    best, rel = c, i
        if rel is not None and best >= p.containment and not _moved_across(w, old_words_all[rel],
                                                                             new_words_all, new_of_old.get(rel)):
            best = min(best, p.containment - 1e-9)  # its words were in an old clause, but that clause kept them
        rows.append(
            {"old_idx": None, "new_idx": j, "op": "added", "score": best if rel is not None else 0.0, "certainty": None, "method": "none",
             "moved": False, "renumbered": False,
             "related_idx": rel if best >= p.containment else None,
             "relation": "split_from" if best >= p.containment else None}
        )
    for i in range(n_old):
        if i in matched or i in reseg_old:
            continue
        rel, best = None, 0.0
        w = old_words_all[i]
        if len(w) >= p.min_split_words:
            for j in range(n_new):
                c = _kernel_containment(w, new_words_all[j])
                if c > best:
                    best, rel = c, j
        if rel is not None and best >= p.containment and not _moved_across(w, new_words_all[rel],
                                                                             old_words_all, old_of_new.get(rel)):
            best = min(best, p.containment - 1e-9)  # the new clause holds words like these, but it held them before too
        rows.append(
            {"old_idx": i, "new_idx": None, "op": "deleted", "score": best if rel is not None else 0.0, "certainty": None, "method": "none",
             "moved": False, "renumbered": False,
             "related_idx": rel if best >= p.containment else None,
             "relation": "merged_into" if best >= p.containment else None}
        )

    # merged order: new clauses in order; deleted old clauses right after the new clause
    # that their nearest preceding matched old clause maps to
    prev_new = np.full(n_old, -1.0)
    last = -1.0
    for i in range(n_old):
        if i in new_of_old and i not in moved:
            last = float(new_of_old[i])
        prev_new[i] = last
    for r in rows:
        if r["new_idx"] is not None:
            r["order"] = float(r["new_idx"])
        else:
            r["order"] = prev_new[r["old_idx"]] + 0.5 + r["old_idx"] / (10 * max(1, n_old))
    df = pl.DataFrame(rows, schema=ALIGN_SCHEMA).sort("order")
    return df
