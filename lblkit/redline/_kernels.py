"""Hot loops for alignment, kept small and free of Polars so they can move to Rust.

Each `_kernel_*` takes plain Python / NumPy inputs and returns plain outputs.
"""

from __future__ import annotations

import math
from collections import defaultdict
from difflib import SequenceMatcher

import numpy as np


def _kernel_lis_mask(seq: np.ndarray) -> np.ndarray:
    """Boolean mask of one longest strictly increasing subsequence of `seq` (O(n log n))."""
    n = len(seq)
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return mask
    tails: list[int] = []  # indices into seq
    prev = np.full(n, -1, dtype=np.int64)
    tail_vals: list[int] = []
    import bisect

    for i, v in enumerate(seq.tolist()):
        k = bisect.bisect_left(tail_vals, v)
        if k > 0:
            prev[i] = tails[k - 1]
        if k == len(tails):
            tails.append(i)
            tail_vals.append(v)
        else:
            tails[k] = i
            tail_vals[k] = v
    i = tails[-1]
    while i != -1:
        mask[i] = True
        i = int(prev[i])
    return mask


def _features(tokens: list[str]) -> dict[str, int]:
    """Bag of unigrams and bigrams."""
    f: dict[str, int] = defaultdict(int)
    for t in tokens:
        f[t] += 1
    for a, b in zip(tokens, tokens[1:]):
        f[a + " " + b] += 1
    return f


def _kernel_tfidf_vectors(token_lists: list[list[str]]) -> list[dict[str, float]]:
    """Unit-length sublinear TF-IDF vectors (unigrams + bigrams), as sparse dicts."""
    feats = [_features(t) for t in token_lists]
    df: dict[str, int] = defaultdict(int)
    for f in feats:
        for k in f:
            df[k] += 1
    n = len(feats)
    vecs = []
    for f in feats:
        v = {k: (1.0 + math.log(c)) * (math.log((1 + n) / (1 + df[k])) + 1.0) for k, c in f.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vecs.append({k: x / norm for k, x in v.items()})
    return vecs


def _kernel_candidate_scores(
    old_vecs: list[dict[str, float]],
    new_vecs: list[dict[str, float]],
    min_score: float = 0.2,
    max_postings: int = 400,
) -> list[tuple[int, int, float]]:
    """Cosine similarity for all (old, new) pairs that share a reasonably rare feature.

    Uses an inverted index over the new side; features that occur in more than
    `max_postings` new clauses are not used to *generate* candidates (they still count
    in the score through the full dot product computed by accumulation).
    """
    index: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for j, v in enumerate(new_vecs):
        for k, x in v.items():
            index[k].append((j, x))
    out: list[tuple[int, int, float]] = []
    for i, v in enumerate(old_vecs):
        acc: dict[int, float] = defaultdict(float)
        rare_hit: set[int] = set()
        for k, x in v.items():
            post = index.get(k)
            if not post:
                continue
            rare = len(post) <= max_postings
            for j, y in post:
                acc[j] += x * y
                if rare:
                    rare_hit.add(j)
        for j in rare_hit:
            s = acc[j]
            if s >= min_score:
                out.append((i, j, s))
    return out


def _kernel_char_ratio(a: str, b: str) -> float:
    """Character-level similarity (0..1) for short strings."""
    if not a and not b:
        return 1.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def _kernel_greedy_assign(
    pairs: list[tuple[int, int, float]], threshold: float
) -> list[tuple[int, int, float]]:
    """One-to-one assignment, best score first (2-approximation of max-weight matching)."""
    pairs = sorted((p for p in pairs if p[2] >= threshold), key=lambda p: (-p[2], p[0], p[1]))
    used_i: set[int] = set()
    used_j: set[int] = set()
    out = []
    for i, j, s in pairs:
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        out.append((i, j, s))
    return out


def _kernel_containment(small: list[str], big: list[str]) -> float:
    """Share of `small`'s word tokens (multiset) found in `big`."""
    if not small:
        return 0.0
    counts: dict[str, int] = defaultdict(int)
    for t in big:
        counts[t] += 1
    hit = 0
    for t in small:
        if counts[t] > 0:
            counts[t] -= 1
            hit += 1
    return hit / len(small)


def _kernel_token_opcodes(a: list[str], b: list[str]) -> list[tuple[str, int, int, int, int]]:
    """difflib opcodes over token lists (no autojunk, so long clauses diff correctly)."""
    return SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
