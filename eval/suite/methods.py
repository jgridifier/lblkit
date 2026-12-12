"""Methods the suite scores, per component. A method is a plain function, so a new one (an
embedding model, an LLM judge, a Rust kernel) is one more entry in a registry below.

Similarity methods  f(texts_a, texts_b) -> (len(a), len(b)) matrix, higher = more alike.
    tfidf_word   lblkit's own TF-IDF (stemmed words + bigrams), the default inside lblkit.gaps
    tfidf_char   TF-IDF over character 4-grams, hashed (robust to OCR noise and word forms)
    bm25         Okapi BM25 over lblkit's word terms, symmetrised
    ncd          normalised compression distance (zlib), 1 - NCD; no vocabulary at all
    random       uniform noise: the chance line
"""

from __future__ import annotations

import math
import re
import zlib
from typing import Callable

import numpy as np

from lblkit.gaps.text import Vectorizer, _kernel_cosine, terms

SimFn = Callable[[list[str], list[str]], np.ndarray]


def tfidf_word(a: list[str], b: list[str]) -> np.ndarray:
    vec = Vectorizer().fit(a + b)
    return _kernel_cosine(vec.transform(a), vec.transform(b))


def _char_grams(t: str, n: int = 4) -> list[str]:
    t = re.sub(r"\s+", " ", t.lower())
    return [t[i: i + n] for i in range(max(0, len(t) - n + 1))]


def _hash_matrix(texts: list[str], dims: int, feats) -> np.ndarray:
    X = np.zeros((len(texts), dims), dtype=np.float32)
    for i, t in enumerate(texts):
        for g in feats(t):
            X[i, zlib.crc32(g.encode()) % dims] += 1.0
    return X


def tfidf_char(a: list[str], b: list[str], dims: int = 1 << 14) -> np.ndarray:
    X = _hash_matrix(a + b, dims, _char_grams)
    df = (X > 0).sum(0)
    idf = np.log((1 + X.shape[0]) / (1 + df)) + 1.0
    X = np.log1p(X) * idf
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return (X[: len(a)] @ X[len(a):].T).astype(np.float64)


def bm25(a: list[str], b: list[str], k1: float = 1.2, bb: float = 0.75) -> np.ndarray:
    ta = [terms(t) for t in a]
    tb = [terms(t) for t in b]
    vocab = {w: i for i, w in enumerate(sorted({w for ts in ta + tb for w in ts}))}

    def tf(docs):
        X = np.zeros((len(docs), len(vocab)), dtype=np.float32)
        for i, ts in enumerate(docs):
            for w in ts:
                X[i, vocab[w]] += 1
        return X

    A, B = tf(ta), tf(tb)

    def score(Q, D):
        n = D.shape[0]
        df = (D > 0).sum(0)
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        dl = D.sum(1, keepdims=True)
        W = D * (k1 + 1) / (D + k1 * (1 - bb + bb * dl / max(dl.mean(), 1e-9)))
        return ((Q > 0).astype(np.float32) * idf) @ W.T

    S = score(A, B) + score(B, A).T
    S = S / (S.max(axis=1, keepdims=True) + 1e-9)
    return S.astype(np.float64)


def ncd(a: list[str], b: list[str]) -> np.ndarray:
    ea = [x.lower().encode() for x in a]
    eb = [x.lower().encode() for x in b]
    ca = [len(zlib.compress(x, 6)) for x in ea]
    cb = [len(zlib.compress(x, 6)) for x in eb]
    S = np.zeros((len(a), len(b)))
    for i, x in enumerate(ea):
        for j, y in enumerate(eb):
            cxy = len(zlib.compress(x + b" " + y, 6))
            S[i, j] = 1.0 - (cxy - min(ca[i], cb[j])) / max(ca[i], cb[j])
    return S


def random_sim(a: list[str], b: list[str], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed + len(a) * 7919 + len(b)).random((len(a), len(b)))


SIMILARITY: dict[str, SimFn] = {
    "tfidf_word": tfidf_word,
    "tfidf_char": tfidf_char,
    "bm25": bm25,
    "ncd": ncd,
    "random": random_sim,
}

# NCD is O(n*m) compressions; skip it on corpora bigger than this many pairs
NCD_MAX_PAIRS = 120_000


def similarity(name: str, a: list[str], b: list[str]) -> np.ndarray | None:
    if name == "ncd" and len(a) * len(b) > NCD_MAX_PAIRS:
        return None
    return SIMILARITY[name](a, b)


# ----------------------------------------------------------------------------- simple rule baselines

_NEG = re.compile(r"\b(not|no|never|prohibited|forbidden|barred)\b", re.I)
_PERM = re.compile(r"\b(may|permitted|allowed|optional)\b", re.I)
_OBL = re.compile(r"\b(shall|must|required)\b", re.I)
_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def keyword_conflict(a: str, b: str) -> bool:
    """What a regex reviewer checks: negation words, permission words or the digits differ."""
    if bool(_NEG.search(a)) != bool(_NEG.search(b)):
        return True
    if bool(_OBL.search(a)) and bool(_PERM.search(b)) and not _PERM.search(a):
        return True
    return sorted(_NUM.findall(a)) != sorted(_NUM.findall(b))


def length_direction(a: str, b: str) -> str:
    """Baseline direction label from length alone: a shorter target covers less."""
    la, lb = len(a.split()), len(b.split())
    if abs(la - lb) <= max(2, 0.05 * la):
        return "equivalent"
    return "narrower" if lb < la else "broader"


def pmath_log(x: float) -> float:
    return math.log(max(x, 1e-12))
