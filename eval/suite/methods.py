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
from typing import Callable

import numpy as np

from lblkit.methods import methods as _registry

SimFn = Callable[[list[str], list[str]], np.ndarray]


from lblkit.methods.bm25 import bm25  # noqa: E402  (built-ins now live in lblkit.methods)
from lblkit.methods.ncd import ncd  # noqa: E402
from lblkit.methods.tfidf_char import _char_grams, _hash_matrix, tfidf_char  # noqa: E402,F401
from lblkit.methods.tfidf_word import tfidf_word  # noqa: E402


def random_sim(a: list[str], b: list[str], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed + len(a) * 7919 + len(b)).random((len(a), len(b)))


SIMILARITY: dict[str, SimFn] = {
    "tfidf_word": tfidf_word,
    "tfidf_char": tfidf_char,
    "bm25": bm25,
    "ncd": ncd,
    "random": random_sim,
}
# every similarity method in the lblkit.methods registry is scoreable by name too
for _m in _registry(kind="similarity"):
    SIMILARITY.setdefault(_m.name, _m.fn)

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
