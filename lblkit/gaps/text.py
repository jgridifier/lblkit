"""Text features for gap checks: TF-IDF similarity, key terms, modality, numbers.

Hot loops are the `_kernel_*` functions: pure NumPy in, NumPy out, no Polars,
so they can move to Rust (lbl-lattice / lbl-sim crates) without touching callers.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..io import tokens

# ----------------------------------------------------------------------------- light stemming

_SUFFIXES = ("ations", "ation", "ments", "ment", "ings", "ing", "ies", "ied", "ed", "es", "s")


EXTRA_STOP = frozenset(
    (
        "every one least more than each per year years day days time times following "
        # legal drafting filler: frequent across rulebooks, says nothing about the obligation
        "use uses used using two three between place common determine determined provide provided apply "
        "applies applied paragraph paragraphs point points article articles section sections subparagraph "
        "referred accordance relevant including respect take taken account set out basis purpose purposes "
        "regard pursuant whether within other any all such case cases where which "
        "once has have had later since up based number different part related also"
    ).split()
)

_SURFACE: dict[str, Counter] = {}

# General words: frequent in any formal text and rare enough in a small corpus to look like key
# terms. They stay in the similarity scores but are never reported as a missing topic or a gap
# pattern, because a reviewer cannot act on "never mentions corresponding". (Stems: see stem().)
GENERAL_WORDS = frozenset(
    "associated corresponding equal equivalent last first second third new same similar various certain "
    "particular general specific main further additional respective respectively appropriate necessary "
    "possible available applicable sufficient adequate above below thereof therein herein hereby thereto "
    "otherwise way ways manner matter kind type item thing things make made get give given see consider "
    "considered ensure ensures ensured like unless until whereas therefore however thus include includes included "
    "including has have having other others following means".split()
)

_PLACEHOLDER = re.compile(r"^\s*\[(?:table|figure|image|chart|formula|equation|graphic|diagram)\b[^\]]*\]\s*$", re.IGNORECASE)


def is_placeholder(text: str) -> bool:
    """A reader's stand-in for content it skipped ("[Table skipped: Table 1 ...]"): nothing to compare."""
    return bool(_PLACEHOLDER.match(text or ""))


def is_general(term: str) -> bool:
    """True for a stem of a GENERAL_WORDS word (see above)."""
    return term in _GENERAL_STEMS





@lru_cache(maxsize=1 << 18)
def stem(t: str) -> str:
    """Very light suffix stripping; good enough to match 'reports'/'reporting'/'reported'."""
    if len(t) <= 4 or t[0].isdigit() or t.endswith(("ss", "us", "is")):
        return t
    for suf in _SUFFIXES:
        if t.endswith(suf) and len(t) - len(suf) >= 4:
            base = t[: -len(suf)]
            return base + "y" if suf in ("ies", "ied") else base
    return t


@lru_cache(maxsize=1 << 16)
def _stemmed(text: str) -> tuple[tuple[str, str], ...]:
    """(word, stem) for each token of a text; the same clause text is read many times per run."""
    return tuple((t, stem(t)) for t in tokens(text))


def terms(text: str) -> list[str]:
    out = []
    for t, st in _stemmed(text):
        c = _SURFACE.get(st)
        if c is None:
            c = _SURFACE[st] = Counter()
        c[t] += 1  # surface counts still grow per call, as before, so surface() reads the same
        out.append(st)
    return out


def surface(st: str) -> str:
    """Most frequent original word for a stem, for readable reasons."""
    c = _SURFACE.get(st)
    return c.most_common(1)[0][0] if c else st


def apply_synonyms(text: str, synonyms: dict[str, str] | None) -> str:
    """Rewrite phrases to a canonical term before any matching ('swap' -> 'derivative')."""
    if not synonyms:
        return text
    for phrase in sorted(synonyms, key=len, reverse=True):
        text = re.sub(r"\b" + re.escape(phrase) + r"\b", synonyms[phrase], text, flags=re.I)
    return text


def bigrams(ts: list[str]) -> list[str]:
    return [f"{a}_{b}" for a, b in zip(ts, ts[1:])]


# ----------------------------------------------------------------------------- TF-IDF


@dataclass
class Vectorizer:
    """TF-IDF over unigrams + bigrams, fitted on both corpora together."""

    max_features: int = 30000
    use_bigrams: bool = True
    vocab: dict[str, int] = field(default_factory=dict)
    idf: np.ndarray | None = None

    def _feats(self, text: str) -> list[str]:
        ts = terms(text)
        return ts + bigrams(ts) if self.use_bigrams else ts

    def fit(self, texts: list[str]) -> "Vectorizer":
        df: Counter[str] = Counter()
        for t in texts:
            df.update(set(self._feats(t)))
        n = len(texts)
        # keep features seen in >= 1 doc, drop those in > 60% of docs, cap by df
        items = [(f, c) for f, c in df.items() if c <= max(2, 0.6 * n)]
        items.sort(key=lambda fc: (-fc[1], fc[0]))
        items = items[: self.max_features]
        self.vocab = {f: i for i, (f, _) in enumerate(items)}
        self.idf = np.array([math.log((1 + n) / (1 + c)) + 1.0 for _, c in items], dtype=np.float64)
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        assert self.idf is not None, "fit first"
        X = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for i, t in enumerate(texts):
            for f, c in Counter(self._feats(t)).items():
                j = self.vocab.get(f)
                if j is not None:
                    X[i, j] = (1.0 + math.log(c)) * self.idf[j]
        return _kernel_l2_normalize(X)


def _kernel_l2_normalize(X: np.ndarray, block: int = 512) -> np.ndarray:
    """Rows scaled to unit length, a block of rows at a time (the same arithmetic as the whole
    matrix at once, without a float64 copy of it: 30,000 features x thousands of clauses)."""
    out = np.empty(X.shape, dtype=np.float32)
    for i in range(0, X.shape[0], block):
        B = X[i : i + block]
        norms = np.sqrt((B.astype(np.float64) ** 2).sum(axis=1, keepdims=True))
        norms[norms == 0] = 1.0
        out[i : i + block] = (B / norms).astype(np.float32)
    return out


def _kernel_cosine(A: np.ndarray, B: np.ndarray, block: int = 2048) -> np.ndarray:
    """Dense cosine matrix for L2-normalised rows, computed in row blocks."""
    out = np.empty((A.shape[0], B.shape[0]), dtype=np.float32)
    for i in range(0, A.shape[0], block):
        out[i : i + block] = A[i : i + block] @ B.T
    return out


def _kernel_rank_desc(S: np.ndarray) -> np.ndarray:
    """Rank (0 = best) of each entry within its row, descending."""
    order = np.argsort(-S, axis=1, kind="stable")
    ranks = np.empty_like(order)
    rows = np.arange(S.shape[0])[:, None]
    ranks[rows, order] = np.arange(S.shape[1])[None, :]
    return ranks


# ----------------------------------------------------------------------------- key terms


def key_terms(text: str, idf: dict[str, float], k: int = 6, min_idf: float = 1.5) -> list[str]:
    """Top-k unigram terms of a clause by tf-idf, skipping very common words."""
    cnt = Counter(t for t in terms(text) if not t.isdigit() and t not in EXTRA_STOP)
    scored = [(c * idf.get(t, 0.0), t) for t, c in cnt.items() if idf.get(t, 0.0) >= min_idf]
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [t for _, t in scored[:k]]


def unigram_idf(texts: list[str]) -> dict[str, float]:
    df: Counter[str] = Counter()
    for t in texts:
        df.update(set(terms(t)))
    n = len(texts)
    return {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}


# ----------------------------------------------------------------------------- modality, conditions, numbers

_MUST_NOT = re.compile(
    r"\b(?:must not|shall not|may not|cannot|can not|is prohibited|are prohibited|prohibit(?:s|ed)?|"
    r"is not permitted|are not permitted|no (?:person|entity|firm) (?:shall|may)|never)\b",
    re.I,
)
_MUST = re.compile(
    r"\b(?:must|shall|is required to|are required to|required to|has to|have to|is obliged to|"
    r"are obliged to|ensures?|employs?|implements?)\b",
    re.I,
)
_MAY = re.compile(r"\b(?:may|is permitted to|are permitted to|can|is allowed to|optionally)\b", re.I)
_SHOULD = re.compile(r"\b(?:should|is encouraged to|are encouraged to|recommended)\b", re.I)
_COND = re.compile(r"\b(?:if|when|where|whenever|unless|provided that|in the event|only if|except|subject to)\b", re.I)
_EXCEPT = re.compile(r"\b(?:unless|except|other than|exempt|exemption|does not apply)\b", re.I)

_NUM = re.compile(
    r"(?P<cur>[$€£]|\b(?:EUR|USD|GBP)\b)?\s?(?P<val>\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?!\d|[.,]\d)|\d+(?:[.,]\d+)*)\s*(?P<mult>thousand|million|billion|bn|m|k)?\s*"
    r"(?P<unit>%|percent|per cent|days?|business days?|hours?|minutes?|months?|years?|weeks?|euros?|dollars?|eur|usd)?",
    re.I,
)
_MULT = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9}


# "shall not exceed 500,000" sets a limit; it does not forbid the action it qualifies.
_LIMIT = re.compile(
    r"\b(?:shall|must|may|can)\s+not\s+(?:exceed|be\s+(?:less|lower|more|greater|higher|fewer)\s+than|"
    r"be\s+(?:below|above|under|over)|fall\s+below|go\s+below)\b",
    re.I,
)
# "is not required to", "need not", "shall not be required to" grant relief: a permission.
_RELIEF = re.compile(
    r"\b(?:(?:is|are|shall|will)\s+not\s+(?:be\s+)?(?:required|obliged|obligated)\s+to|need\s+not|"
    r"(?:is|are)\s+not\s+subject\s+to|(?:shall|does|do)\s+not\s+apply)\b",
    re.I,
)
_CUES = (("must_not", _MUST_NOT), ("must", _MUST), ("should", _SHOULD), ("may", _MAY))


def _neutralize(text: str) -> str:
    text = _LIMIT.sub(" must be at most ", text)
    return _RELIEF.sub(" may ", text)


def modality(text: str) -> str:
    """One of must_not, must, should, may, none (strongest cue wins). Quantity limits
    ('shall not exceed') read as must; relief ('is not required to') reads as may."""
    text = _neutralize(text)
    for name, rx in _CUES:
        if rx.search(text):
            return name
    return "none"


_ACTION_STOP = frozenset(
    "have has had be been being use used using make made take taken give given apply applied ensure provide "
    "provided any all other such also only".split()
)


def modal_actions(text: str, window: int = 5) -> dict[str, frozenset[str]]:
    """For each deontic cue in the text, the content terms in the few words after it
    (what is required, forbidden or allowed). Used to check that two clauses with opposite
    modality are about the same action before calling it a conflict."""
    text = _neutralize(text)
    out: dict[str, set[str]] = {}
    taken: list[tuple[int, int]] = []
    for name, rx in _CUES:
        for m in rx.finditer(text):
            if any(a <= m.start() < b for a, b in taken):
                continue  # 'shall' inside 'shall not'
            taken.append(m.span())
            after = text[m.end():].split()[: window + 2]
            got = [t for t in terms(" ".join(after)) if t not in _ACTION_STOP]
            out.setdefault(name, set()).update(got[:window])
    return {k: frozenset(v) for k, v in out.items()}


def has_condition(text: str) -> bool:
    return bool(_COND.search(text))


def has_exception(text: str) -> bool:
    return bool(_EXCEPT.search(text))


def numbers(text: str) -> list[tuple[str, float]]:
    """(unit, value) pairs for quantities with a unit or currency. Bare numbers are skipped
    because clause numbers and dates would swamp them."""
    out = []
    for m in _NUM.finditer(text):
        unit = (m.group("unit") or "").lower()
        cur = m.group("cur") or ""
        if not unit and not cur:
            continue
        raw = m.group("val")
        if re.fullmatch(r"\d+,\d{1,2}", raw):  # decimal comma: 0,10 %
            raw = raw.replace(",", ".")
        try:
            v = float(re.sub(r"[ ,\u00a0\u202f]", "", raw))
        except ValueError:
            continue
        mult = _MULT.get((m.group("mult") or "").lower(), 1.0)
        unit = {"percent": "%", "per cent": "%", "euros": "eur", "euro": "eur", "dollars": "usd", "dollar": "usd"}.get(unit, unit)
        unit = re.sub(r"s$", "", unit) if unit not in ("%",) else unit
        if cur:
            unit = {"$": "usd", "€": "eur", "£": "gbp"}.get(cur, cur.lower())
        out.append((unit or "?", v * mult))
    return out


def quantities(text: str, window: int = 4) -> list[tuple[str, float, frozenset[str]]]:
    """Like numbers(), plus the content terms within a few words either side: what the
    quantity measures ('99 percent ... confidence', '10 days ... margin period of risk').
    Two quantities only disagree when they share a unit and a context term."""
    out = []
    for m in _NUM.finditer(text):
        got = numbers(m.group(0))
        if not got:
            continue
        before = terms(" ".join(text[: m.start()].split()[-(window + 3):]))[-window:]
        after = terms(" ".join(text[m.end():].split()[: window + 3]))[:window]
        ctx = frozenset(t for t in before + after if not t[0].isdigit() and t not in _QTY_STOP)
        for unit, v in got:
            out.append((unit, v, ctx))
    return out


_QTY_STOP = frozenset(
    "than exceed exceeding least less more greater lower higher equal amount value total one two three "
    "day days business percent per cent eur euro euros usd dollar dollars million billion thousand year years "
    "month months hour hours minute minutes week weeks".split()
)


# natural-logic strength order of deontic operators (higher = stronger obligation)
MODAL_STRENGTH = {"must": 3, "should": 2, "may": 1, "none": 0}


_GENERAL_STEMS = frozenset(stem(w) for w in GENERAL_WORDS) | GENERAL_WORDS
