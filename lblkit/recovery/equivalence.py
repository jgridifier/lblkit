"""Is a changed sentence a real change, or the same thing said another way?

Plans are rewritten between versions. Most of the edits a sentence diff sees are not changes
of substance: a figure restated in other units ("EUR 2 billion" -> "EUR 2,000 million"), a
date in another format, a defined name used instead of the full one, a verb swapped for a
synonym ("monitors" -> "tracks"), house style ("in order to" -> "to"). This module decides,
for one pair of aligned sentences, which of four things happened:

    identical  nothing but casing, punctuation and spacing differs
    restated   the same words, with figures / dates / names written another way
    reworded   additionally a few words swapped one-for-one, with every element that
               carries substance unchanged
    changed    anything else

It does not use a thesaurus and is not tuned to any one plan. It works the other way round:
it lists what *carries substance* in a plan sentence and calls a pair "reworded" only when
all of that is the same on both sides and the rest of the difference is small one-for-one
swaps. What carries substance:

* quantities, compared by value after normalising currency, scale words, per cent / bps,
  number words and time units (a rounded restatement counts as the same value only when the
  shorter form keeps at least ``ROUND_SIG_FIGS`` significant figures);
* dates (any common format, quarters);
* obligation and negation words (must / shall / should / may / will / would / not / never /
  without ...), bound words (at least / up to / approximately / more than ...), frequency
  (daily ... annually), quantifiers (all / only / certain / each ...), conditions and
  exceptions (if / unless / except / subject to ...), and / or;
* direction words with an opposite (increase / decrease, above / below, approve / reject,
  include / exclude, ...);
* domain terms from the recovery lexicons (capital, liquidity, deposits, CET1, bridge bank,
  ...), named roles (Chief Risk Officer, Board) and legal entities, and the order in which
  roles and entities appear (so "A lends to B" -> "B lends to A" is a change).

Words outside those classes may be swapped one-for-one (up to ``MAX_SWAP_WORDS`` words a side,
and up to ``MAX_SWAP_SHARE`` of the sentence). A word added or dropped outright is always a
change. So is a swap where both words also appear in the other plan (two distinct terms the
plans both use, not a change of vocabulary).

Known limits (also tested, see tests/test_recovery_equivalence.py):
* a swap to an opposite word that is not in the direction list ("monitors" -> "ignores") is
  read as rewording;
* negation hidden in a word ("unlikely", "insufficient") is only caught when the word itself
  changes, which it then does as an ordinary swap: so "likely" -> "unlikely" is read as
  rewording unless both words appear in both plans.
"""

from __future__ import annotations

import difflib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

from ..gaps.text import stem
from . import extract as X

ROUND_SIG_FIGS = 3
MAX_SWAP_WORDS = 3
MAX_SWAP_SHARE = 0.34

# --------------------------------------------------------------------------- quantities

_WORD_NUM = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}
_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "mn": 1e6, "mm": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9,
          "b": 1e9, "trillion": 1e12, "tn": 1e12, "tr": 1e12}
_CUR = {"$": "USD", "us$": "USD", "usd": "USD", "€": "EUR", "eur": "EUR", "£": "GBP", "gbp": "GBP", "chf": "CHF",
        "¥": "JPY", "jpy": "JPY", "cad": "CAD", "c$": "CAD", "dollars": "USD", "dollar": "USD", "euros": "EUR",
        "euro": "EUR", "pounds": "GBP"}
# unit -> (dimension, factor to the dimension's base)
_UNIT = {
    "%": ("pct", 1.0), "percent": ("pct", 1.0), "per cent": ("pct", 1.0), "pct": ("pct", 1.0),
    "bps": ("pct", 0.01), "bp": ("pct", 0.01), "basis points": ("pct", 0.01), "basis point": ("pct", 0.01),
    "percentage points": ("pp", 1.0), "percentage point": ("pp", 1.0), "pp": ("pp", 1.0),
    "x": ("times", 1.0), "times": ("times", 1.0),
    "business days": ("bday", 1.0), "business day": ("bday", 1.0),
    "calendar days": ("day", 1.0), "calendar day": ("day", 1.0), "days": ("day", 1.0), "day": ("day", 1.0),
    "weeks": ("day", 7.0), "week": ("day", 7.0), "hours": ("hour", 1.0), "hour": ("hour", 1.0),
    "minutes": ("hour", 1 / 60), "minute": ("hour", 1 / 60),
    "months": ("month", 1.0), "month": ("month", 1.0), "years": ("month", 12.0), "year": ("month", 12.0),
}
_NUMWORD_RE = "|".join(sorted(_WORD_NUM, key=len, reverse=True))
_UNIT_RE = "|".join(re.escape(u) for u in sorted(_UNIT, key=len, reverse=True))
_SCALE_RE = "|".join(sorted(_SCALE, key=len, reverse=True))
_QTY = re.compile(
    r"(?P<cur>US\$|C\$|[$€£¥]|\b(?:USD|EUR|GBP|CHF|JPY|CAD)\b)?\s?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\b(?:" + _NUMWORD_RE + r")\b)"
    r"(?:-|\s)?(?P<scale>(?:\b|(?<=\d))(?:" + _SCALE_RE + r")\b)?"
    r"\s?(?P<cur2>\b(?:dollars?|euros?|pounds)\b)?"
    r"\s?(?P<unit>%|(?:" + _UNIT_RE + r")\b)?",
    re.I,
)

_MONTHS = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"])}
_MON_RE = r"(?P<mon>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4}
_ORDINAL_WORDS = {w: i + 1 for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split())}
_ORDINAL_WORDS.update({"1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "q1": 1, "q2": 2, "q3": 3, "q4": 4, "h1": 1, "h2": 2})
_DATES = [
    re.compile(_MON_RE + r"\s+(?P<d>\d{1,2})(?:st|nd|rd|th)?,?\s+(?P<y>(?:19|20)\d\d)", re.I),
    re.compile(r"(?P<d>\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MON_RE + r",?\s+(?P<y>(?:19|20)\d\d)", re.I),
    re.compile(r"(?<![:\w])(?P<y>(?:19|20)\d\d)-(?P<m>\d\d)-(?P<d>\d\d)"),
    re.compile(r"\b(?P<q>[1-4])Q\s?(?P<y>(?:19|20)\d\d)\b|\bQ(?P<q2>[1-4])\s?(?P<y2>(?:19|20)\d\d)\b"),
    re.compile(r"\b(?P<qo>first|second|third|fourth|1st|2nd|3rd|4th)\s+quarter\s+(?:of\s+)?(?P<y3>(?:19|20)\d\d)\b", re.I),
    re.compile(_MON_RE + r"\s+(?P<y>(?:19|20)\d\d)\b", re.I),
]


def _month(s: str) -> int:
    s = s.lower().rstrip(".")
    for name, n in _MONTHS.items():
        if name.startswith(s[:3]):
            return n
    return 0


def _date_token(m: re.Match) -> str:
    g = m.groupdict()
    if g.get("q") or g.get("q2"):
        return f"⟨date:{g.get('y') or g.get('y2')}Q{g.get('q') or g.get('q2')}⟩"
    if g.get("qo"):
        return f"⟨date:{g['y3']}Q{_ORD[g['qo'].lower()]}⟩"
    y = g["y"]
    mo = int(g["m"]) if g.get("m") else _month(g["mon"])
    if g.get("d"):
        return f"⟨date:{y}-{mo:02d}-{int(g['d']):02d}⟩"
    return f"⟨date:{y}-{mo:02d}⟩"


@dataclass(frozen=True)
class Qty:
    dim: str            # "USD", "pct", "day", "count", ...
    value: float        # in the dimension's base unit
    sig: int            # significant figures as written
    raw: str

    @property
    def is_figure(self) -> bool:
        """What a reader calls a figure: a unit or currency, a scale word, or a number that is not a
        small count ("six material entities" is a count, "1,250" and "2.5" are figures)."""
        if self.dim != "count":
            return True
        return self.value >= 10 or self.value != int(self.value)

    @property
    def token(self) -> str:
        return f"⟨q:{self.dim}:{self.value:.12g}⟩"

    def same_as(self, other: "Qty", round_sig: int = ROUND_SIG_FIGS) -> bool:
        if self.dim != other.dim:
            # basis points are hundredths of a percentage point as well as of a percent:
            # "150 basis points above" and "1.5 percentage points above" say the same thing
            dims = {self.dim, other.dim}
            bp = any(re.search(r"\bb(?:asis\s+)?p(?:oint)?s?\b", q.raw, re.I) for q in (self, other) if q.dim == "pct")
            if not (dims == {"pct", "pp"} and bp):
                return False
        if math.isclose(self.value, other.value, rel_tol=1e-9, abs_tol=1e-12):
            return True
        # a rounded restatement: the less precise form keeps >= round_sig significant figures and
        # the precise value rounds to it ("$658,968 million" -> "$659.0 billion")
        lo = self if self.sig <= other.sig else other
        hi = other if lo is self else self
        if lo.sig < round_sig or lo.value == 0:
            return False
        return _round_sig(hi.value, lo.sig) == _round_sig(lo.value, lo.sig)


def _round_sig(v: float, n: int) -> float:
    if v == 0:
        return 0.0
    return round(v, -int(math.floor(math.log10(abs(v)))) + (n - 1))


def _sig_figs(num: str) -> int:
    s = num.replace(",", "").lstrip("0")
    if "." in s:
        return max(1, len(s.replace(".", "").lstrip("0")))
    return max(1, len(s.rstrip("0")))


def _parse_qty(m: re.Match) -> Qty | None:
    num, scale, unit = m.group("num"), (m.group("scale") or "").lower(), (m.group("unit") or "").lower()
    cur = (m.group("cur") or m.group("cur2") or "").lower()
    if num.lower() in _WORD_NUM:
        v, sig = float(_WORD_NUM[num.lower()]), 1
    else:
        v, sig = float(num.replace(",", "")), _sig_figs(num)
    # a single letter scale ("m", "b") only counts right after a currency figure
    if scale in ("m", "b", "k") and not cur:
        scale = ""
    v *= _SCALE.get(scale, 1.0)
    if cur:
        dim = _CUR.get(cur, cur.upper())
        if unit in ("%", "percent", "per cent"):
            dim = "pct"
    elif unit:
        dim, f = _UNIT.get(unit, (unit, 1.0))
        v *= f
    elif scale:
        dim = "count"
    else:
        dim = "count"
    return Qty(dim, v, sig, m.group(0).strip())


_CITE = re.compile(
    r"\b\d+\s+(?:U\.S\.C\.|CFR|C\.F\.R\.)\s*(?:Part\s+)?§*\s*[\d.()a-z]*"
    r"|§+\s*[\d.()a-z]+|\b(?:Section|Article|Part|Rule|Annex|Form|Regulation)\s+[A-Z]?[\d.()a-z\-]*\d[\d.()a-z\-]*"
    r"|\b10-[KQ]\b|\bY-\d+[A-Z]*\b|\b(?:Tier|Level|Stage|Phase|Pillar)\s+\d\b|\bCET\s?1\b",
    re.I,
)
_RENUMBER = re.compile(r"\b(Exhibit|Table|Figure|Chart|Appendix|Schedule)\s+[A-Z\d]+(?:[.\-][A-Z\d]+)*\b")


def _prep(text: str) -> str:
    """Dates and citations become opaque tokens; internal exhibit / table numbers are dropped."""
    text = _CITE.sub(lambda m: "⟨cite:" + re.sub(r"\W+", "", m.group(0).lower()) + "⟩", text)
    for rx in _DATES:
        text = rx.sub(_date_token, text)
    return _RENUMBER.sub(lambda m: m.group(1), text)


def quantities(text: str) -> list[Qty]:
    """Quantities in a sentence (dates and legal citations excluded), normalised by value."""
    return [q for q, _ in _quantities_with_spans(_prep(text))]


def _sentence_start(text: str, i: int) -> bool:
    before = text[:i].rstrip(" \"'“(")
    return not before or before[-1] in ".:;!?\n-•"


def _quantities_with_spans(text: str) -> list[tuple[Qty, tuple[int, int]]]:
    out = []
    inside = [m.span() for m in re.finditer(r"⟨[^⟩]*⟩", text)]
    for m in _QTY.finditer(text):
        if not m.group("num") or any(a <= m.start() < b for a, b in inside):
            continue
        n0 = m.group("num")
        if n0[0].isalpha() and n0[0].isupper() and not _sentence_start(text, m.start("num")):
            continue  # "Capital One", "Tier One": a name, not a number
        q = _parse_qty(m)
        if q is None:
            continue
        # bare years, item numbers ("Option 3") and exhibit ids are not quantities
        if q.dim == "count" and not m.group("scale"):
            n = m.group("num")
            before = text[max(0, m.start() - 12): m.start()].lower()
            if re.fullmatch(r"(?:19|20)\d\d", n) or re.search(r"(?:option|scenario|tier|level|stage|phase|item|no\.|number|exhibit|table|figure|chart|appendix|annex)\s*$", before):
                continue
            if re.match(r"\d", n) and text[m.end(): m.end() + 1] in (".",) and re.match(r"\.\d", text[m.end(): m.end() + 2]):
                continue  # part of a dotted id
        out.append((q, m.span()))
    return out


def figure_key(f) -> tuple[str, float]:
    """Value-normalised key for an extract.Figure (11.5% == 11.50 per cent, 150 bps == 1.5%)."""
    unit = f.unit.split()
    cur = unit[0] if unit and unit[0] in ("USD", "EUR", "GBP", "CHF", "JPY", "CAD") else ""
    rest = " ".join(unit[1:] if cur else unit)
    v = f.value * _SCALE.get(rest, 1.0)
    if cur and rest not in ("%",):
        return (cur, round(v, 9))
    dim, fac = _UNIT.get(rest, (rest or "count", 1.0))
    return (dim, round(v * fac, 9))


# --------------------------------------------------------------------------- word classes

def _phrase_map(groups: dict[str, list[str]]) -> list[tuple[re.Pattern, str]]:
    out = []
    for tok, phrases in groups.items():
        for p in sorted(phrases, key=len, reverse=True):
            body = re.escape(p).replace(r"\ ", r"\s+")
            lead = r"\b" if p[0].isalnum() else ""
            tail = r"\b" if p[-1].isalnum() else ""
            out.append((re.compile(r"(?<![⟨:\w])" + lead + body + tail + r"(?![⟩\w])", re.I), f" {tok} "))
    return out


# Multi-word function phrases with a plain equivalent (plain-language drafting guides). Applied
# before tokenising; single-word synonyms need no list, they are handled as swaps.
_FUNCTION_PHRASES = _phrase_map({
    "to": ["in order to", "so as to"],
    "before": ["prior to", "in advance of"],
    "after": ["subsequent to", "following the completion of"],
    "under": ["pursuant to", "in accordance with", "in compliance with", "as required by", "as set out in", "per"],
    "if": ["in the event that", "in the event of", "in case of", "in the case of", "should it be the case that"],
    "about": ["with respect to", "with regard to", "in respect of", "in relation to"],
    "and": ["as well as", "together with"],
    "can": ["is able to", "are able to", "has the ability to", "have the ability to"],
    "because": ["due to the fact that", "owing to the fact that", "since"],
    "now": ["at this point in time", "at present", "currently"],
})
# Obligation, negation and tense: kept as tokens, never swappable.
_MODALS = _phrase_map({
    "⟨not⟩": ["not", "n't", "never", "no", "none", "neither", "nor", "without", "cannot"],
    "⟨must⟩": ["must", "shall", "is required to", "are required to", "required to", "has to", "have to",
               "is obliged to", "are obliged to", "is obligated to", "are obligated to"],
    "⟨should⟩": ["should", "ought to", "is expected to", "are expected to"],
    "⟨may⟩": ["may", "can", "might", "could", "is permitted to", "are permitted to", "is allowed to", "are allowed to"],
    "⟨will⟩": ["will", "is going to", "are going to"],
    "⟨would⟩": ["would"],
})
_BOUNDS = _phrase_map({
    "⟨le⟩": ["up to", "no more than", "not more than", "at most", "a maximum of", "maximum of", "not to exceed",
             "not exceeding", "capped at"],
    "⟨ge⟩": ["at least", "no less than", "not less than", "a minimum of", "minimum of", "no fewer than", "not below"],
    "⟨approx⟩": ["approximately", "approx.", "approx", "around", "roughly", "about", "circa", "some", "nearly",
                 "almost", "close to", "just under", "just over", "~"],
    "⟨gt⟩": ["more than", "greater than", "in excess of", "over", "above", "exceeding", "higher than"],
    "⟨lt⟩": ["less than", "fewer than", "below", "under", "lower than"],
})
_FREQ = _phrase_map({
    "⟨freq:intraday⟩": ["intraday", "intra-day", "several times a day", "throughout the day"],
    "⟨freq:day⟩": ["daily", "every day", "each day", "per day", "on a daily basis", "every business day", "each business day"],
    "⟨freq:week⟩": ["weekly", "every week", "each week", "per week", "on a weekly basis", "once a week"],
    "⟨freq:month⟩": ["monthly", "every month", "each month", "per month", "on a monthly basis", "once a month"],
    "⟨freq:quarter⟩": ["quarterly", "every quarter", "each quarter", "per quarter", "on a quarterly basis",
                       "every three months", "once a quarter"],
    "⟨freq:half⟩": ["semi-annually", "semiannually", "half-yearly", "twice a year", "every six months", "biannually"],
    "⟨freq:year⟩": ["annually", "yearly", "every year", "each year", "per year", "per annum", "on an annual basis",
                    "once a year", "every twelve months", "every 12 months"],
})
# Words whose swap is never "rewording": quantifiers, conditions, connectives.
_PROTECTED_WORDS = set("""
and or nor but either both all every each any some certain only solely exclusively most majority minority
partial partially fully entire entirely whole several few many if unless except excluding excluded including
include provided subject when whenever where whereas until once while only also other another same different
new existing former current prior future first last primary secondary main principal additional further
""".split())
# Direction words: pairs of opposite poles. A swap from one pole to the other is a change; a
# swap inside a pole ("increase" -> "rise") is not.
_OPPOSITES = [
    ("increase rise raise grow expand gain inflow higher more greater upper above over exceed after later",
     "decrease fall lower reduce reduction shrink contract loss outflow less fewer under below before earlier"),
    ("maximum max ceiling cap", "minimum min floor"),
    ("approve approval accept agree", "reject rejection decline refuse disagree"),
    ("permit allow authorise authorize", "prohibit forbid disallow ban"),
    ("include add retain keep", "exclude remove drop"),
    ("start begin commence open enter launch", "stop end cease terminate close exit"),
    ("buy acquire purchase", "sell dispose divest"),
    ("insured secured senior internal domestic interim voluntary solvent likely sufficient adequate material significant critical",
     "uninsured unsecured junior subordinated external foreign final involuntary insolvent unlikely insufficient inadequate immaterial insignificant noncritical"),
    ("long public", "short private"),
    ("monitor monitors track observe enforce follow heed", "ignore ignores disregard disregards neglect overlook"),
    ("full", "partial"),
]
_POLE: dict[str, set[int]] = {}


def _inflections(w: str) -> set[str]:
    out = {w, w + "s", w + "es", w + "ed", w + "ing", w + "d"}
    if w.endswith("e"):
        out |= {w[:-1] + "ing"}
    if w.endswith("y"):
        out |= {w[:-1] + "ies", w[:-1] + "ied"}
    return out


for _k, (_p, _n) in enumerate(_OPPOSITES):
    for _side, _words in ((0, _p), (1, _n)):
        for _w in _words.split():
            for _f in _inflections(_w):
                _POLE.setdefault(stem(_f), set()).add(2 * _k + _side)


def _opposite(wa: list[str], wb: list[str]) -> bool:
    pa = set().union(*(_POLE.get(w, set()) for w in wa)) if wa else set()
    pb = set().union(*(_POLE.get(w, set()) for w in wb)) if wb else set()
    return any((p ^ 1) in pb for p in pa)


_STOP = set("""
a an the is are was were be been being am of by for with at on in into onto as that which who whom whose it
its it's their theirs them they this these those there here also then thus to from has have had having do
does did done such its our we us your his her he she so very
""".split())


# Generic words that occur inside domain phrases but carry no domain concept by themselves.
_GENERIC = set("""
off one but more down back act action change state cover inform long high run stand stop last line hold fire
dry light making moving non data since event general home public statement exercise testing test reaction
previous prior total point return term third party specific source enhance feedback cut early fast slow
wide severe plausible orderly single multiple common net reverse right support unit book stand and cover
inform approve approval escalate escalation manage management perform performance agree raise issue report
reporting announce comp entry clear operations decision press accountable accountability responsible
responsibility audit oversight procedure policy body function plan
""".split())


@lru_cache(maxsize=1)
def _domain_stems() -> frozenset[str]:
    """Stems of the domain terms in the recovery lexicons: the facet phrases and the item names
    (capital, liquidity, deposit, cet1, bridge, receivership, ...)."""
    words: set[str] = set()
    for terms in X.FACETS.values():
        for t in terms:
            words.update(re.findall(r"[a-z0-9]+", t.lower()))
    for lex in (X.OPTIONS, X.INDICATORS, X.SCENARIOS, X.STRATEGIES):
        for key in lex:
            words.update(key.split("_"))
    words = {w for w in words if len(w) >= 3} - _STOP - _GENERIC
    return frozenset(stem(w) for w in words)


def _is_domain(tok: str) -> bool:
    if tok.startswith("⟨"):
        return True
    ds = _domain_stems()
    return tok in ds or any(len(d) >= 5 and tok.startswith(d) for d in ds)


# --------------------------------------------------------------------------- canonical form

@dataclass
class Canon:
    tokens: list[str]
    qtys: list[Qty]
    raw_tokens: list[str]                  # surface word for each token (for reasons)
    participants: list[str] = field(default_factory=list)   # roles / entities in order of appearance


def _alias_apply(text: str, aliases: dict[str, str] | None) -> str:
    if not aliases:
        return text
    for short, full in sorted(aliases.items(), key=lambda kv: -len(kv[0])):
        text = re.sub(r"\b" + re.escape(full) + r"\b", short, text)
    return text


def canon(text: str, aliases: dict[str, str] | None = None) -> Canon:
    """Canonical token list for one sentence (see the module docstring)."""
    t = _alias_apply(text, aliases)
    t = _prep(t)
    qtys: list[Qty] = []
    pieces, last = [], 0
    for q, (s, e) in _quantities_with_spans(t):
        pieces.append(t[last:s])
        pieces.append(f" {q.token} ")
        qtys.append(q)
        last = e
    pieces.append(t[last:])
    t = "".join(pieces)
    t = re.sub(r"(\w)'s\b|(\w)’s\b", r"\1\2", t)
    t = re.sub(r"(?<=\w)[-–](?=\w)(?![^⟨]*⟩)", " ", t).replace("/", " / ")
    for rx, rep in _FUNCTION_PHRASES + _FREQ + _BOUNDS + _MODALS:
        t = rx.sub(rep, t)
    toks, raws = [], []
    for w in re.findall(r"⟨[^⟩]+⟩|[A-Za-z][A-Za-z0-9&.]*[A-Za-z0-9]|[A-Za-z]|\d+(?:\.\d+)*", t):
        if w.startswith("⟨"):
            toks.append(w)
            raws.append(w)
            continue
        lw = w.lower().strip(".")
        if lw in _ORDINAL_WORDS:  # "second quarter" vs "fourth quarter" is a change, like 2 vs 4
            toks.append(f"⟨ord:{_ORDINAL_WORDS[lw]}⟩")
            raws.append(w)
            continue
        if lw in _WORD_NUM and w[0].islower():
            toks.append(f"⟨q:count:{float(_WORD_NUM[lw]):.12g}⟩")
            raws.append(w)
            continue
        if lw in _STOP or not lw:
            continue
        toks.append(stem(lw))
        raws.append(w)
    parts = sorted([(m.start(), r) for r in X.roles(text) for m in re.finditer(re.escape(r), text, re.I)]
                   + [(m.start(), X.norm_entity(e)) for e in X.entities(text) for m in re.finditer(re.escape(e), text)])
    return Canon(toks, qtys, raws, [p for _, p in parts])


# --------------------------------------------------------------------------- comparison

@dataclass
class Verdict:
    kind: str                                  # identical | restated | reworded | changed
    swaps: list[tuple[str, str]] = field(default_factory=list)
    restated: list[tuple[str, str]] = field(default_factory=list)   # (raw a, raw b) same value
    changes: list[str] = field(default_factory=list)                # plain reasons, for 'changed'
    old_figures: list[str] = field(default_factory=list)
    new_figures: list[str] = field(default_factory=list)

    @property
    def same_substance(self) -> bool:
        return self.kind in ("identical", "restated", "reworded")


_TOK_NAME = {"⟨not⟩": "not", "⟨must⟩": "must", "⟨should⟩": "should", "⟨may⟩": "may", "⟨will⟩": "will",
             "⟨would⟩": "would", "⟨le⟩": "at most", "⟨ge⟩": "at least", "⟨approx⟩": "approximately",
             "⟨gt⟩": "more than", "⟨lt⟩": "less than"}


def _name(tok: str, raw: str) -> str:
    if tok in _TOK_NAME:
        return _TOK_NAME[tok]
    if tok.startswith("⟨freq:"):
        return {"intraday": "intraday", "day": "daily", "week": "weekly", "month": "monthly", "quarter": "quarterly",
                "half": "semi-annually", "year": "annually"}[tok[6:-1]]
    if tok.startswith("⟨date:"):
        return tok[6:-1]
    return raw


def _unify_qtys(a: Canon, b: Canon, round_sig: int) -> list[tuple[str, str]]:
    """Rewrite B's quantity tokens to A's when they are the same value; return the restated pairs."""
    pairs = []
    used: set[int] = set()
    for j, qb in enumerate(b.qtys):
        for i, qa in enumerate(a.qtys):
            if i in used or qa.token == qb.token and qa.raw == qb.raw:
                continue
            if qa.same_as(qb, round_sig):
                used.add(i)
                if qa.token != qb.token:
                    b.tokens = [qa.token if t == qb.token else t for t in b.tokens]
                if qa.raw.lower().replace(" ", "") != qb.raw.lower().replace(" ", ""):
                    pairs.append((qa.raw, qb.raw))
                break
    return pairs


def compare_sentences(a: str, b: str, aliases: dict[str, str] | None = None,
                      vocab_a: set[str] | None = None, vocab_b: set[str] | None = None,
                      round_sig: int = ROUND_SIG_FIGS, max_swap_words: int = MAX_SWAP_WORDS,
                      max_swap_share: float = MAX_SWAP_SHARE) -> Verdict:
    """Classify one aligned sentence pair. vocab_a / vocab_b: token stems of the whole plans,
    used to spot swaps between two terms that both plans use (a real change, not a restyle)."""
    ca, cb = canon(a, aliases), canon(b, aliases)
    restated = _unify_qtys(ca, cb, round_sig)
    if a.split() == b.split():
        return Verdict("identical")
    if ca.tokens == cb.tokens:
        if ca.participants != cb.participants and set(ca.participants) == set(cb.participants):
            return Verdict("changed", changes=["the named parties appear in a different order"])
        surface_same = re.sub(r"[\W_]+", " ", a.lower()).split() == re.sub(r"[\W_]+", " ", b.lower()).split()
        return Verdict("identical" if surface_same and not restated else "restated", restated=restated)
    sm = difflib.SequenceMatcher(a=ca.tokens, b=cb.tokens, autojunk=False)
    swaps: list[tuple[str, str]] = []
    changes: list[str] = []
    dels: Counter = Counter()
    ins: Counter = Counter()
    del_raw: dict[str, str] = {}
    ins_raw: dict[str, str] = {}
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        ta, tb = ca.tokens[i1:i2], cb.tokens[j1:j2]
        if op == "replace" and len(ta) <= max_swap_words and len(tb) <= max_swap_words and not any(
                t.startswith("⟨") or t in _PROTECTED_WORDS for t in ta) and not any(
                t.startswith("⟨") or t in _PROTECTED_WORDS for t in tb) and not _opposite(ta, tb):
            swaps.append((" ".join(ca.raw_tokens[i1:i2]), " ".join(cb.raw_tokens[j1:j2])))
            continue
        if op == "replace" and _opposite(ta, tb):
            changes.append(f"\"{' '.join(ca.raw_tokens[i1:i2])}\" became \"{' '.join(cb.raw_tokens[j1:j2])}\" (opposite meaning)")
            continue
        for k, t in enumerate(ta):
            dels[t] += 1
            del_raw.setdefault(t, _name(t, ca.raw_tokens[i1 + k]))
        for k, t in enumerate(tb):
            ins[t] += 1
            ins_raw.setdefault(t, _name(t, cb.raw_tokens[j1 + k]))
    # a different named role or entity is a change even when the words around it are the same
    gone = [p for p in dict.fromkeys(ca.participants) if p not in cb.participants]
    came = [p for p in dict.fromkeys(cb.participants) if p not in ca.participants]
    # "CRO" and "Chief Risk Officer" are one role: drop pairs where one is the other's initials
    for g in list(gone):
        for c in list(came):
            short, full = (g, c) if len(g.split()) == 1 else (c, g)
            if len(short.split()) == 1 and short.replace(".", "").lower() == _initials(full.split()) and len(short) >= 2:
                gone.remove(g)
                came.remove(c)
                break
    if gone and came:
        changes.append(f"{', '.join(gone)} became {', '.join(came)}")
    # a word removed in one place and added in another moved; it is not a change by itself
    moved = dels & ins
    dels, ins = dels - moved, ins - moved
    if vocab_a is not None and vocab_b is not None:
        dels = Counter({t: n for t, n in dels.items() if not _ocr_variant(del_raw[t], a, b, vocab_b)})
        ins = Counter({t: n for t, n in ins.items() if not _ocr_variant(ins_raw[t], b, a, vocab_a)})
    if moved and ca.participants != cb.participants and set(ca.participants) == set(cb.participants):
        changes.append("the named parties appear in a different order")
    if _roles_reversed(ca, cb, a, b, moved):
        changes.append("who does what to whom is reversed")
    # a swap of two domain terms, or of two words both plans use elsewhere, is a change; so is a swap
    # of names (Polish -> Czech, Bank AG -> Bank Holdings Ltd), unless one spells out the other
    real_swaps = []
    for wa, wb in swaps:
        if _names_differ(wa, wb, a, b):
            changes.append(f"\"{wa}\" became \"{wb}\"")
            continue
        sa = [stem(w.lower()) for w in wa.split()]
        sb = [stem(w.lower()) for w in wb.split()]
        dom = [w for w in sa if _is_domain(w)] and [w for w in sb if _is_domain(w)] and set(sa) != set(sb)
        both = bool(vocab_a and vocab_b and any(w in vocab_b for w in sa) and any(w in vocab_a for w in sb))
        if dom or both:
            changes.append(f"\"{wa}\" became \"{wb}\"")
        else:
            real_swaps.append((wa, wb))
    swaps = real_swaps
    old_q = [q.raw for q in ca.qtys if q.token in dels and q.is_figure]
    new_q = [q.raw for q in cb.qtys if q.token in ins and q.is_figure]
    counts = [q for q in ca.qtys if q.token in dels and not q.is_figure] + [q for q in cb.qtys if q.token in ins and not q.is_figure]
    for t in sorted(set(dels) | set(ins)):
        if t.startswith("⟨q:"):
            continue
        if t in dels and t not in ins:
            changes.append(_describe(t, del_raw[t], "removed"))
        elif t in ins and t not in dels:
            changes.append(_describe(t, ins_raw[t], "added"))
    if old_q or new_q:
        changes.insert(0, f"figures {', '.join(old_q) or 'none'} -> {', '.join(new_q) or 'none'}")
    if counts:
        changes.append("counts " + ", ".join(q.raw for q in counts) + " differ")
    n_short = max(1, min(len(ca.tokens), len(cb.tokens)))
    swapped = sum(len(wa.split()) for wa, _ in swaps)
    if not changes and swapped / n_short > max_swap_share:
        changes.append(f"{swapped} of {n_short} words replaced")
    if changes:
        return Verdict("changed", swaps=swaps, restated=restated, changes=_dedupe(changes),
                       old_figures=old_q, new_figures=new_q)
    return Verdict("reworded" if swaps or moved else "restated", swaps=swaps, restated=restated)


# legal forms written out or abbreviated (general corporate-law usage, not from any plan)
_LEGAL_FORMS = {"ag": "aktiengesellschaft", "plc": "public limited company", "ltd": "limited", "inc": "incorporated",
                "corp": "corporation", "co": "company", "llc": "limited liability company", "sa": "société anonyme",
                "nv": "naamloze vennootschap", "bv": "besloten vennootschap", "gmbh": "gesellschaft mit beschränkter haftung",
                "se": "societas europaea", "spa": "società per azioni", "na": "national association"}


def _initials(words: list[str]) -> str:
    return "".join(w[0] for w in words if w and w[0].isalpha() and w.lower() not in ("of", "and", "the", "for")).lower()


def _names_differ(wa: str, wb: str, a: str, b: str) -> bool:
    """A swap whose words include a name (capitalised, not first in the sentence) on either side, where
    neither side is the abbreviation or legal form of the other."""
    def names(span: str, sent: str) -> list[str]:
        out = []
        for w in span.split():
            i = sent.find(w)
            if w[:1].isupper() and not (i >= 0 and _sentence_start(sent, i)):
                out.append(w)
        return out

    na, nb = names(wa, a), names(wb, b)
    if not (na or nb):
        return False
    xa, xb = [w.strip(".,") for w in wa.split()], [w.strip(".,") for w in wb.split()]
    ja, jb = " ".join(xa).lower(), " ".join(xb).lower()
    for short, long in ((ja, jb), (jb, ja)):
        if short.replace(".", "") in _LEGAL_FORMS and _LEGAL_FORMS[short.replace(".", "")] == long:
            return False
    for short, long_words in ((xa, xb), (xb, xa)):
        if len(short) == 1 and short[0].isupper() and 2 <= len(short[0]) <= 6 and short[0].lower() == _initials(long_words):
            return False
    return True


# characters that scanners commonly confuse (a general OCR fact, not a list from these plans)
_OCR_CONFUSABLE = [set("il1|!"), set("o0"), set("s5"), set("b6"), set("g9"), set("z2"), set("ec"), set("uv"), set("hn")]


def _one_edit(x: str, y: str) -> bool:
    """One scanner-style slip: a confusable character swapped, or "rn" read for "m"."""
    if x == y:
        return False
    if len(x) == len(y):
        diff = [(c, d) for c, d in zip(x, y) if c != d]
        return len(diff) == 1 and any(diff[0][0] in g and diff[0][1] in g for g in _OCR_CONFUSABLE)
    return x.replace("rn", "m") == y.replace("rn", "m")


def _ocr_variant(raw: str, own: str, other: str, other_vocab: set[str]) -> bool:
    """A scanning slip ("lnto" for "into"): one character away from a word that the other sentence
    has and this one lacks, and not a word the other plan uses anywhere. Only confusable characters
    count (l/i/1, o/0, rn/m, ...), so "rate" -> "date" is still a change."""
    w = raw.lower()
    if len(w) < 4 or not w.isalpha() or stem(w) in other_vocab:
        return False
    own_words = set(re.findall(r"[a-z]+", own.lower()))
    return any(_one_edit(w, o) for o in set(re.findall(r"[a-z]+", other.lower())) - own_words)


_PASSIVE = re.compile(r"\b(?:is|are|was|were|be|been|being)\s+(?:\w+ly\s+)?\w+(?:ed|en|ne|wn)\b[^.;]*?\bby\b", re.I)


def _roles_reversed(ca: Canon, cb: Canon, a: str, b: str, moved: Counter) -> bool:
    """Two content words that both moved and now come in the opposite order ("the CRO reports to
    the board" -> "the board reports to the CRO"). A passive rewrite ("the board approves the plan"
    -> "the plan is approved by the board") also reorders them, so it is let through when the
    sentence is in the passive voice ("is ...ed by")."""
    if any(_PASSIVE.search(t) for t in (a, b)):
        return False
    ca_n, cb_n = Counter(ca.tokens), Counter(cb.tokens)
    once = [t for t in ca.tokens if ca_n[t] == 1 and cb_n[t] == 1 and not t.startswith("⟨")
            and t not in _PROTECTED_WORDS]
    pa = {t: ca.tokens.index(t) for t in once}
    pb = {t: cb.tokens.index(t) for t in once}
    for i, x in enumerate(once):
        for y in once[i + 1:]:
            if (pa[x] < pa[y]) == (pb[x] < pb[y]):
                continue
            # x and y traded places around a word that stayed between them (usually the verb)
            lo_a, hi_a = sorted((pa[x], pa[y]))
            lo_b, hi_b = sorted((pb[x], pb[y]))
            if any(lo_a < pa[z] < hi_a and lo_b < pb[z] < hi_b for z in once if z not in (x, y)):
                return True
    return False


def _describe(tok: str, raw: str, how: str) -> str:
    if tok == "⟨not⟩":
        return "negation " + how
    if tok in ("⟨must⟩", "⟨should⟩", "⟨may⟩", "⟨will⟩", "⟨would⟩"):
        return f"\"{raw}\" {how} (obligation or tense)"
    if tok in ("⟨le⟩", "⟨ge⟩", "⟨approx⟩", "⟨gt⟩", "⟨lt⟩"):
        return f"bound \"{raw}\" {how}"
    if tok.startswith("⟨freq:"):
        return f"frequency \"{raw}\" {how}"
    if tok.startswith("⟨date:"):
        return f"date {raw} {how}"
    return f"\"{raw}\" {how}"


def _dedupe(xs: list[str]) -> list[str]:
    seen, out = set(), []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def plan_vocab(texts: list[str], aliases: dict[str, str] | None = None) -> set[str]:
    out: set[str] = set()
    for t in texts:
        out.update(tok for tok in canon(t, aliases).tokens if not tok.startswith("⟨"))
    return out
