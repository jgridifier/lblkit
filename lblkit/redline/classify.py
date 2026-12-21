"""Materiality rules: what kind of change is this, and how much does it matter.

All rules are transparent regex / lexicon checks over the inline token diff, so every
flag can be traced to the words that triggered it (see `evidence["triggers"]`).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from ._kernels import _kernel_token_opcodes
from .text import clean, diff_tokens, words

# --------------------------------------------------------------------------- deontic lexicon

# Order matters: earlier patterns mask their span so "shall not" is not also read as "shall".
_DEONTIC_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("structural", re.compile(r"\b(?:shall|will)\s+(?:mean|have\s+the\s+meaning|enter\s+into\s+force|be\s+deemed|take\s+effect)\b"
                              r"|\b(?:shall|will)\s+apply(?=\s+(?:to|only|in|with|for|where|when|if|unless|as|on|from)\b|\s*[,.;:)]|\s*$)"
                              r"|\bmeans\b|\b(?:is|are)\s+deemed\b", re.I)),
    ("exemption", re.compile(r"\b(?:is|are)\s+not\s+(?:required|obliged|obligated)\s+to\b|\bneed\s+not\b|\bshall\s+not\s+be\s+required\s+to\b|\bis\s+exempt(?:ed)?\s+from\b|\bare\s+exempt(?:ed)?\s+from\b", re.I)),
    ("prohibition", re.compile(r"\b(?:shall|must|may|will)\s+(?:not|never)\b|\b(?:is|are|shall\s+be)\s+(?:prohibited|forbidden|not\s+permitted|not\s+allowed)\b|\bno\s+(?:\w+\s+){1,3}(?:shall|may)\b|\bprohibit(?:s|ed)?\b", re.I)),
    ("obligation", re.compile(r"\b(?:shall|must)\b|\b(?:is|are)\s+(?:required|obliged|obligated)\s+to\b|\b(?:has|have)\s+to\b|\brequires?\b", re.I)),
    ("permission", re.compile(r"\bmay\b|\b(?:is|are)\s+(?:permitted|allowed|authori[sz]ed|entitled)\s+to\b|\bcan\b", re.I)),
    ("recommendation", re.compile(r"\bshould\b|\bis\s+encouraged\s+to\b|\bare\s+encouraged\s+to\b", re.I)),
]
BINDING = {"obligation", "prohibition"}
NON_BINDING = {"permission", "exemption", "recommendation"}


def deontic_spans(text: str, structural: bool = False) -> list[tuple[int, int, str]]:
    """(start, end, class) for every modal expression, non-overlapping. Definitional and
    applicability phrasing ("shall mean", "shall apply to", "shall be deemed") is masked so it
    does not count as an obligation; ``structural=True`` returns it as class "structural"."""
    taken = [False] * (len(text) + 1)
    out = []
    for cls, rx in _DEONTIC_PATTERNS:
        for m in rx.finditer(text):
            if any(taken[m.start():m.end()]):
                continue
            for k in range(m.start(), m.end()):
                taken[k] = True
            if cls != "structural" or structural:
                out.append((m.start(), m.end(), cls))
    return sorted(out)


def deontic_profile(text: str) -> dict[str, int]:
    prof: dict[str, int] = {}
    for _, _, c in deontic_spans(text):
        prof[c] = prof.get(c, 0) + 1
    return prof


def is_binding(text: str) -> bool:
    return any(c in BINDING for _, _, c in deontic_spans(text))


# --------------------------------------------------------------------------- numbers, dates, refs

_MONTHS = r"(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sept?\.?|Oct\.?|Nov\.?|Dec\.?)"
DATE_RX = re.compile(
    rf"\b{_MONTHS}\s+\d{{1,2}},?\s+\d{{4}}\b|\b\d{{1,2}}\s+{_MONTHS}\s+\d{{4}}\b|\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b\d{{1,2}}/\d{{1,2}}/\d{{2,4}}\b|\b{_MONTHS}\s+\d{{4}}\b",
)
_NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty-five": 45,
    "fifty": 50, "sixty": 60, "ninety": 90, "hundred": 100, "thousand": 1000, "million": 1_000_000, "billion": 1_000_000_000,
}
NUM_RX = re.compile(
    r"(?<![\w.])[$€£]?\s?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|(?<![\w.])[$€£]?\s?\d+(?:\.\d+)?%?|\b(?:"
    + "|".join(sorted(_NUM_WORDS, key=len, reverse=True))
    + r")\b",
    re.I,
)
_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
UNIT_RX = re.compile(
    r"^\s*(percent|per\s*cent|%|basis\s+points|bps|business\s+days|calendar\s+days|days|months|years|weeks|hours|dollars|euros?|EUR|USD|million|billion|thousand)\b",
    re.I,
)
COMPARATIVE_RX = re.compile(
    r"\b(?:at\s+least|not\s+less\s+than|no\s+less\s+than|more\s+than|greater\s+than|in\s+excess\s+of|exceed(?:s|ing)?|over|"
    r"below|under|less\s+than|fewer\s+than|not\s+more\s+than|no\s+more\s+than|up\s+to|at\s+most|maximum|minimum|threshold|"
    r"limit|cap|within|equal\s+to\s+or\s+(?:greater|less)\s+than|or\s+more|or\s+less|ceiling|floor)\b",
    re.I,
)
XREF_RX = re.compile(
    r"§+\s*\d+[A-Za-z]?\.\d+[a-z]?(?:\([0-9a-zA-Z]+\))*|\b\d+\s+U\.S\.C\.\s+\d+\w*|\b\d+\s+CFR\s+(?:part\s+)?\d+(?:\.\d+)?|"
    r"\b(?:paragraphs?|sections?|articles?|annex(?:es)?|appendix|appendices|points?|subparagraphs?|parts?|subparts?|"
    r"chapters?|titles?)\s+(?:\(?[0-9a-zA-Z]{1,6}\)?)(?:\([0-9a-zA-Z]{1,6}\))*|"
    r"\bRegulation\s+\((?:EU|EC|EEC)\)\s+(?:No\s+)?\d+/\d+|\bDirective\s+\d+/\d+/(?:EU|EC|EEC)",
    re.I,
)
DEF_RX = re.compile(r"\bmeans\b|\bshall\s+mean\b|\bthe\s+terms?\b|\bis\s+defined\s+as\b|\brefers\s+to\b|\bhas\s+the\s+meaning\b", re.I)
TERM_RX = re.compile(r'"([^"]{2,60})"')
# unquoted definitions: "Holding company means ..." at the start of a clause body
LEAD_TERM_RX = re.compile(r"^\s*(?:\(?[a-zA-Z0-9]{1,4}[.)]\s*)*([A-Z][\w'’-]*(?:\s+[\w'’-]+){0,5}?)\s+(?:means|shall\s+mean|is\s+defined\s+as|has\s+the\s+meaning)\b")


_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
             "ninth": 9, "tenth": 10, "fifteenth": 15, "twentieth": 20, "thirtieth": 30, "next": 1}
# a deadline counted as "the Nth (business) day after/of ...", or "the (business) day after ..." (that is, N = 1).
# Cardinal periods ("within two business days") are numbers already; these carry no digit, so a change from
# "the business day after execution" to "the third business day after execution" was only "inserted 'third'".
PERIOD_RX = re.compile(
    r"\bthe\s+(?:(?P<ord>" + "|".join(_ORDINALS) + r"|\d{1,3}(?:st|nd|rd|th))\s+)?"
    r"(?P<kind>business\s+|calendar\s+|trading\s+|banking\s+)?(?P<unit>day|week|month|quarter|year)\b"
    r"(?=\s+(?:after|following|of|before|preceding|prior\s+to|from|on\s+which|that))",
    re.I,
)


def find_periods(text: str) -> list[dict]:
    """Ordinal deadlines: "the third business day after" -> {"n": 3, "unit": "business day"}."""
    out = []
    for m in PERIOD_RX.finditer(text):
        o = (m.group("ord") or "").lower()
        n = _ORDINALS.get(o) if o in _ORDINALS else (int(re.sub(r"\D", "", o)) if o else 1)
        if m.group("unit").lower() in ("week", "month", "quarter", "year") and not o:
            continue  # "the month of ..." names a period, not a count
        unit = ((m.group("kind") or "").strip().lower() + " " + m.group("unit").lower()).strip()
        out.append({"n": n, "unit": unit, "raw": m.group(0)})
    return out


def defined_terms(text: str) -> list[str]:
    """Terms a clause defines: quoted terms next to a definition verb, or a leading term."""
    if not DEF_RX.search(text):
        return []
    q = TERM_RX.findall(text)
    if q:
        return q
    m = LEAD_TERM_RX.match(text)
    return [m.group(1)] if m else []

NARROW = ["except", "unless", "other than", "excluding", "exclude", "excluded", "exempt", "exemption", "does not apply",
          "do not apply", "shall not apply", "only", "solely", "notwithstanding", "provided that", "provided, however",
          "if", "where", "to the extent", "subject to", "limited to", "but not"]
BROAD = ["including", "includes", "include", "any", "all", "each", "every", "also", "regardless", "whether or not",
         "or", "and/or", "without limitation"]


def parse_number(s: str) -> float | None:
    t = s.strip().lower().replace("$", "").replace("€", "").replace("£", "").replace("%", "").replace(",", "").strip()
    if t in _NUM_WORDS:
        return float(_NUM_WORDS[t])
    try:
        return float(t)
    except ValueError:
        return None


def find_numbers(text: str) -> list[dict]:
    """Numbers outside dates, with unit and whether a comparative sits just before."""
    masked = DATE_RX.sub(lambda m: " " * len(m.group(0)), text)
    masked = XREF_RX.sub(lambda m: " " * len(m.group(0)), masked)
    out = []
    consumed = -1  # end of the last number's unit ("$50 billion": "billion" is not a second number)
    for m in NUM_RX.finditer(masked):
        if m.start() < consumed:
            continue
        raw = m.group(0).strip()
        val = parse_number(raw)
        if val is None:
            continue
        after = masked[m.end(): m.end() + 30]
        um = UNIT_RX.match(after)
        unit = um.group(1).lower() if um else ("%" if raw.endswith("%") else ("$" if raw.startswith("$") else ("€" if raw.startswith("€") else "")))
        consumed = m.end() + (len(um.group(0)) if um else 0)
        if um and um.group(1).lower() in _SCALE:
            val *= _SCALE[um.group(1).lower()]
        before = masked[max(0, m.start() - 45): m.start()]
        comp = COMPARATIVE_RX.search(before) or COMPARATIVE_RX.match(after[len(um.group(0)) if um else 0:].lstrip() or "")
        out.append({"raw": raw, "value": val, "unit": unit, "comparative": bool(comp), "start": m.start(), "end": m.end()})
    return out


# --------------------------------------------------------------------------- change model

SCORES = {
    "deontic_shift": 0.92,
    "negation_change": 0.90,
    "obligation_removed": 0.88,
    "obligation_added": 0.85,
    "threshold_changed": 0.85,
    "date_changed": 0.75,
    "number_changed": 0.72,
    "condition_changed": 0.80,
    "party_changed": 0.80,
    "scope_changed": 0.68,
    "definition_changed": 0.65,
    "definition_added": 0.60,
    "definition_removed": 0.62,
    "clause_deleted": 0.55,
    "clause_added": 0.50,
    "cross_reference_changed": 0.45,
    "text_modified": 0.30,  # + up to 0.4 by size
    "heading_changed": 0.25,
    "clause_moved": 0.20,
    "content_split": 0.18,
    "content_merged": 0.18,
    "renumbered": 0.10,
    "editorial": 0.05,
    "resegmented": 0.03,
}

KINDS = set(SCORES)


@dataclass
class Segment:
    tag: str  # replace | delete | insert
    old: str
    new: str


@dataclass
class ChangeFacts:
    categories: list[str] = field(default_factory=list)
    triggers: dict[str, list] = field(default_factory=dict)
    score: float = 0.0
    rule_conf: float = 1.0
    changed_fraction: float = 0.0
    segments: list[Segment] = field(default_factory=list)
    summary: str = ""

    def add(self, cat: str, trig=None) -> None:
        if cat not in self.categories:
            self.categories.append(cat)
        if trig is not None:
            self.triggers.setdefault(cat, []).append(trig)


def inline_diff(old: str, new: str) -> tuple[list[tuple[str, str]], list[Segment], float]:
    """Token-level diff. Returns (ops, segments, changed_fraction).

    ops is a list of (tag, text) with tag in equal/delete/insert, ready to render.
    """
    a, b = diff_tokens(old), diff_tokens(new)
    ops: list[tuple[str, str]] = []
    segs: list[Segment] = []
    changed = 0
    for tag, i1, i2, j1, j2 in _kernel_token_opcodes(a, b):
        if tag == "equal":
            ops.append(("equal", "".join(a[i1:i2])))
            continue
        o, n = "".join(a[i1:i2]), "".join(b[j1:j2])
        changed += sum(1 for t in a[i1:i2] if not t.isspace()) + sum(1 for t in b[j1:j2] if not t.isspace())
        if o:
            ops.append(("delete", o))
        if n:
            ops.append(("insert", n))
        if o.strip() or n.strip():
            segs.append(Segment(tag, o, n))
    total = sum(1 for t in a if not t.isspace()) + sum(1 for t in b if not t.isspace())
    # merge whitespace-only equal runs between edits so "a b c" -> "x y z" reads as one edit
    merged: list[tuple[str, str]] = []
    for tag, txt in ops:
        if merged and tag == merged[-1][0]:
            merged[-1] = (tag, merged[-1][1] + txt)
        else:
            merged.append((tag, txt))
    return merged, segs, (changed / total if total else 0.0)


def _contains_phrase(text: str, phrases: list[str]) -> list[str]:
    t = " " + re.sub(r"[^a-z/ ]+", " ", text.lower()) + " "
    return [p for p in phrases if f" {p} " in t]


def _short(s: str, n: int = 80) -> str:
    s = clean(s)
    return s if len(s) <= n else s[: n - 1] + "…"


# Meaning changes that carry no modal, number or scope word: the bound, the time order, the
# connective joining conditions, or who acts on whom. Each list pairs words by what they mean,
# so "at least" -> "at most" reads as a flipped bound, not as a rewording.
CONDITION_CLASSES = {
    "bound": {"min": ["at least", "not less than", "no less than", "minimum", "or more", "or greater", "no fewer than",
                      "not fewer than"],
              "max": ["at most", "not more than", "no more than", "maximum", "or less", "or fewer", "up to",
                      "not exceeding", "no greater than"]},
    # words that are also everyday prepositions ("from", "until", "where", "when") are left out: the
    # window around an edit catches them too often for their count to mean anything
    "time": {"before": ["before", "prior to", "no later than", "not later than", "earlier than", "preceding"],
             "after": ["after", "following", "no earlier than", "not earlier than", "later than", "subsequent to"]},
    "condition": {"if": ["if", "provided that", "only if", "in the event that"],
                  "unless": ["unless", "except where", "except when", "except if"]},
    # every case -> some cases. "any" is left out: "any of the following" is a list, not a quantifier
    "quantifier": {"all": ["all", "every", "each", "all of the", "in all cases", "in every case"],
                   "some": ["some", "certain", "most", "some of the", "in some cases", "in certain cases",
                            "where appropriate", "as appropriate"]},
    # a hard clock -> a soft one
    "urgency": {"without delay": ["immediately", "promptly", "without delay", "without undue delay", "forthwith",
                                  "timely", "at once"],
                "when practicable": ["as soon as practicable", "as soon as reasonably practicable",
                                     "within a reasonable period", "within a reasonable time", "when practicable",
                                     "in due course", "eventually", "eventual"]},
}


def _phrase_hits(text: str, group: dict[str, list[str]]) -> tuple[Counter, Counter]:
    """Counts by class, and by (class, phrase) so a finding can quote the text's own words."""
    t = " " + re.sub(r"[^a-z ]+", " ", text.lower()) + " "
    out: Counter = Counter()
    words: Counter = Counter()
    # longest phrase first across all classes, so "no earlier than" (after) is not read as
    # "earlier than" (before)
    for p, cls in sorted(((p, c) for c, ps in group.items() for p in ps), key=lambda x: len(x[0]), reverse=True):
        n = t.count(f" {p} ")
        if n:
            out[cls] += n
            words[(cls, p)] += n
            t = t.replace(f" {p} ", " | ")
    return out, words


def _phrase_classes(text: str, group: dict[str, list[str]]) -> Counter:
    return _phrase_hits(text, group)[0]


def condition_change(seg_old: str, seg_new: str) -> dict | None:
    """A flipped bound, time order, condition, quantifier (all -> some), urgency (promptly ->
    within a reasonable period) or connective between the text around the edits on
    each side (`ctx`, so "at least" -> "at most" is seen whole, not as "least" -> "most"), or None.
    `from` / `to` are the text's own words; `from_class` / `to_class` the meaning they stand for."""
    changes = []
    for name, group in CONDITION_CLASSES.items():
        (o, wo), (n, wn) = _phrase_hits(seg_old, group), _phrase_hits(seg_new, group)
        if o != n and (o or n):
            lost = sorted((o - n).elements())
            got = sorted((n - o).elements())
            if lost and got:  # one meaning replaced by its opposite, not just a phrase added
                gone = [p for (c, p) in (wo - wn).elements() if c == lost[0]] or [lost[0]]
                came = [p for (c, p) in (wn - wo).elements() if c == got[0]] or [got[0]]
                changes.append({"what": name, "from": gone[0], "to": came[0],
                                "from_class": lost[0], "to_class": got[0]})
    return {"changes": changes} if changes else None


def connective_change(segs: list) -> dict | None:
    """One edit that replaces "and" with "or" or the reverse: all conditions -> any of them. Only a
    direct swap counts; an "or" added at the end of a list item is the list growing, not a flip."""
    for sg in segs:
        o, n = sg.old.strip().lower().strip(",;"), sg.new.strip().lower().strip(",;")
        if {o, n} == {"and", "or"} or {o, n} == {"and", "and/or"} or {o, n} == {"or", "and/or"}:
            return {"changes": [{"what": "connective", "from": o, "to": n}]}
    return None


_PUNCT = {",", ";"}
_LIST_WORDS = {"and", "or", "nor", "the", "a", "an", "any", "its"} | _PUNCT


def party_change(old: str, new: str) -> dict | None:
    """Parties trade roles: who must do what to whom changed. Two shapes: the same words in a
    different order ("The bank shall notify the customer" -> "The customer shall notify the bank"),
    or two names swapping some of their slots ("Each covered swap entity ... the counterparty" ->
    "Each counterparty ... the covered swap entity"). A reordered list ("A, B and C" -> "C, A and
    B", "the A or the B" -> "the B or the A") is not a change of roles."""
    def toks(x: str) -> list[str]:  # possessives off: "the counterparty's accounts" names the same party
        return [re.sub(r"['’]s$", "", w.lower()) for w in re.findall(r"[A-Za-z][A-Za-z'’-]*|[,;]", x)]

    fo, fn = toks(old), toks(new)
    ao, an = [w for w in fo if w not in _PUNCT], [w for w in fn if w not in _PUNCT]
    if ao == an:
        return None
    if Counter(ao) != Counter(an):
        return _slot_swap(fo, fn)
    i = 0
    while i < min(len(fo), len(fn)) and fo[i] == fn[i]:
        i += 1
    j = 0
    while j < min(len(fo), len(fn)) - i and fo[-1 - j] == fn[-1 - j]:
        j += 1
    moved_old, moved_new = fo[i:len(fo) - j], fn[i:len(fn) - j]

    # two names swapped around a stretch that stays: A mid B -> B mid A. A list reorder only if the
    # stretch between them is just list words ("A, the B", "A or the B")
    L = len(moved_old)
    for la in range(1, L):
        for lb in range(1, L - la + 1):
            A, B, mid = moved_old[:la], moved_old[L - lb:], moved_old[la:L - lb]
            if A != B and moved_new == B + mid + A:
                if set(mid) <= _LIST_WORDS and set(mid) & {"and", "or", "nor", ",", ";"}:
                    return None
                names = [" ".join(w for w in x if w not in _PUNCT) for x in (A, B)]
                return {"moved": names, "old": " … ".join(names), "new": " … ".join(names[::-1])}

    def items(t: list[str]) -> Counter:
        out, cur = Counter(), []
        for w in t + ["and"]:
            if w in _LIST_WORDS:
                if cur:
                    out[tuple(cur)] += 1
                cur = []
            else:
                cur.append(w)
        return out

    if items(moved_old) == items(moved_new) and any(w in ("and", "or", "nor", ",", ";") for w in moved_old):
        return None
    moved_old, moved_new = [w for w in moved_old if w not in _PUNCT], [w for w in moved_new if w not in _PUNCT]
    words = [w for w in dict.fromkeys(moved_old) if len(w) > 3][:4]
    return {"moved": words, "old": " ".join(moved_old[:12]), "new": " ".join(moved_new[:12])}


def _slot_swap(fo: list[str], fn: list[str]) -> dict | None:
    """Two names trade places in some of their slots and nothing else changed: with both names
    blanked out the texts read the same (punctuation aside), but the names fill the blanks in a
    different order. Slots that only swap inside one list don't count."""
    to, tn = [w for w in fo if w not in _PUNCT], [w for w in fn if w not in _PUNCT]
    diff = {w for w in set(to) | set(tn) if to.count(w) != tn.count(w)}

    def runs(t: list[str]) -> set[tuple[str, ...]]:
        out, cur = set(), []
        for w in t + [""]:
            if w in diff:
                cur.append(w)
            elif cur:
                out.add(tuple(cur))
                cur = []
        return out

    names = runs(to) | runs(tn)

    def inside(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
        return a != b and any(b[i:i + len(a)] == a for i in range(len(b) - len(a) + 1))

    names = {n for n in names if not any(inside(n, m) for m in names)}  # "covered swap" of "covered swap entities"
    if len(names) != 2 or not all(any(len(w) > 3 for w in n) for n in names):
        return None
    by_len = sorted(names, key=len, reverse=True)

    def slots(t: list[str]) -> tuple[list[str], list[tuple[str, ...]], list[int]]:
        sk: list[str] = []
        seq: list[tuple[str, ...]] = []
        pos: list[int] = []
        k = 0
        while k < len(t):
            hit = next((n for n in by_len if tuple(t[k:k + len(n)]) == n), None)
            if hit:
                pos.append(len(sk))
                sk.append("\0")
                seq.append(hit)
                k += len(hit)
            else:
                sk.append(t[k])
                k += 1
        return sk, seq, pos

    sk_o, seq_o, pos = slots(fo)
    sk_n, seq_n, _ = slots(fn)
    if [w for w in sk_o if w not in _PUNCT] != [w for w in sk_n if w not in _PUNCT] or seq_o == seq_n \
            or any(seq_o.count(n) == 0 or seq_n.count(n) == 0 for n in names):
        return None
    changed = [k for k in range(len(seq_o)) if seq_o[k] != seq_n[k]]
    if len({seq_o[k] for k in changed}) < 2:  # one name renamed to the other is a substitution, not a swap
        return None

    def in_list(k: int) -> bool:  # slot k sits next to another changed slot, joined by list words only
        for m in (k - 1, k + 1):
            if 0 <= m < len(pos) and m in changed:
                between = sk_o[min(pos[k], pos[m]) + 1:max(pos[k], pos[m])]
                if set(between) <= _LIST_WORDS and set(between) & {"and", "or", "nor", ",", ";"}:
                    return True
        return False

    if all(in_list(k) for k in changed):
        return None
    a, b = (" ".join(n) for n in sorted(names))
    return {"moved": [a, b], "old": " / ".join(" ".join(x) for x in seq_o[:6]),
            "new": " / ".join(" ".join(x) for x in seq_n[:6])}


def classify_modified(old: str, new: str) -> ChangeFacts:
    f = ChangeFacts()
    ops, segs, frac = inline_diff(old, new)
    f.segments, f.changed_fraction = segs, frac

    if words(old) == words(new):
        f.add("editorial", "only punctuation, case or spacing changed")
        f.score = SCORES["editorial"]
        f.summary = "punctuation, case or spacing only"
        return f

    # ---- deontic
    po, pn = deontic_profile(old), deontic_profile(new)
    seg_old = " ".join(s.old for s in segs)
    seg_new = " ".join(s.new for s in segs)
    # judge modals in the context of the changed spans (a window around each edit)
    ctxs = _contexts_from_ops(ops, old, new)
    if ctxs is None:
        ctxs = (_context(old, [s.old for s in segs]), _context(new, [s.new for s in segs]))
    ctx_old, ctx_new = ctxs
    d_old = [c for _, _, c in deontic_spans(ctx_old, structural=True)]
    d_new = [c for _, _, c in deontic_spans(ctx_new, structural=True)]
    # multiset difference: "requires ... shall" to "requires ... may" still loses one obligation
    old_cls = set(Counter(d_old) - Counter(d_new))
    new_cls = set(Counter(d_new) - Counter(d_old))
    if old_cls and new_cls:
        pref = {"prohibition": 0, "obligation": 1, "exemption": 2, "permission": 3, "recommendation": 4, "structural": 5}
        o = min(old_cls, key=lambda c: pref.get(c, 9))
        n = min(new_cls, key=lambda c: pref.get(c, 9))
        direction = (
            "weakened" if (o in BINDING and n in NON_BINDING)
            else "strengthened" if (o in NON_BINDING and n in BINDING)
            else "reversed" if {o, n} == {"obligation", "prohibition"}
            else "changed"
        )
        f.add("deontic_shift", {"from": o, "to": n, "direction": direction})
        f.summary = f"{o} → {n} ({direction})"
    elif sum(po.get(c, 0) for c in BINDING) < sum(pn.get(c, 0) for c in BINDING) and (new_cls & BINDING):
        f.add("obligation_added", {"modal": sorted(new_cls & BINDING)})
    elif sum(po.get(c, 0) for c in BINDING) > sum(pn.get(c, 0) for c in BINDING) and (old_cls & BINDING):
        f.add("obligation_removed", {"modal": sorted(old_cls & BINDING)})

    # ---- negation
    neg_rx = re.compile(r"\b(?:not|no|never|neither|nor|without)\b", re.I)
    neg_del = [s for s in segs if neg_rx.search(s.old) and not neg_rx.search(s.new)]
    neg_ins = [s for s in segs if neg_rx.search(s.new) and not neg_rx.search(s.old)]
    if (neg_del or neg_ins) and "deontic_shift" not in f.categories:
        f.add("negation_change", {"removed": [_short(s.old, 40) for s in neg_del], "added": [_short(s.new, 40) for s in neg_ins]})

    # ---- dates
    do = DATE_RX.findall(old)
    dn = DATE_RX.findall(new)
    if sorted(do) != sorted(dn) and (DATE_RX.search(ctx_old) or DATE_RX.search(ctx_new)):
        gone = [d for d in do if d not in dn]
        came = [d for d in dn if d not in do]
        f.add("date_changed", {"old": gone, "new": came})

    # ---- ordinal deadlines ("the business day after" -> "the third business day after")
    po_, pn_ = find_periods(ctx_old), find_periods(ctx_new)
    if sorted((x["n"], x["unit"]) for x in po_) != sorted((x["n"], x["unit"]) for x in pn_) and "date_changed" not in f.categories:
        gone = [x for x in po_ if (x["n"], x["unit"]) not in [(y["n"], y["unit"]) for y in pn_]]
        came = [x for x in pn_ if (x["n"], x["unit"]) not in [(y["n"], y["unit"]) for y in po_]]
        trig = {"old": [x["raw"] for x in gone], "new": [x["raw"] for x in came]}
        if len(gone) == 1 and len(came) == 1 and gone[0]["unit"] == came[0]["unit"]:
            trig["direction"] = "later" if came[0]["n"] > gone[0]["n"] else "earlier"
        f.add("date_changed", trig)

    # ---- numbers (compare the multisets in the changed context)
    no_ = find_numbers(ctx_old)
    nn_ = find_numbers(ctx_new)
    vo = sorted((x["value"], x["unit"]) for x in no_)
    vn = sorted((x["value"], x["unit"]) for x in nn_)
    if vo != vn and (no_ or nn_):
        gone = [x for x in no_ if (x["value"], x["unit"]) not in vn]
        came = [x for x in nn_ if (x["value"], x["unit"]) not in vo]
        if gone or came:
            comp = any(x["comparative"] for x in gone + came)
            cat = "threshold_changed" if comp else "number_changed"
            trig = {"old": [x["raw"] + (" " + x["unit"] if x["unit"] and x["unit"] not in "%$€" else "") for x in gone],
                    "new": [x["raw"] + (" " + x["unit"] if x["unit"] and x["unit"] not in "%$€" else "") for x in came]}
            if len(gone) == 1 and len(came) == 1 and gone[0]["value"]:
                trig["ratio"] = round(came[0]["value"] / gone[0]["value"], 4)
                trig["direction"] = "up" if came[0]["value"] > gone[0]["value"] else "down"
            f.add(cat, trig)

    # ---- scope
    nar_in = _contains_phrase(seg_new, NARROW)
    nar_out = _contains_phrase(seg_old, NARROW)
    br_in = _contains_phrase(seg_new, BROAD)
    br_out = _contains_phrase(seg_old, BROAD)
    nar_in2 = [x for x in nar_in if x not in nar_out]
    nar_out2 = [x for x in nar_out if x not in nar_in]
    br_in2 = [x for x in br_in if x not in br_out]
    br_out2 = [x for x in br_out if x not in br_in]
    strong_br = [x for x in br_in2 + br_out2 if x not in ("or", "and/or", "all", "each")]
    if nar_in2 or nar_out2 or strong_br:
        direction = (
            "narrowed" if (nar_in2 or br_out2) and not (nar_out2 or br_in2)
            else "broadened" if (nar_out2 or br_in2) and not (nar_in2 or br_out2)
            else "changed"
        )
        f.add("scope_changed", {"direction": direction, "added": nar_in2 + br_in2, "removed": nar_out2 + br_out2})

    # ---- conditions: bound, time order, if/unless, and/or
    cond = condition_change(ctx_old, ctx_new) or connective_change(segs)
    if cond and not ({"deontic_shift", "negation_change"} & set(f.categories)):
        f.add("condition_changed", cond)

    # ---- parties: same words, different roles
    party = party_change(old, new)
    if party:
        f.add("party_changed", party)

    # ---- cross references
    xo = set(m.group(0) for m in XREF_RX.finditer(seg_old))
    xn = set(m.group(0) for m in XREF_RX.finditer(seg_new))
    if xo != xn and (xo or xn):
        f.add("cross_reference_changed", {"old": sorted(xo), "new": sorted(xn)})

    # ---- definitions
    if DEF_RX.search(old) or DEF_RX.search(new):
        terms = defined_terms(new) or defined_terms(old)
        if terms:  # "the terms of the agreement" or "refers to" alone is not a definition
            f.add("definition_changed", {"term": terms[0]})

    f.add("text_modified")
    f.score = max(_score(c, frac) for c in f.categories)
    # rule confidence: strong lexical triggers vs. size-only
    primary = top_category(f.categories, frac)
    f.rule_conf = {"scope_changed": 0.6, "definition_changed": 0.75, "text_modified": 0.8, "negation_change": 0.75}.get(primary, 0.9)
    if not f.summary:
        f.summary = _describe(primary, f.triggers.get(primary, [None])[0], segs)
    return f


def _context(full: str, pieces: list[str], pad: int = 40) -> str:
    """Text around each changed piece, overlapping windows merged so nothing counts twice."""
    spans = []
    pos = 0
    for piece in pieces:
        if not piece.strip():
            continue
        k = full.find(piece, pos)
        if k < 0:
            k = full.find(piece)
        if k < 0:
            spans.append(None)
            continue
        spans.append((max(0, k - pad), min(len(full), k + len(piece) + pad)))
        pos = k + len(piece)
    merged: list[list[int]] = []
    for sp in sorted(x for x in spans if x):
        if merged and sp[0] <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], sp[1])
        else:
            merged.append(list(sp))
    out = [full[a:b] for a, b in merged]
    out += [p for p, sp in zip([p for p in pieces if p.strip()], spans) if sp is None]
    return " … ".join(out)


def _contexts_from_ops(ops, old: str, new: str, pad: int = 40) -> tuple[str, str] | None:
    """Windows around every edit, taken at the same place in both texts (a pure insertion
    still gets the old text around its insertion point). None if ops don't rebuild the texts."""
    po = pn = 0
    so: list[list[int]] = []
    sn: list[list[int]] = []
    for tag, txt in ops:
        if tag == "equal":
            po += len(txt)
            pn += len(txt)
            continue
        a0, b0 = po, pn
        if tag == "delete":
            po += len(txt)
        else:
            pn += len(txt)
        so.append([max(0, a0 - pad), min(len(old), po + pad)])
        sn.append([max(0, b0 - pad), min(len(new), pn + pad)])
    if po != len(old) or pn != len(new):
        return None

    def merge(spans, full):
        out: list[list[int]] = []
        for sp in spans:
            if out and sp[0] <= out[-1][1]:
                out[-1][1] = max(out[-1][1], sp[1])
            else:
                out.append(list(sp))
        return " … ".join(full[a:b] for a, b in out)

    return merge(so, old), merge(sn, new)


def _window(full: str, piece: str, pad: int = 40) -> str:
    """Text around the first occurrence of `piece` in `full` (context for modal checks)."""
    k = full.find(piece)
    if k < 0:
        return piece
    return full[max(0, k - pad): k + len(piece) + pad]


def _score(cat: str, frac: float) -> float:
    if cat == "text_modified":
        return min(0.7, SCORES[cat] + 0.4 * frac)
    return SCORES[cat]


def top_category(cats: list[str], frac: float = 0.0) -> str:
    return max(cats, key=lambda c: (_score(c, frac), -list(SCORES).index(c)))


def _describe(cat: str, trig, segs: list[Segment]) -> str:
    if cat in ("number_changed", "threshold_changed") and trig:
        return f"{', '.join(trig['old']) or '—'} → {', '.join(trig['new']) or '—'}"
    if cat == "date_changed" and trig:
        d = f" (deadline {trig['direction']})" if trig.get("direction") else ""
        return f"{', '.join(trig['old']) or '—'} → {', '.join(trig['new']) or '—'}{d}"
    if cat == "scope_changed" and trig:
        bits = []
        if trig["added"]:
            bits.append("added " + ", ".join(f'"{x}"' for x in trig["added"]))
        if trig["removed"]:
            bits.append("removed " + ", ".join(f'"{x}"' for x in trig["removed"]))
        return f"scope {trig['direction']}: " + "; ".join(bits)
    if cat == "cross_reference_changed" and trig:
        return f"reference {', '.join(trig['old']) or '—'} → {', '.join(trig['new']) or '—'}"
    if cat == "condition_changed" and trig:
        c = trig["changes"][0]
        return f'{c["what"]} changed: "{c["from"]}" → "{c["to"]}"'
    if cat == "party_changed" and trig:
        return f'parties swapped places: "{_short(trig["old"], 50)}" → "{_short(trig["new"], 50)}"' 
    if cat == "negation_change" and trig:
        return "negation " + ("added" if trig["added"] else "removed")
    if cat in ("obligation_added", "obligation_removed") and trig:
        return f"{cat.replace('_', ' ')}: {', '.join(trig['modal'])}"
    if cat == "definition_changed":
        return "definition reworded" + (f' ("{trig["term"]}")' if trig and trig.get("term") else "")
    if segs:
        s = segs[0]
        if s.old.strip() and s.new.strip():
            return f'"{_short(s.old, 50)}" → "{_short(s.new, 50)}"' + (f" (+{len(segs) - 1} more edits)" if len(segs) > 1 else "")
        if s.new.strip():
            return f'inserted "{_short(s.new, 70)}"' + (f" (+{len(segs) - 1} more edits)" if len(segs) > 1 else "")
        return f'deleted "{_short(s.old, 70)}"' + (f" (+{len(segs) - 1} more edits)" if len(segs) > 1 else "")
    return "text changed"


def classify_whole(text: str, added: bool) -> ChangeFacts:
    """A clause that exists on one side only."""
    f = ChangeFacts(changed_fraction=1.0)
    prof = deontic_profile(text)
    if any(prof.get(c) for c in BINDING):
        cat = "obligation_added" if added else "obligation_removed"
        f.add(cat, {"modal": sorted(c for c in prof if c in BINDING)})
    terms = defined_terms(text)
    if terms:
        f.add("definition_added" if added else "definition_removed", {"term": terms[0]})
    nums = [n["raw"] for n in find_numbers(text) if n["comparative"]]
    if nums:
        f.triggers["thresholds"] = nums
    f.add("clause_added" if added else "clause_deleted")
    f.score = max(SCORES[c] for c in f.categories)
    f.rule_conf = 0.95
    return f
