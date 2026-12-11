"""Text helpers for redlining: normalisation, tokenising, enumerator markers.

Everything here is pure string work so it can be ported as-is.
"""

from __future__ import annotations

import re
import unicodedata

# --------------------------------------------------------------------------- normalisation

_QUOTES = str.maketrans(
    {
        "‘": "'", "’": "'", "‚": "'", "‛": "'",
        "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
        "–": "-", "—": "-", "−": "-", "­": "",
        " ": " ", " ": " ", " ": " ",
    }
)
_WS = re.compile(r"\s+")


def clean(text: str) -> str:
    """Unicode-normalise quotes, dashes and spaces; collapse whitespace. Keeps case."""
    text = unicodedata.normalize("NFKC", text or "").translate(_QUOTES)
    return _WS.sub(" ", text).strip()


_PUNCT_SPACE = re.compile(r"\s*([,.;:!?)\]])")
_OPEN_SPACE = re.compile(r"([(\[])\s*")


_INWORD_HYPHEN = re.compile(r"(?<=[a-z])-(?=[a-z])")


def norm_key(text: str) -> str:
    """Comparison key: cleaned, lower-cased, spacing around punctuation unified,
    hyphens inside words dropped ("self-testing" == "selftesting", a common PDF artefact)."""
    t = _INWORD_HYPHEN.sub("", clean(text).lower())
    t = _PUNCT_SPACE.sub(r"\1", t)
    t = _OPEN_SPACE.sub(r"\1", t)
    return t


_WORD = re.compile(r"[a-z0-9]+(?:[.,'][a-z0-9]+)*")


def words(text: str) -> list[str]:
    """Lower-case word tokens, keeping numbers such as 1,000.50 and 23.152 whole."""
    return _WORD.findall(_INWORD_HYPHEN.sub("", clean(text).lower()))


# Tokens for the inline diff: words, numbers (with separators), whitespace, single punctuation.
_DIFF_TOKEN = re.compile(r"\s+|[$€£%]?\d[\d,.]*\d%?|[$€£]?\d%?|\w+(?:['’]\w+)*|[^\w\s]")


def diff_tokens(text: str) -> list[str]:
    return _DIFF_TOKEN.findall(text)


# --------------------------------------------------------------------------- markers

_ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}


def roman_value(s: str) -> int | None:
    s = s.lower()
    if not s or any(c not in _ROMAN for c in s):
        return None
    total, prev = 0, 0
    for c in reversed(s):
        v = _ROMAN[c]
        total = total - v if v < prev else total + v
        prev = max(prev, v)
    # reject non-canonical forms such as "iiii" or "vx"
    return total if to_roman(total) == s else None


def to_roman(n: int) -> str:
    out = []
    for v, sym in ((100, "c"), (90, "xc"), (50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        while n >= v:
            out.append(sym)
            n -= v
    return "".join(out)


def alpha_value(s: str) -> int | None:
    """a=1 .. z=26, aa=27 .. (CFR style doubles)."""
    if not s.isalpha():
        return None
    s = s.lower()
    if len(s) == 1:
        return ord(s) - 96
    if len(set(s)) == 1:
        return (len(s) - 1) * 26 + ord(s[0]) - 96
    return None


# A leading enumerator: "(a)", "(12)", "(iv)", "(A)", "1.", "iv.", "A.", "12)" and
# section / article headings handled in structure.py.
_MARKER = re.compile(
    r"^\s*(?:"
    r"\((?P<paren>[a-z]{1,3}|[A-Z]{1,3}|\d{1,3}[a-z]?|[ivxlc]{1,7}|[IVXLC]{1,7})\)"
    r"|(?P<dot>\d{1,3}|[a-z]|[A-Z]|[ivxlc]{1,7}|[IVXLC]{1,7})[.)](?=\s)"
    r")\s*"
)


def leading_markers(text: str, max_markers: int = 4) -> tuple[list[tuple[str, str]], str]:
    """Split leading enumerators off a clause.

    Returns ([(style, token), ...], rest) where style is "paren" or "dot".
    "(b)(3)(i) Text" -> ([("paren","b"),("paren","3"),("paren","i")], "Text").
    """
    found: list[tuple[str, str]] = []
    rest = text
    while len(found) < max_markers:
        m = _MARKER.match(rest)
        if not m:
            break
        if m.group("paren") is not None:
            found.append(("paren", m.group("paren")))
        else:
            # "1." only counts as a marker at the very start (avoid "U.S. 5.")
            if found:
                break
            found.append(("dot", m.group("dot")))
        rest = rest[m.end():]
    return found, rest


def marker_kinds(style: str, tok: str) -> list[tuple[str, int]]:
    """Possible (kind, value) readings of a marker token, most likely first.

    kind is one of: arabic, lower, upper, roman, ROMAN, each suffixed with the style so
    "(1)" and "1." are different levels.
    """
    out: list[tuple[str, int]] = []
    if tok.isdigit():
        out.append((f"arabic{style}", int(tok)))
        return out
    if re.fullmatch(r"\d+[a-z]", tok):  # inserted paragraph such as (12a)
        out.append((f"arabic{style}", int(tok[:-1])))
        return out
    if tok.islower():
        r = roman_value(tok)
        a = alpha_value(tok)
        if r is not None and a is not None:
            # "i", "v", "x", "c", "l": ambiguous; caller decides by context
            out.append((f"roman{style}", r))
            out.append((f"lower{style}", a))
        elif r is not None:
            out.append((f"roman{style}", r))
        elif a is not None:
            out.append((f"lower{style}", a))
        return out
    if tok.isupper():
        r = roman_value(tok.lower())
        a = alpha_value(tok)
        if r is not None and a is not None:
            out.append((f"ROMAN{style}", r))
            out.append((f"upper{style}", a))
        elif r is not None:
            out.append((f"ROMAN{style}", r))
        elif a is not None:
            out.append((f"upper{style}", a))
    return out
