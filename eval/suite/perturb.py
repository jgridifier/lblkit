"""Known, seeded edits to clause text. Each function returns new text (or None when it cannot
apply), so a test case's truth is exact: we know what changed and whether meaning changed.

Two families:
  meaning-preserving   ocr_noise, wrap_lines, page_furniture, paraphrase, vocab_shift,
                       numbers_to_words (same value)
  meaning-changing     negate, modal_flip, threshold_change, narrow, broaden
Each meaning-changing edit has an "explicit" style (the words a regex looks for) and a
"hidden" style (the same change in other words), which is what the hard tiers use.
"""

from __future__ import annotations

import random
import re

# ----------------------------------------------------------------------------- surface noise

_OCR = [("l", "1"), ("O", "0"), ("rn", "m"), ("m", "rn"), ("e", "c"), ("i", "l"), ("S", "5"), ("cl", "d"), ("fi", "f")]


def ocr_noise(text: str, rng: random.Random, rate: float = 0.06) -> str:
    """Character confusions, words broken across lines with a hyphen, doubled spaces."""
    words = text.split(" ")
    out = []
    for w in words:
        r = rng.random()
        if r < rate and len(w) > 3:
            a, b = rng.choice(_OCR)
            if a in w:
                w = w.replace(a, b, 1)
        elif r < 2 * rate and len(w) > 8 and w.isalpha():
            cut = rng.randint(3, len(w) - 3)
            w = w[:cut] + "-\n" + w[cut:]
        elif r < 2.5 * rate:
            w = w + " "
        out.append(w)
    return " ".join(out)


def wrap_lines(text: str, width: int = 72) -> str:
    """Hard line breaks inside paragraphs, as text copied from a PDF has."""
    paras = re.split(r"\n\s*\n", text)
    out = []
    for p in paras:
        line, lines = "", []
        for w in p.split():
            if len(line) + len(w) + 1 > width and line:
                lines.append(line)
                line = w
            else:
                line = f"{line} {w}".strip()
        if line:
            lines.append(line)
        out.append("\n".join(lines))
    return "\n\n".join(out)


def page_furniture(text: str, rng: random.Random, every: int = 12, title: str = "OFFICIAL JOURNAL") -> str:
    """Running headers and page numbers between paragraphs, as a PDF extraction leaves."""
    paras = re.split(r"\n\s*\n", text)
    out, page = [], 1
    for i, p in enumerate(paras):
        out.append(p)
        if i and i % every == 0:
            page += 1
            out.append(f"{title}    Page {page} of {len(paras) // every + 2}")
    return "\n\n".join(out)


# ----------------------------------------------------------------------------- wording

# legal register rewrites that keep meaning (applied to whole words, case kept for 1st letter)
PARAPHRASE = [
    ("shall not", "must not"), ("shall", "must"), ("pursuant to", "under"), ("in accordance with", "in line with"),
    ("prior to", "before"), ("provided that", "as long as"), ("with respect to", "for"), ("in respect of", "for"),
    ("in the event that", "if"), ("in order to", "to"), ("notwithstanding", "despite"), ("subsequent to", "after"),
    ("on the basis of", "based on"), ("a sufficient number of", "enough"), ("at least", "no less than"),
    ("ensure", "make sure"), ("establish", "set up"), ("determine", "decide"), ("require", "call for"),
    ("organization", "firm"), ("information", "data"), ("requirement", "rule"), ("procedures", "processes"),
    ("calculate", "compute"), ("collect", "take"), ("post", "provide"), ("counterparty", "other party"),
    ("documentation", "paperwork"), ("periodically", "from time to time"), ("appropriate", "suitable"),
]

# cross-jurisdiction vocabulary: the same concept named the way a third rulebook would name it
# (terms neither corpus uses, so the shift moves the target away from the source)
VOCAB = {
    "nist": [("system", "information asset"), ("organization", "entity"), ("personnel", "staff members"),
             ("access", "entry rights"), ("audit", "review log"), ("authorized", "approved"), ("users", "account holders"),
             ("security", "protection"), ("control", "safeguard"), ("incident", "event")],
    "cftc": [("covered swap entity", "registrant"), ("covered swap entities", "registrants"), ("swap entity", "registrant"),
             ("uncleared swaps", "bilateral derivative trades"), ("uncleared swap", "bilateral derivative trade"),
             ("swaps", "derivative trades"), ("swap", "derivative trade"), ("initial margin", "IM"), ("variation margin", "VM"),
             ("counterparty", "trading partner"), ("counterparties", "trading partners"), ("Commission", "agency"),
             ("eligible collateral", "acceptable assets"), ("collateral", "assets pledged"), ("custodian", "safekeeping agent"),
             ("collect", "call for"), ("post", "deliver"), ("haircut", "valuation discount"), ("threshold", "trigger level")],
    "cfpb": [("consumer", "retail customer"), ("financial institution", "provider"), ("Bureau", "supervisor"),
             ("account", "facility"), ("transfer", "payment"), ("disclosure", "notice"), ("creditor", "lender")],
    # targets of the cross-domain pairs (benchmarks/cross_domain): ATT&CK, the FAR, the CUAD checklist
    "attack": [("adversaries", "threat actors"), ("adversary", "threat actor"), ("malware", "malicious code"),
               ("credentials", "secrets"), ("execute", "run"), ("command", "instruction"), ("victim", "target host"),
               ("payload", "implant"), ("persistence", "foothold"), ("privileges", "rights")],
    "ics": [("control system", "automation system"), ("devices", "field equipment"), ("device", "field unit"),
            ("operators", "plant staff"), ("network", "plant network"), ("safety", "protective"), ("firmware", "embedded code"),
            ("vendor", "equipment maker"), ("controller", "logic unit"), ("assets", "plant equipment")],
    "far": [("contracting officer", "procurement official"), ("offerors", "bidders"), ("offeror", "bidder"),
            ("contractors", "suppliers"), ("contractor", "supplier"), ("solicitation", "request for bids"),
            ("Government", "agency"), ("acquisition", "purchase"), ("subcontract", "lower-tier agreement"), ("clause", "term")],
    "cuad": [("contract", "agreement"), ("counterparty", "other side"), ("party", "signatory"), ("license", "usage right"),
             ("terminate", "end"), ("intellectual property", "IP assets"), ("liability", "exposure"), ("clause", "provision")],
}


def _sub_words(text: str, pairs, rng: random.Random, p: float) -> str:
    for a, b in pairs:
        rx = re.compile(rf"\b{re.escape(a)}\b", re.I)

        def rep(m):
            if rng.random() > p:
                return m.group(0)
            return b[0].upper() + b[1:] if m.group(0)[0].isupper() else b

        text = rx.sub(rep, text)
    return text


def paraphrase(text: str, rng: random.Random, p: float = 0.8) -> str:
    return _sub_words(text, PARAPHRASE, rng, p)


def vocab_shift(text: str, rng: random.Random, domain: str, p: float = 1.0) -> str:
    return _sub_words(text, VOCAB.get(domain, []), rng, p)


_SMALL = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
          10: "ten", 12: "twelve", 15: "fifteen", 20: "twenty", 30: "thirty", 50: "fifty", 60: "sixty", 90: "ninety", 100: "one hundred"}
_NUM_UNIT = re.compile(r"\b(\d{1,3})(\s+)(percent|per cent|days|business days|calendar days|months|years|hours)\b")


def numbers_to_words(text: str) -> str | None:
    """'10 days' -> 'ten days': same value, different spelling (must NOT read as a change)."""
    m = next((m for m in _NUM_UNIT.finditer(text) if int(m.group(1)) in _SMALL), None)
    if not m:
        return None
    return text[: m.start()] + f"{_SMALL[int(m.group(1))]}{m.group(2)}{m.group(3)}" + text[m.end():]


# ----------------------------------------------------------------------------- meaning changes


def _once(rx: str, repl, text: str, flags=re.I) -> str | None:
    m = re.search(rx, text, flags)
    if not m:
        return None
    r = repl(m) if callable(repl) else repl
    return text[: m.start()] + r + text[m.end():]


def gerund(verb: str) -> str:
    v = verb.lower()
    if v.endswith("ie"):
        return v[:-2] + "ying"
    if v.endswith("e") and not v.endswith(("ee", "ye", "oe")):
        return v[:-1] + "ing"
    if re.fullmatch(r"[^aeiou]*[aeiou][bdgmnprt]", v) and len(v) <= 4:
        return v + v[-1] + "ing"
    return v + "ing"


_MODAL = r"\b(shall|must)\b(?!\s+not)(\s+)(?!be\b|have\b)([a-z]+)"
# control catalogues (NIST) write obligations as imperatives: "Define ...", "Implement ..."
IMPERATIVES = ("Implement Employ Provide Require Develop Establish Enforce Identify Use Restrict Protect Review "
               "Maintain Verify Include Test Limit Ensure Analyze Manage Coordinate Monitor Determine Disable "
               "Separate Authorize Notify Correlate Perform Conduct Plan Secure Store Validate Detect Accept "
               "Design Define Document Create Remove Update Retain Train Assess Control Approve Allow").split()
_IMP = r"(^|[.;:]\s+)(" + "|".join(IMPERATIVES) + r")\b"


def negate(text: str, style: str = "explicit") -> str | None:
    """Obligation -> prohibition. explicit: 'shall X' -> 'shall not X' ('Define X' -> 'Do not define X').
    hidden: 'shall X' -> 'is prohibited from Xing' ('Define X' -> 'Refrain from defining X'): no 'not'."""
    if style == "explicit":
        out = _once(r"\b(shall|must)\b(?!\s+not)", lambda m: m.group(1) + " not", text)
        return out or _once(_IMP, lambda m: f"{m.group(1)}Do not {m.group(2).lower()}", text, 0)
    out = _once(_MODAL, lambda m: f"is prohibited from {gerund(m.group(3))}", text)
    return out or _once(_IMP, lambda m: f"{m.group(1)}Refrain from {gerund(m.group(2))}", text, 0)


def modal_flip(text: str, style: str = "explicit") -> str | None:
    """Obligation -> permission. explicit: 'shall' -> 'may'.
    hidden: 'shall X' -> 'is permitted, but not required, to X'."""
    if style == "explicit":
        out = _once(r"\b(shall|must)\b(?!\s+not)", "may", text)
        return out or _once(_IMP, lambda m: f"{m.group(1)}Optionally {m.group(2).lower()}", text, 0)
    out = _once(_MODAL, lambda m: f"is permitted, but not required,{m.group(2)}to {m.group(3)}", text)
    return out or _once(_IMP, lambda m: f"{m.group(1)}Where convenient, {m.group(2).lower()}", text, 0)


_THRESH = re.compile(
    r"(?P<cur>[$€])?\b(?P<val>\d{1,3}(?:[,.]\d{3})*(?:\.\d+)?)(?P<sp>\s*)(?P<unit>percent|per cent|%|days|business days|"
    r"calendar days|months|years|hours|million|billion)?\b"
)


def threshold_change(text: str, style: str = "explicit") -> str | None:
    """Change a quantity. explicit: the digits change (10 days -> 15 days).
    hidden: the digits stay and the unit changes (50 percent -> 50 basis points; 10 days -> 10 hours)."""
    for m in _THRESH.finditer(text):
        unit, cur = m.group("unit"), m.group("cur")
        if not unit and not cur:
            continue
        raw = m.group("val").replace(",", "")
        try:
            v = float(raw)
        except ValueError:
            continue
        if style == "explicit":
            nv = v * 2 if v < 10 else v + max(1, round(v / 2))
            nv_s = f"{int(nv):,}" if nv == int(nv) else f"{nv:g}"
            return text[: m.start("val")] + nv_s + text[m.end("val"):]
        swap = {"percent": "basis points", "per cent": "basis points", "%": " basis points", "days": "hours",
                "business days": "hours", "calendar days": "hours", "months": "weeks", "years": "months",
                "hours": "minutes", "million": "thousand", "billion": "million"}
        if unit in swap:
            return text[: m.start("unit")] + swap[unit] + text[m.end("unit"):]
    return None


def narrow(text: str, style: str = "explicit") -> str | None:
    """Make the clause cover less. explicit: add an exception clause.
    hidden: drop one item from a list ('A, B, and C' -> 'A and C')."""
    if style == "explicit":
        if not re.search(r"\.\s*$", text):
            return None
        return re.sub(r"\.\s*$", ", except where the regulator grants an exemption.", text)
    m = re.search(r"\b(\w+(?: \w+)?), (\w+(?: \w+)?),? (and|or) (\w+)", text)
    if not m:
        return None
    return text[: m.start()] + f"{m.group(1)} {m.group(3)} {m.group(4)}" + text[m.end():]


def broaden(text: str, style: str = "explicit") -> str | None:
    """Make the clause cover more. explicit: 'any X that' -> 'any X, including any affiliate, that'.
    hidden: drop a condition ('if ...,' / 'where ...,' at the start of the clause)."""
    if style == "explicit":
        out = _once(r"\b(any|each|every|all) ([a-z]+)\b", lambda m: f"{m.group(1)} {m.group(2)} or affiliate", text)
        return out
    m = re.match(r"\s*(?:If|Where|When|Unless|To the extent)\b[^,]{8,160},\s*(\w)", text)
    if not m:
        return None
    rest = text[m.start(1):]
    return rest[0].upper() + rest[1:]


MEANING_EDITS = {
    "negation": negate,
    "modal_flip": modal_flip,
    "threshold": threshold_change,
}


# ----------------------------------------------------------------------------- structure


def split_clause(text: str) -> tuple[str, str] | None:
    """Split one clause into two at a sentence or semicolon boundary near the middle."""
    cuts = [m.end() for m in re.finditer(r"(?<=[.;])\s+(?=[A-Z(])", text)]
    if not cuts:
        return None
    mid = len(text) / 2
    c = min(cuts, key=lambda x: abs(x - mid))
    a, b = text[:c].strip(), text[c:].strip()
    if len(a) < 30 or len(b) < 30:
        return None
    return a, b
