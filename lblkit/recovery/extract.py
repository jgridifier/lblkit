"""Text extraction for recovery and resolution plans: sentences, figures, facets and
named items (recovery options, indicators, scenarios, strategies, legal entities).

All lexicons are plain data at the top of the file so they can be reviewed and extended.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- sentences

_ABBREV = [
    "U.S.", "U.K.", "N.A.", "Inc.", "Ltd.", "Co.", "Corp.", "No.", "Nos.", "e.g.", "i.e.", "etc.", "vs.",
    "Mr.", "Ms.", "Dr.", "St.", "L.L.C.", "L.P.", "S.A.", "Art.", "Sec.", "para.", "Fig.", "approx.", "Jan.",
    "Feb.", "Mar.", "Apr.", "Aug.", "Sept.", "Sep.", "Oct.", "Nov.", "Dec.", "U.S.C.", "C.F.R.", "p.l.c.",
]
_ABBREV_RE = re.compile("|".join(re.escape(a) for a in sorted(_ABBREV, key=len, reverse=True)))
_SUFFIX_ABBREV = {"U.S.", "U.K.", "N.A.", "Inc.", "Ltd.", "Co.", "Corp.", "L.L.C.", "L.P.", "S.A.", "p.l.c.", "etc."}
_STARTER = re.compile(r"\s+(?:The|This|These|That|Those|In|Our|It|Its|We|As|Each|A|An|If|When|Under|For|On|At|To|All|Any|No|Such|There)\b")
_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[\"'“(\[]?[A-Z0-9•\-])|\s+(?=•\s)")


_INITIAL = re.compile(
    r"(?<![\w.])(?<!Plan )(?<!plan )(?<!Option )(?<!option )(?<!Scenario )(?<!scenario )(?<!Annex )(?<!Appendix )"
    r"(?<!Schedule )(?<!Exhibit )(?<!Class )(?<!Tier )(?<!Part )(?<!Section )[A-Z]\.(?=\s+[A-Z][a-z])"
)


def sentences(text: str) -> list[str]:
    """Split text into sentences, keeping common abbreviations (U.S., N.A., Inc.) intact."""
    if not text:
        return []
    def _protect(m: re.Match) -> str:
        # a company suffix or U.S. that ends a sentence ("... Services Ltd. The plan ...") still ends it
        nxt = text[m.end(): m.end() + 12]
        if m.group(0) in _SUFFIX_ABBREV and _STARTER.match(nxt):
            return m.group(0)[:-1].replace(".", "\x00") + "."
        return m.group(0).replace(".", "\x00")

    protected = _ABBREV_RE.sub(_protect, text)
    # "Richard D. Fairbank", "A. Material Entities": a lone capital letter with a dot is an initial or a
    # list label, not a sentence end (but "... under Plan B. The ..." still ends one)
    protected = _INITIAL.sub(lambda m: m.group(0)[:-1] + "\x00", protected)
    parts = _SENT_SPLIT.split(protected)
    out: list[str] = []
    carry = ""
    for p in parts:
        p = (carry + " " + p).strip() if carry else p
        carry = ""
        p = p.replace("\x00", ".").strip(" •\t")
        # a short list item ending in ';' ("A. Material Entities;") stays with what follows
        if p.endswith(";") and len(p.split()) < 6:
            carry = p
            continue
        if len(p) >= 3:
            out.append(p)
    if carry:
        out.append(carry)
    return out


# --------------------------------------------------------------------------- figures

_NUM = re.compile(
    r"(?P<cur>[$€£]|USD|EUR|GBP)?\s?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s?"
    r"(?P<unit>%|percent\b|per cent\b|bps\b|basis points\b|trillion\b|billion\b|million\b|thousand\b|bn\b|mn\b|tn\b|x\b|times\b|days\b|weeks\b|months\b|years\b|business days\b)?",
    re.I,
)
_YEAR = re.compile(r"^(19|20)\d\d$")


@dataclass(frozen=True)
class Figure:
    value: float
    unit: str
    raw: str
    start: int

    @property
    def key(self) -> tuple[float, str]:
        return (round(self.value, 6), self.unit)


def _unit(cur: str | None, unit: str | None) -> str:
    u = (unit or "").lower().strip()
    u = {"percent": "%", "per cent": "%", "basis points": "bps", "bn": "billion", "mn": "million", "tn": "trillion", "times": "x"}.get(u, u)
    c = (cur or "").upper()
    c = {"$": "USD", "€": "EUR", "£": "GBP"}.get(c, c)
    return (c + " " + u).strip() if c else u


_MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
_NOT_A_FIGURE = re.compile(
    r"\b" + _MONTH + r"\s+\d{1,2}(?:st|nd|rd|th)?,?(?:\s+(?:19|20)\d\d)?"  # June 30, 2025
    r"|\b\d{1,2}(?:st|nd|rd|th)?\s+" + _MONTH + r"(?:\s+(?:19|20)\d\d)?"  # 30 June 2025
    r"|\b\d{1,2}/\d{1,2}/(?:19|20)?\d\d\b|\b(?:19|20)\d\d-\d\d-\d\d\b"  # 6/30/2025, 2025-06-30
    r"|\b[1-4]Q\s?(?:19|20)\d\d\b|\bQ[1-4]\s?(?:19|20)\d\d\b"  # 2Q 2025, Q2 2025
    r"|\b\d+\s+(?:U\.S\.C\.|CFR|C\.F\.R\.)\s*(?:Part\s+)?§*\s*[\d.()a-z]*"  # 12 U.S.C. § 1821(n), 12 CFR Part 243
    r"|§+\s*[\d.()a-z]+|\b(?:Section|Article|Part|Rule|Annex|Form|Exhibit)\s+[A-Z]?[\d.()a-z\-]+"
    r"|\b10-[KQ]\b|\bY-\d+[A-Z]*\b|\b(?:Tier|Level|Stage|Phase)\s+\d\b|\bCET1\b",
    re.I,
)


def _mask_non_figures(text: str) -> str:
    return _NOT_A_FIGURE.sub(lambda m: " " * len(m.group(0)), text)


def figures(text: str, keep_years: bool = False) -> list[Figure]:
    """Numbers with units. Bare years, dates, list markers, legal citations ("12 CFR Part 243",
    "Section 165(d)") and report names ("10-K", "Tier 1") are dropped."""
    out: list[Figure] = []
    masked = _mask_non_figures(text)
    for m in _NUM.finditer(masked):
        num = m.group("num")
        cur, unit = m.group("cur"), m.group("unit")
        if not cur and not unit:
            if _YEAR.match(num) and not keep_years:
                continue
            # bare small integers are usually list markers or counts; keep counts >= 2 digits
            if "." not in num and "," not in num and len(num) < 2:
                continue
        try:
            v = float(num.replace(",", ""))
        except ValueError:
            continue
        out.append(Figure(v, _unit(cur, unit), text[m.start(): m.end()].strip(), m.start()))
    return out


def years(text: str) -> list[int]:
    return [int(y) for y in re.findall(r"\b((?:19|20)\d\d)\b", text)]


# --------------------------------------------------------------------------- facets

# facet -> terms (lower case, matched at a word start). Weight 1 each; a few strong terms
# are doubled by listing them in STRONG.
FACETS: dict[str, list[str]] = {
    "recovery_options": [
        "recovery option", "recovery action", "management action", "capital raise", "rights issue", "issuance",
        "dividend", "buyback", "share repurchase", "divest", "disposal", "sale of", "deleverag", "risk-weighted asset",
        "rwa", "liability management", "securiti", "covered bond", "cost reduction", "capital action", "liquidity action",
        "contingency funding", "contingency funding plan",
    ],
    "indicators": [
        "indicator", "threshold", "trigger", "early warning", "ewi", "traffic light", "calibrat", "cet1",
        "common equity tier 1", "leverage ratio", "lcr", "nsfr", "liquidity coverage ratio", "net stable funding",
        "mrel", "tlac", "return on", "cds", "rating", "non-performing", "breach", "metric", "limit",
    ],
    "scenarios": [
        "scenario", "idiosyncratic", "market-wide", "system-wide", "systemic", "combined", "fast-moving", "slow-moving",
        "stress test", "severe but plausible", "reverse stress", "severely adverse", "stress",
    ],
    "governance": [
        "board", "committee", "governance", "approv", "oversight", "senior management", "management body",
        "internal audit", "accountab", "responsib", "escalat", "decision-making", "policy", "procedure",
    ],
    "communication": [
        "communication", "disclosure", "stakeholder", "media", "press", "investor relations", "staff", "employees",
        "depositor", "market reaction", "public statement", "messaging", "announce",
    ],
    "resolution_strategy": [
        "single point of entry", "spoe", "multiple point of entry", "mpoe", "bankruptcy", "chapter 11", "bridge",
        "receivership", "fdia", "orderly", "wind-down", "wind down", "solvent wind", "resolution strategy", "bail-in",
        "recapitaliz", "recapitalis", "purchaser", "resolution weekend", "point of non-viability",
    ],
    "capital_liquidity": [
        "capital", "liquidity", "hqla", "high-quality liquid", "rlap", "rlen", "rcap", "rcen", "funding",
        "loss-absorbing", "prepositioned", "pre-positioned", "support agreement", "contributable", "liquidity pool",
    ],
    "material_entities": ["material entit", "legal entit", "subsidiar", "material legal entit", "holding company", "branch"],
    "critical_operations": ["critical operation", "critical function", "core business line", "business line"],
    "operational_continuity": [
        "shared service", "service entit", "service compan", "continuity", "vendor", "third-party", "third party",
        "contract", "personnel", "retention", "intellectual property", "facilities", "operational",
    ],
    "fmu_access": ["payment", "clearing", "settlement", "fmu", "fmi", "financial market utilit", "financial market infrastructure", "ccp", "membership", "custod"],
    "mis": ["management information", "mis", "information system", "data", "reporting", "application", "technology"],
    "derivatives_trading": ["derivative", "hedg", "trading", "booking", "counterpart", "swap", "notional", "netting"],
    "interconnections": ["interconnect", "interdepend", "intercompany", "inter-affiliate", "intra-group", "intragroup", "guarantee"],
    "supervisors": ["supervis", "regulator", "federal reserve", "fdic", "occ", "comptroller", "sec", "cftc", "prudential regulation", "authorit"],
    "financials": ["total assets", "assets", "liabilities", "balance sheet", "deposits", "equity", "long-term debt", "funding source"],
    "foreign_operations": ["foreign", "international", "non-u.s", "overseas", "jurisdiction", "global"],
    "officers": ["principal officer", "chief executive", "chief financial", "chief risk", "general counsel", "officer", "ceo", "cfo"],
    "material_changes": ["material change", "since the", "previous plan", "prior plan", "remediat", "shortcoming", "deficienc", "feedback", "enhance"],
    "preparatory_measures": ["preparatory", "playbook", "readiness", "capabilit", "dry run", "simulation", "fire drill", "exercise", "testing"],
}
STRONG = {
    "recovery option", "early warning", "single point of entry", "multiple point of entry", "spoe", "mpoe",
    "material entit", "critical operation", "core business line", "communication", "scenario", "indicator", "threshold",
    "management information", "derivative", "interconnect", "principal officer", "material change", "playbook",
}

# The difference categories asked for (plus resolution facets). A facet maps to one category.
CATEGORY_OF = {
    "recovery_options": "recovery_options",
    "indicators": "indicators_thresholds",
    "scenarios": "scenarios",
    "governance": "governance",
    "communication": "communication",
    "resolution_strategy": "resolution_strategy",
    "capital_liquidity": "capital_liquidity",
    "material_entities": "structure_entities",
    "critical_operations": "structure_entities",
    "operational_continuity": "operational_continuity",
    "fmu_access": "operational_continuity",
    "mis": "operational_continuity",
    "derivatives_trading": "derivatives_trading",
    "interconnections": "structure_entities",
    "supervisors": "other",
    "financials": "financials",
    "foreign_operations": "structure_entities",
    "officers": "governance",
    "material_changes": "other",
    "preparatory_measures": "preparatory_measures",
}

_TERM_RE_CACHE: dict[str, re.Pattern] = {}


def term_re(term: str) -> re.Pattern:
    p = _TERM_RE_CACHE.get(term)
    if p is None:
        # word start; allow the term to be a prefix ("material entit" -> "material entities")
        t = term.strip()
        esc = re.escape(t).replace(r"\ ", r"[\s\-]+")
        # short terms (acronyms such as sec, lcr, cds, mis) must be whole words, plural allowed
        tail = r"s?(?![a-z0-9])" if len(t) <= 4 else ""
        p = re.compile(r"(?<![a-z0-9])" + esc + tail, re.I)
        _TERM_RE_CACHE[term] = p
    return p


def count_terms(text: str, terms: list[str]) -> int:
    return sum(len(term_re(t).findall(text)) for t in terms)


def facet_scores(text: str) -> dict[str, float]:
    low = text.lower()
    out: dict[str, float] = {}
    for facet, terms in FACETS.items():
        s = 0.0
        for t in terms:
            c = len(term_re(t).findall(low))
            if c:
                s += c * (2.0 if t in STRONG else 1.0)
        if s:
            out[facet] = s
    return out


def top_facet(text: str) -> str | None:
    s = facet_scores(text)
    if not s:
        return None
    order = {f: i for i, f in enumerate(FACETS)}
    return max(s.items(), key=lambda kv: (kv[1], -order[kv[0]]))[0]


def category(text: str) -> str:
    f = top_facet(text)
    return CATEGORY_OF.get(f, "other") if f else "other"


# --------------------------------------------------------------------------- named items

# Recovery options: canonical id -> regexes (any match = present).
OPTIONS: dict[str, list[str]] = {
    "equity_issuance": [r"issu\w*\s+(?:of\s+)?(?:new\s+)?(?:common\s+)?(?:equity|shares|stock)", r"capital raise", r"rights issue", r"equity raise"],
    "at1_t2_issuance": [r"additional tier 1", r"\bat1\b", r"tier 2 (?:capital |debt )?issu", r"subordinated debt issu", r"contingent convertible", r"\bcocos?\b"],
    "dividend_restriction": [r"(?:suspen|cancel|reduc|cut|restrict|eliminat)\w*\s+(?:of\s+)?(?:the\s+)?(?:common\s+)?dividend", r"dividend\s+(?:cut|suspension|restriction|reduction)"],
    "buyback_suspension": [r"(?:suspen|halt|stop|cancel)\w*\s+(?:\w+\s+){0,3}(?:buy-?backs?|share repurchases?)"],
    "variable_comp_reduction": [r"(?:reduc|defer|cancel)\w*\s+(?:\w+\s+){0,3}(?:bonus|variable (?:compensation|remuneration|pay))"],
    "asset_sale": [r"(?:sale|disposal|divest\w*)\s+of\s+(?:\w+\s+){0,3}(?:portfolio|assets|securities|loans|holdings|stake)", r"(?:asset|portfolio|loan)\s+(?:sales?|disposals?)"],
    "business_sale": [r"(?:sale|disposal|divest\w*)\s+of\s+(?:\w+\s+){0,4}(?:business|subsidiar\w*|unit|operations|platform|franchise)", r"\bdivest\w*\s+(?:\w+\s+){0,3}business"],
    "rwa_reduction": [r"(?:reduc|optimi[sz])\w*\s+(?:\w+\s+){0,2}(?:risk-weighted assets|\brwas?\b)", r"deleverag"],
    "securitisation": [r"securiti[sz]ation"],
    "covered_bond": [r"covered bonds?"],
    "repo_funding": [r"\brepo\b", r"repurchase agreements? (?:funding|with)"],
    "central_bank_facility": [r"discount window", r"central bank (?:facilit|funding|liquidity)", r"lender of last resort", r"standing facilit", r"federal home loan bank", r"\bfhlb\b", r"\bbtfp\b"],
    "liability_management": [r"liability management", r"debt (?:exchange|buy-?back|tender)", r"restructur\w*\s+(?:\w+\s+){0,2}liabilit"],
    "cost_reduction": [r"cost (?:reduction|cutting|savings?)", r"expense reduction"],
    "intragroup_liquidity": [r"intra-?group (?:funding|liquidity|transfer)", r"downstream\w*\s+(?:\w+\s+){0,3}(?:liquidity|capital|funding)", r"support agreement"],
    "solvent_wind_down": [r"solvent wind[- ]down", r"wind[- ]down", r"run[- ]off"],
    "parent_support": [r"(?:capital|liquidity) (?:contribution|injection|support) (?:from|by) (?:the )?parent"],
}

INDICATORS: dict[str, list[str]] = {
    "cet1_ratio": [r"\bcet\s?1\b", r"common equity tier 1"],
    "tier1_ratio": [r"\btier 1 capital ratio\b", r"\btier 1 ratio\b"],
    "total_capital_ratio": [r"total capital ratio"],
    "leverage_ratio": [r"\bleverage ratio\b", r"\bslr\b", r"supplementary leverage"],
    "tlac_mrel": [r"\btlac\b", r"\bmrel\b", r"total loss-absorbing"],
    "lcr": [r"\blcr\b", r"liquidity coverage ratio"],
    "nsfr": [r"\bnsfr\b", r"net stable funding"],
    "hqla": [r"\bhqla\b", r"high-quality liquid assets", r"high quality liquid assets"],
    "rlen_rlap": [r"\brlen\b", r"\brlap\b", r"\brcen\b", r"\brcap\b"],
    "roe_roa": [r"return on (?:average )?(?:tangible )?(?:common )?equity", r"return on assets", r"\brote?\b", r"\broa\b"],
    "operational_losses": [r"operational loss"],
    "npl": [r"non-?performing", r"\bnpls?\b"],
    "rating": [r"credit rating", r"rating downgrade", r"downgrad"],
    "cds_spread": [r"\bcds\b", r"credit default swap"],
    "stock_price": [r"(?:stock|share) price"],
    "gdp": [r"\bgdp\b"],
    "deposit_outflow": [r"deposit (?:outflows?|run|withdrawals?)"],
}

SCENARIOS: dict[str, list[str]] = {
    "idiosyncratic": [r"idiosyncratic", r"firm-specific"],
    "market_wide": [r"market-?wide", r"system-?wide", r"systemic (?:stress|event|scenario)"],
    "combined": [r"combin\w* (?:scenario|stress|idiosyncratic)", r"idiosyncratic and (?:market|system)"],
    "fast_moving": [r"fast-?moving", r"rapid(?:ly)? (?:moving|developing)"],
    "slow_moving": [r"slow-?moving", r"slow(?:ly)? (?:moving|developing|burn)"],
    "reverse_stress": [r"reverse stress"],
    "severely_adverse": [r"severely adverse"],
    "climate": [r"climate"],
    "cyber": [r"\bcyber[- ]?(?:attack|incident|event|scenario|breach|outage|disruption)s?\b", r"\bcyber\w*\s+(?:\w+\s+){0,2}scenario"],
}

STRATEGIES: dict[str, list[str]] = {
    "spoe": [r"single point of entry", r"\bspoe\b"],
    "mpoe": [r"multiple point of entry", r"\bmpoe\b"],
    "bankruptcy_ch11": [r"chapter 11", r"bankruptcy code", r"bankruptcy proceeding"],
    "fdia_receivership": [r"\bfdia\b", r"federal deposit insurance act", r"fdic receivership", r"receivership"],
    "bridge_bank": [r"bridge (?:bank|depository|institution|financial company)"],
    "purchase_and_assumption": [r"purchase and assumption", r"\bp&a\b"],
    "solvent_wind_down": [r"solvent wind[- ]down"],
    "bail_in": [r"bail-?in"],
    "sale_of_franchise": [r"(?:sale|sold)\s+(?:\w+\s+){0,4}(?:franchise|business lines?|to (?:a |one or more )?(?:third-party )?(?:purchaser|buyer)s?)"],
}

TRIGGER_WORDS = re.compile(r"\b(threshold|trigger|early warning|ewi|breach|falls? below|drops? below|below|limit|floor|minimum|calibrat|red|amber|green)\b", re.I)

# Legal-form suffixes make a capitalised run a legal entity on their own; weak suffixes ("Bank",
# "Securities", "Capital") also end many ordinary capitalised phrases ("Total Equity Capital",
# "Available for Sale Securities"), so they need a non-generic word in front.
_STRONG_SUFFIX = {
    "n.a.", "na", "national association", "llc", "l.l.c.", "inc", "inc.", "incorporated", "ltd", "ltd.", "limited", "plc",
    "p.l.c.", "ag", "se", "s.a.", "sa", "gmbh", "corporation", "corp", "corp.", "company", "bancorp", "lp", "l.p.", "llp",
    "nv", "n.v.", "bv", "b.v.", "spa", "s.p.a.", "kgaa", "branch", "exchange", "authority", "bureau", "commission",
}
_WEAK_SUFFIX = {"bank", "securities", "holdings", "financial", "international", "capital", "funding", "services",
                "partners", "group", "trust", "association", "house", "institution", "fund"}
_GENERIC_LEAD = {
    "total", "available", "sale", "comprehensive", "other", "net", "common", "equity", "bridge", "covered", "material",
    "core", "resolution", "retail", "commercial", "consumer", "domestic", "interest", "investment", "trading",
    "subordinated", "senior", "tier", "risk", "liquidity", "capital", "deposit", "insured", "global", "legacy",
    "primary", "preferred", "new", "existing", "relevant", "certain", "significant", "key", "critical", "shared",
    "intercompany", "national", "federal", "local", "foreign", "international", "financial", "funding", "securities",
    "recovery", "plan", "group", "parent", "holding", "operating", "service", "services", "support", "exhibit", "source",
}
_NOT_ENTITY_NEXT = re.compile(
    r"\s+(?:Officer|Committee|Council|Forum|Board|Director|Function|Department|Team|Division|Plan|Framework|Policy|Ratio|"
    r"Merger|Agreement|Act|Rule|Program|Programme|Report|Analysis|Review|Model|Strategy|Segment|Business)\b"
)
_ROLE_WORD = re.compile(r"\s+(?:Officer|Committee|Council|Forum|Board|Director|Function|Department|Team|Division)\b")
_CAP_TOKEN = re.compile(
    r"(?:[A-Z]\.){2,}|[A-Z][A-Za-z0-9&'’\-]*\.?|\((?:[A-Z][A-Za-z ]+)\)|of|and|for|the|de|du|des|&|,"
)
_ORG_STOP = {"The", "Our", "Its", "This", "These", "Each", "All", "Any", "A", "An", "In", "For", "Of", "And", "Under", "As",
             "With", "On", "At", "By", "To", "If", "When", "While", "Although", "Following", "Per", "Pursuant", "Based"}
_KEEP_DOT = {"N.A.", "U.S.", "Inc.", "Ltd.", "Corp.", "Co.", "L.L.C.", "L.P.", "S.A.", "p.l.c.", "B.V.", "N.V."}


_TOKEN = re.compile(r"\((?=[A-Z])[^()\n]{1,40}\)|\"[^\"\n]*\"|“[^”\n]*”|\S+")
_JOIN = {"of", "&", "for", "de", "du", "des"}


def _cap_runs(text: str):
    """Yield (tokens, end_offset) for runs of capitalised words joined by of/&/for, never crossing
    a sentence end, a quote or a semicolon ("COFC. DFS Services" is two runs)."""
    run: list[str] = []
    end = 0
    for m in _TOKEN.finditer(text):
        raw = m.group(0)
        if raw[0] in "\"“" or raw.startswith(("(\"", "(“", "('")):  # a quoted defined term is not part of a name
            if run:
                yield run, end
            run = []
            continue
        if raw[0] == "(" and raw.endswith(")"):
            if run:  # "Capital One (Europe) plc", "Capital One Bank (Canada Branch)"
                run.append(raw)
                end = m.end()
            continue
        tok = raw.strip("\"'“”()[]")
        closing = tok.endswith((";", ":")) or raw.rstrip(",").endswith((")", "\"", "”"))
        trail_comma = tok.endswith(",")
        tok = tok.rstrip(",;:")
        is_cap = bool(tok) and (tok[0].isupper() or (bool(run) and tok.rstrip(".,").lower() in ("plc", "p.l.c")))
        is_join = tok in _JOIN and bool(run)
        if not (is_cap or is_join):
            if run:
                yield run, end
            run = []
            continue
        sentence_end = tok.endswith(".") and tok not in _KEEP_DOT and not re.fullmatch(r"(?:[A-Z]\.)+", tok)
        if sentence_end:
            tok = tok[:-1]
        run.append(tok)
        end = m.start() + len(raw.rstrip(",;:)\"'”."))
        if sentence_end or closing:
            yield run, end
            run = []
        elif trail_comma:
            run.append(",")
    if run:
        yield run, end


def _suffix_kind(tok: str) -> str:
    low = tok.strip("()").lower().rstrip(".,")
    last = low.split()[-1] if low else ""
    if low in _STRONG_SUFFIX or low + "." in _STRONG_SUFFIX or last in _STRONG_SUFFIX:
        return "strong"
    if low in _WEAK_SUFFIX or last in _WEAK_SUFFIX:
        return "weak"
    return ""


def entities(text: str) -> set[str]:
    """Legal-entity names: a capitalised run that ends in a legal-form suffix ("LLC", "plc",
    "Corporation", "N.A.") or in a weaker one ("Bank", "Securities") after a distinctive word."""
    out: set[str] = set()
    for toks, end in _cap_runs(text):
        # split the run after every strong suffix: "Capital One, N.A., DFS Services LLC" -> two names
        segs, cur = [], []
        for k, tk in enumerate(toks):
            cur.append(tk)
            nxt = toks[k + 1] if k + 1 < len(toks) else None
            nat = tk.lower() == "national" and nxt is not None and nxt.lower().startswith("association")
            if _suffix_kind(tk) == "strong" and not nat and not (nxt and _suffix_kind(nxt) == "strong" and nxt.lower() != tk.lower()):
                segs.append((cur, nxt))
                cur = []
        if cur:
            segs.append((cur, None))
        for seg, nxt in segs:
            seg = [x for x in seg]
            while seg and (seg[0] in _ORG_STOP or seg[0] in (",",) or seg[0] in _JOIN):
                seg = seg[1:]
            # a role or document word inside the run ends any name before it:
            # "Chief Financial Officer of Example Bank AG" -> "Example Bank AG"
            cut = [k for k, x in enumerate(seg) if _ROLE_WORD.match(" " + x)]
            if cut:
                seg = seg[cut[-1] + 1:]
                while seg and (seg[0] in _ORG_STOP or seg[0] == "," or seg[0] in _JOIN):
                    seg = seg[1:]
            # a comma not followed by a legal form separates names or a lead-in word:
            # "COFC, CONA, DFS Services", "Additionally, DFS Services", "President, Retail Bank"
            commas = [k for k, x in enumerate(seg) if x == "," and k + 1 < len(seg) and _suffix_kind(seg[k + 1]) != "strong"
                      and seg[k + 1].lower() != "national"]
            if commas:
                seg = seg[commas[-1] + 1:]
            if seg and re.fullmatch(r"(?:[A-Z]|[IVX]+|\d+)(?:\.[A-Z0-9]+)*\.?", seg[0]):
                seg = seg[1:]  # section label "C. Summary of ..."
            last, strong = -1, False
            for i2, tk in enumerate(seg):
                kind = _suffix_kind(tk)
                if kind == "strong":
                    last, strong = i2, True
                elif kind == "weak" and not strong and (i2 == len(seg) - 1 or seg[i2 + 1] == "," or _suffix_kind(seg[i2 + 1]) == "strong"):
                    last = i2  # a weak suffix only ends a name at the end of the run ("Fedwire Securities Service" is not one)
            if last < 0:
                continue
            after = seg[last + 1] if last + 1 < len(seg) else nxt
            name_toks = seg[: last + 1]
            while name_toks and name_toks[-1] in (",",) + tuple(_JOIN):
                name_toks.pop()
            core = [x for x in name_toks if x not in (",",) and x not in _JOIN and not _suffix_kind(x) == "strong"
                    and x.lower() not in ("national", "association")]
            if not core:
                continue
            distinct = [x for x in core if x.lower() not in _WEAK_SUFFIX and x.lower() not in _GENERIC_LEAD]
            if not distinct or (not strong and len(name_toks) < 2):
                continue  # "Covered Company", "Total Equity Capital"
            if name_toks[0] in _ROLE_START:
                continue
            if after is not None and after != "," and _NOT_ENTITY_NEXT.match(" " + after):
                continue
            if after is None and last == len(seg) - 1 and seg is segs[-1][0] and _NOT_ENTITY_NEXT.match(text, end):
                continue  # "Chief Financial Officer", "CONA Bank Merger", "Group Capital Committee"
            name = " ".join(name_toks).replace(" ,", ",").strip(" ,")
            out.add(name if name.endswith("N.A.") else name.rstrip("."))
    return out


def norm_entity(name: str) -> str:
    """Comparison key: lower case, no punctuation, legal-form suffixes dropped
    ("Capital One, National Association" == "Capital One, N.A." == "Capital One NA")."""
    n = name.lower()
    n = re.sub(r"\bnational association\b", " ", n)
    n = n.replace(".", "")
    n = re.sub(r"[,()\"'’]", " ", n)
    words = [w for w in n.split() if w not in _STRONG_SUFFIX and w not in ("na", "the")]
    return " ".join(words) or re.sub(r"\s+", " ", n).strip()


_ROLE_START = {"Chief", "Head", "Deputy", "Director", "Executive", "Senior", "Global", "Regional"}
_ROLE_NEXT = re.compile(r"\s+(?:Officer|Committee|Council|Forum|Board|Director|Function|Department|Team|Division|Plan|Framework|Policy|Ratio)\b")
_ROLE = re.compile(
    r"\b(?:Chief(?:\s+[A-Z][a-z]+){1,3}\s+Officer|C[EFR]O|Head of(?:\s+[A-Z][a-z]+){1,3}|"
    r"(?:[A-Z][A-Za-z]+\s+){1,3}Committee|[Mm]anagement [Bb]ody|[Bb]oard of [Dd]irectors|General Counsel|Treasurer|"
    r"Internal Audit|(?:[A-Z][a-z]+\s+){0,2}(?:Risk|Finance|Treasury|Compliance) [Ff]unction)\b"
)


def roles(text: str) -> set[str]:
    """Named roles and bodies (Chief Risk Officer, ALCO-style committees, management body)."""
    out = set()
    for m in _ROLE.finditer(text):
        r = re.sub(r"^(?:The|the|A|An|Our)\s+", "", m.group(0)).strip()
        out.add(r.lower())
    return out


def find_items(text: str, lexicon: dict[str, list[str]]) -> dict[str, list[str]]:
    """Return {item_id: [matched snippets]} for a lexicon of regexes."""
    found: dict[str, list[str]] = {}
    for key, pats in lexicon.items():
        for p in pats:
            for m in re.finditer(p, text, re.I):
                found.setdefault(key, []).append(m.group(0))
    return found


_THRESHOLD_CUE = re.compile(
    r"\b(?:threshold|trigger|early warning|ewi|breach\w*|falls? below|drops? below|below|limit|floor|minimum|min\.?|"
    r"at least|not less than|no less than|well[- ]capitali[sz]ed|target|appetite|tolerance|requirement|buffer|calibrat\w*|"
    r"red|amber|green|set at|set to)\b",
    re.I,
)


def threshold_figures(sentence: str, figs: list[Figure]) -> list[Figure]:
    """The figures in a sentence that are thresholds, not reported levels.

    A figure counts as a threshold when the words between it and the previous figure carry a
    threshold cue: "an early warning threshold of 11.5%", "(minimum 4.5%, well-capitalized 6.5%)".
    "CET1 ratio 14.0% (minimum 4.5%)" -> only 4.5% is a threshold; 14.0% is the bank's level.
    """
    out, prev = [], 0
    for f in sorted(figs, key=lambda x: x.start):
        if _THRESHOLD_CUE.search(sentence[prev: f.start]):
            out.append(f)
        prev = f.start + len(f.raw)
    return out


# ----------------------------------------------------------------------- tables and labels

_VERB = re.compile(r"\b(?:is|are|was|were|be|been|has|have|had|will|would|could|may|must|shall|should|can|"
                   r"provides?|includes?|represents?|remains?|requires?|describes?|maintains?|operates?)\b", re.I)
_ROW_END = re.compile(r"(?:[$€£]\s?)?\(?-?\d[\d,]*(?:\.\d+)?\)?\s?(?:%|bps|x|million|billion|bn|mn)?\)?\.?$", re.I)


def is_table_row(sentence: str) -> bool:
    """A line item copied out of a table: a short label followed by one number ("Total assets 658,968.")."""
    s = sentence.strip().lstrip("-• ").strip()
    if len(s.split()) > 18 or not _ROW_END.search(s):
        return False
    body = _ROW_END.sub("", s).strip()
    if not body or not body[0].isalpha() or _VERB.search(body):
        return False
    words = body.lower().split()
    # a year closing a date ("in Q4 2025", "by June 2027") is part of the sentence, not a row value
    if re.fullmatch(r"(?:19|20)\d\d\.?", _ROW_END.search(s).group(0).strip()) and \
            (words[-1] in _DATE_LEADS or re.fullmatch(r"[1-4]q|q[1-4]|h[12]|fy", words[-1])):
        return False
    # prose with a number at the end ("The Company issued debt of 500 million.") is not a row
    return words[0] not in _PROSE_START and words[-1] not in _LEADS_INTO_NUMBER


_DATE_LEADS = {"in", "of", "since", "by", "until", "before", "after", "during", "from", "january", "february", "march",
               "april", "may", "june", "july", "august", "september", "october", "november", "december", "jan", "feb",
               "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "quarter", "half", "year"}


_PROSE_START = {"the", "this", "that", "these", "those", "it", "we", "our", "its", "they", "a", "an", "in", "as", "at", "on", "for"}
_LEADS_INTO_NUMBER = {"of", "to", "by", "at", "from", "about", "approximately", "than", "over", "under", "nearly",
                      "around", "totaling", "totalling", "totaled", "totalled", "reached", "was", "were", "is", "are", "and", "or", "with"}


def row_label(sentence: str) -> str:
    s = sentence.strip().lstrip("-• ").strip()
    s = re.sub(r"^.*\):\s*", "", s) if "):" in s else s  # "Exhibit IV.1: ... ($M, 6/30/2025): Cash 4,770."
    body = re.sub(r"\([^)]*\)", " ", s)
    body = re.sub(r"[$€£]?\s?-?\d[\d,]*(?:\.\d+)?\s?(?:%|bps|x\b|million|billion|bn|mn)?", " ", body, flags=re.I)
    return re.sub(r"[^a-z]+", " ", body.lower()).strip()


def row_value(sentence: str) -> str:
    m = _ROW_END.search(sentence.strip())
    return m.group(0).strip(" .") if m else ""


_DEFINED = re.compile(
    r"([A-Z][\w&.,'’\- ]{1,80}?)\s*\((?:[^()\"“]{0,60}?,\s*)?(?:the\s+|or\s+the\s+)?[\"“]([A-Z][\w&.\- ]{0,30}?)[\"”]"
)


_LOWER_SUFFIX = {"plc", "p.l.c", "inc", "ltd", "llc", "l.l.c", "lp", "l.p", "llp", "gmbh", "ag", "sa", "s.a", "nv", "n.v",
                 "bv", "b.v", "spa", "s.p.a", "se", "n.a", "co", "corp"}


def defined_terms(text: str) -> dict[str, str]:
    """Abbreviations a document defines: 'Capital One Financial Corporation ("COFC")' -> {"COFC": ...}."""
    out: dict[str, str] = {}
    for m in _DEFINED.finditer(text):
        full, abbr = m.group(1).strip(" ,"), m.group(2).strip()
        words = full.split()
        # keep the capitalised tail of the phrase as the full name
        k = len(words)
        while k > 0 and (words[k - 1][:1].isupper() or words[k - 1] in ("of", "&", "and", "for", "the")
                         or words[k - 1].endswith(",") or words[k - 1].lower().strip(".,") in _LOWER_SUFFIX):
            k -= 1
        while k < len(words) and words[k] in ("of", "&", "and", "for", "the", "The"):
            k += 1
        name = " ".join(words[k:]).strip(" ,")
        if "," in name:
            head, tail = name.rsplit(",", 1)
            if tail.strip().lower() not in _STRONG_SUFFIX and not tail.strip().lower().startswith("national association"):
                name = tail.strip()
        if name and abbr and abbr.lower() != name.lower() and len(name) > len(abbr):
            out.setdefault(abbr, name)
    return out


_LABEL = re.compile(r"^\s*[-•]?\s*([A-Z][^:;]{1,90}?):\s+\S")


def bullet_label(sentence: str, aliases: dict[str, str] | None = None) -> str | None:
    """'- Capital One Services, LLC ("COSL"): Provides ...' -> 'capital one services'."""
    m = _LABEL.match(sentence)
    if not m:
        return None
    lab = re.sub(r"\s*\([^)]*\)", "", m.group(1)).strip()
    if len(lab.split()) > 8:
        return None
    if aliases and lab in aliases:
        lab = aliases[lab]
    return norm_entity(lab)


@dataclass
class IndicatorMention:
    indicator: str
    sentence: str
    figures: list[Figure] = field(default_factory=list)
    trigger_context: bool = False


def indicator_mentions(text: str) -> list[IndicatorMention]:
    out: list[IndicatorMention] = []
    for s in sentences(text):
        hits = find_items(s, INDICATORS)
        if not hits:
            continue
        figs = [f for f in figures(s) if f.unit in ("%", "bps", "x") or f.unit.endswith(("billion", "million", "trillion"))]
        trig = bool(TRIGGER_WORDS.search(s))
        for k in hits:
            out.append(IndicatorMention(k, s, figs, trig))
    return out
