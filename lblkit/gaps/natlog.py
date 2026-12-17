"""Direction and conflict labels for a linked pair, in the spirit of natural logic
(MacCartney & Manning 2009): compare what each side says, element by element, and project
the element relations up to one relation for the pair.

Labels, read from the source clause's point of view ("does the target cover the source?"):
    equivalent  target says the same thing
    narrower    target covers only part of the source (fewer elements, extra conditions,
                or a weaker modal: must -> may)
    broader     target covers the source and more (extra elements, fewer conditions, or a
                stronger modal)
    overlap     each side has elements the other lacks
    undetermined  the two clauses share almost no key terms, so word-level comparison
                cannot say how they relate (common across rulebooks drafted separately;
                use a semantic similarity plug-in or read the pair)
    conflict    opposite modality (must vs must not) or the same quantity with different
                values
This is a rule-based labeller. Its score is a heuristic confidence, not a calibrated
probability, until it is checked against labelled pairs.
"""

from __future__ import annotations

from dataclasses import dataclass

from .text import MODAL_STRENGTH, has_condition, has_exception, modal_actions, modality, numbers, quantities, surface, terms


@dataclass
class PairView:
    terms: set[str]
    key: list[str]
    modal: str
    cond: bool
    exc: bool
    nums: list[tuple[str, float]]
    actions: dict[str, frozenset[str]]
    qty: list[tuple[str, float, frozenset[str]]]

    @classmethod
    def of(cls, text: str, key: list[str]) -> "PairView":
        return cls(set(terms(text)), key, modality(text), has_condition(text), has_exception(text), numbers(text),
                   modal_actions(text), quantities(text))


MIN_SHARED_IDF = 2.0  # a shared term must be rarer than ~1 in 3 clauses to say "same thing"
UNDETERMINED_AT = 0.8  # both sides miss >= 80% of the other's key-term weight
MIN_SHARED_ACTION = 2  # opposite cues must share two such terms in the words after them


def _informative(ts, idf: dict[str, float]) -> set[str]:
    return {t for t in ts if not idf or idf.get(t, 99.0) >= MIN_SHARED_IDF}


def _opposed(a: PairView, b: PairView, idf: dict[str, float] | None = None) -> bool:
    """Opposite deontic force on the same action: one clause forbids what the other requires
    or permits, and the other forbids nothing. 'Same action' = a shared, informative term
    (not a word most clauses use, like 'margin') in the words right after the two cues."""
    idf = idf or {}
    for x, y in ((a, b), (b, a)):
        if "must_not" in x.actions and "must_not" not in y.actions:
            for pos in ("must", "may"):
                if pos in y.actions and len(_informative(x.actions["must_not"] & y.actions[pos], idf)) >= MIN_SHARED_ACTION:
                    return True
    return False


def compare(src, tgt, idf: dict[str, float] | None = None,
            src_vocab: set[str] | frozenset[str] | None = None,
            tgt_vocab: set[str] | frozenset[str] | None = None, *,
            background=None, synonyms: dict[str, str] | None = None, output: str = "full") -> dict:
    """Compare one linked pair.

    Plain text (one pair at a time, no corpus needed):

        compare("The firm must collect margin within 2 business days.",
                "The firm may collect margin within 3 business days.")
        -> {"verdict": "conflict", "reasons": [...], ...}

    `background` tells the comparison which words are common in your domain (a list of
    clause texts, a clause table, or a `lblkit.lexicon.Background`); without it every
    content word counts. `output="reasons"` drops every number that is a score or weight.

    Corpus mode (what `gaps.audit` uses): `src`, `tgt` are `PairView`s and `idf` is the
    corpus idf. Returns {label, score, reasons, missing, extra, conflicts}.

    src_vocab / tgt_vocab: every term used anywhere in each corpus. When given, a source
    term the target corpus never uses is not counted as missing (and vice versa): across
    rulebooks written in different vocabularies ('competent authority' vs 'Commission'),
    such terms say nothing about scope, only about drafting style.
    """
    if isinstance(src, str) or isinstance(tgt, str):
        return compare_text(str(src), str(tgt), background=background, synonyms=synonyms, output=output)
    if idf is None:
        raise TypeError("compare(PairView, PairView) needs the corpus idf; pass plain strings for pair mode")
    reasons: list[str] = []
    conflicts: list[str] = []

    # elements: the source's key terms that the target never mentions, and vice versa
    skey = [t for t in src.key if tgt_vocab is None or t in tgt_vocab]
    tkey = [t for t in tgt.key if src_vocab is None or t in src_vocab]
    missing = [t for t in skey if t not in tgt.terms]
    extra = [t for t in tkey if t not in src.terms]
    w = lambda ts: sum(idf.get(t, 1.0) for t in ts)  # noqa: E731
    miss_w = w(missing) / max(w(skey), 1e-9) if skey else 0.0
    extra_w = w(extra) / max(w(tkey), 1e-9) if tkey else 0.0

    # modality
    down = up = False
    if _opposed(src, tgt, idf):
        conflicts.append(f"modality: source '{src.modal}', target '{tgt.modal}' on the same action")
    elif {src.modal, tgt.modal} & {"must_not"}:
        pass  # opposite cues on different actions: no statement about strength
    elif src.modal != "none" and tgt.modal != "none" and src.modal != tgt.modal and "must_not" not in (src.modal, tgt.modal):
        if MODAL_STRENGTH[tgt.modal] < MODAL_STRENGTH[src.modal]:
            down = True
            reasons.append(f"target is weaker ('{tgt.modal}' vs '{src.modal}')")
        else:
            up = True
            reasons.append(f"target is stronger ('{tgt.modal}' vs '{src.modal}')")

    # conditions and exceptions narrow scope
    if tgt.cond and not src.cond:
        down = True
        reasons.append("target adds a condition")
    elif src.cond and not tgt.cond:
        up = True
        reasons.append("target drops the source's condition")
    if tgt.exc and not src.exc:
        down = True
        reasons.append("target adds an exception")

    # quantities that measure the same thing (same unit, a shared context term) with
    # different values, where the target never states the source's value
    svals: dict[str, set[float]] = {}
    for u, v, _ in src.qty:
        svals.setdefault(u, set()).add(v)
    tvals: dict[str, set[float]] = {}
    for u, v, _ in tgt.qty:
        tvals.setdefault(u, set()).add(v)
    seen = set()
    for u, v, cs in src.qty:
        if u == "?" or v in tvals.get(u, set()):
            continue
        for u2, v2, ct in tgt.qty:
            if u2 == u and v2 != v and v2 not in svals[u] and _informative(cs & ct, idf) and (u, v, v2) not in seen:
                seen.add((u, v, v2))
                about = ", ".join(sorted(surface(t) for t in _informative(cs & ct, idf))[:2])
                conflicts.append(f"{about}: source {v:g} {u}, target {v2:g} {u2}")

    # amounts in different currencies about the same thing: not comparable without a rate
    cur = {"usd", "eur", "gbp", "jpy", "chf"}
    for u, v, cs in src.qty:
        if u not in cur:
            continue
        for u2, v2, ct in tgt.qty:
            if u2 in cur and u2 != u and _informative(cs & ct, idf):
                note = f"amounts in different currencies: source {v:g} {u.upper()}, target {v2:g} {u2.upper()}"
                if note not in reasons:
                    reasons.append(note)

    if missing:
        reasons.append("target does not mention " + ", ".join(surface(t) for t in missing[:5]))
    if extra:
        reasons.append("target adds " + ", ".join(surface(t) for t in extra[:5]))

    if conflicts:
        label = "conflict"
        score = 0.8
    else:
        narrower = down or (miss_w >= 0.5 and miss_w - extra_w >= 0.2)
        broader = up or (extra_w >= 0.5 and extra_w - miss_w >= 0.2)
        if miss_w >= UNDETERMINED_AT and extra_w >= UNDETERMINED_AT and not (down or up):
            label = "undetermined"
        elif (narrower and broader) or (miss_w >= 0.5 and extra_w >= 0.5):
            label = "overlap"
        elif narrower:
            label = "narrower"
        elif broader:
            label = "broader"
        else:
            label = "equivalent"
        gap = abs(miss_w - extra_w)
        if label == "undetermined":
            score = 0.3
        elif label == "equivalent":
            score = 0.5 + 0.4 * (1 - max(miss_w, extra_w))
        else:
            score = 0.5 + 0.4 * min(1.0, gap + 0.3 * (down or up))
    return {
        "label": label,
        "score": round(float(score), 4),
        "reasons": reasons + conflicts,
        "missing": missing,
        "extra": extra,
        "conflicts": conflicts,
        "missing_weight": round(miss_w, 4),
        "extra_weight": round(extra_w, 4),
    }


REASON_KEYS = ("verdict", "olir", "reasons", "conflicts", "missing", "extra")


def compare_text(source_text: str, target_text: str, *, background=None, synonyms: dict[str, str] | None = None,
                 k_terms: int = 6, output: str = "full") -> dict:
    """One pair of plain-text clauses -> verdict and reasons. See `compare`."""
    from ..lexicon import Background
    from .text import apply_synonyms, key_terms

    if output not in ("full", "reasons"):
        raise ValueError("output must be 'full' or 'reasons'")
    a, b = apply_synonyms(source_text, synonyms), apply_synonyms(target_text, synonyms)
    bg = Background.resolve(background)
    ta, tb = terms(a), terms(b)
    idf = bg.idf_for(ta + tb)
    r = compare(PairView.of(a, key_terms(a, idf, k_terms)), PairView.of(b, key_terms(b, idf, k_terms)), idf)
    r["verdict"] = r["label"]
    r["olir"] = OLIR.get(r["label"])
    r["missing"] = [surface(t) for t in r["missing"]]
    r["extra"] = [surface(t) for t in r["extra"]]
    if output == "reasons":
        return {k: r[k] for k in REASON_KEYS}
    return r


# Mapping from our labels to NIST OLIR relationship types, for agents that speak OLIR.
OLIR = {
    "equivalent": "equal",
    "narrower": "superset of",  # source is a superset of the target
    "broader": "subset of",  # source is a subset of the target
    "overlap": "intersects with",
    "undetermined": None,
    "conflict": "intersects with",
}
