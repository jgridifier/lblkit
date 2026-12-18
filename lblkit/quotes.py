"""Find which clause a quoted passage comes from.

Many link tables record the evidence as quoted text, not a clause id. `locate` finds the
clause (and the exact span) a quote was taken from; `resolve` does it for a whole link list,
turning (source_id, quote) rows into (source_id, target_id) rows every lblkit tool accepts.

    from lblkit.quotes import locate, resolve
    m = locate("collect initial margin ... within two business days", target_corpus)
    m.clause_id, m.start, m.end, m.method, m.confidence
    links = resolve(link_table, target_corpus)         # Polars table, one row per quote

Matching runs in order and stops at the first that works:
    exact       the quote appears verbatim in one clause
    normalized  equal after case, quote marks, dashes, punctuation, hyphenated line breaks
                and whitespace are evened out
    ellipsis    the quote skips text ("...", "[...]", "…"): every piece is found, in order,
                inside one clause
    fuzzy       best window of words inside a clause, scored by sequence similarity; picks up
                transcription slips, OCR noise and light paraphrase
A quote that runs across two neighbouring clauses (a clause split in the target) is matched
against the pair and returns both ids.

What's ours: the lookup refuses to guess. When two clauses match a quote equally well
(boilerplate that repeats), the match is marked `ambiguous` with the alternatives, rather than
silently taking the first; offsets always point into the clause text as loaded, so a reviewer
can highlight the exact span.
"""

from __future__ import annotations

import re
from pathlib import Path
import unicodedata
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from typing import Any

import polars as pl

_ELLIPSIS = re.compile(r"\s*(?:\[\s*(?:\.\s*){3}\]|\[\s*…\s*\]|(?:\.\s*){3}|…)\s*")
_WORD = re.compile(r"[a-z0-9]+")
_FOLD = {"‘": "'", "’": "'", "‚": "'", "“": '"', "”": '"', "„": '"', "–": "-", "—": "-", "‑": "-", "−": "-",
         "\u00a0": " ", "\u202f": " "}

MIN_CONFIDENCE = 0.7
AMBIGUOUS_WITHIN = 0.02
_QUOTE_COLS = ("quote", "quote_text", "quoted_text", "evidence_text", "evidence", "target_text", "passage", "excerpt")
_SOURCE_COLS = ("source_id", "source", "src", "from", "a", "left", "source_clause")


@dataclass
class QuoteMatch:
    quote: str
    clause_id: str | None = None
    clause_ids: list[str] = field(default_factory=list)  # two ids when the quote spans neighbours
    method: str = "none"  # exact | normalized | ellipsis | fuzzy | none
    confidence: float = 0.0
    start: int | None = None  # offset in the first clause's text
    end: int | None = None  # offset in the last clause's text (exclusive)
    matched_text: str | None = None
    ambiguous: bool = False
    alternatives: list[dict[str, Any]] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return self.clause_id is not None

    def reason(self) -> str:
        if not self.found:
            return "no clause contains this passage, even allowing for small wording differences"
        where = " and ".join(self.clause_ids)
        how = {"exact": "word for word", "normalized": "word for word apart from punctuation, case or spacing",
               "ellipsis": "with the skipped text (...) in between", "fuzzy": "with small wording differences"}[self.method]
        msg = f"found in {where} {how}"
        if self.ambiguous:
            msg += "; " + ", ".join(a["clause_id"] for a in self.alternatives) + " match equally well"
        return msg

    def to_dict(self, output: str = "full") -> dict[str, Any]:
        d = asdict(self)
        d["found"] = self.found
        d["reason"] = self.reason()
        if output == "reasons":
            d.pop("confidence")
            d["alternatives"] = [a["clause_id"] for a in self.alternatives]
        return d


def _fold(text: str) -> str:
    return "".join(_FOLD.get(c, c) for c in unicodedata.normalize("NFKC", text))


def _norm(text: str) -> tuple[str, list[int]]:
    """Lower-case, punctuation to space, single spaces, hyphenated line breaks joined.
    Returns the normalised text and, for each of its characters, the offset in `text`."""
    out: list[str] = []
    idx: list[int] = []
    t = text
    i, n = 0, len(t)
    while i < n:
        c = _FOLD.get(t[i], t[i])
        if c == "-" and i + 1 < n and t[i + 1] == "\n":  # "require-\nments"
            i += 2
            while i < n and t[i] in " \t":
                i += 1
            continue
        c = unicodedata.normalize("NFKC", c).lower()
        c = c if c.isalnum() else " "
        if c == " " and (not out or out[-1] == " "):
            i += 1
            continue
        out.append(c)
        idx.append(i)
        i += 1
    while out and out[-1] == " ":
        out.pop()
        idx.pop()
    return "".join(out), idx


def _words(text: str) -> list[str]:
    return _WORD.findall(_fold(text).lower())


def _is_file(x: Any) -> bool:
    try:
        return not isinstance(x, str) or "\n" not in x and len(x) < 1024 and Path(x).is_file()
    except OSError:
        return False


def _clause_table(src: Any) -> pl.DataFrame:
    if isinstance(src, dict):
        return pl.DataFrame({"clause_id": [str(k) for k in src], "text": [str(v) for v in src.values()]})
    return pl.DataFrame({"clause_id": [f"t:{i + 1}" for i in range(len(src))], "text": [str(t) for t in src]})


class QuoteIndex:
    """A target corpus prepared for many lookups (build once, `locate` many quotes)."""

    def __init__(self, corpus: Any):
        from .io import load_corpus

        if isinstance(corpus, dict) or (isinstance(corpus, (list, tuple)) and not any(map(_is_file, corpus))):
            corpus = _clause_table(corpus)  # plain clause strings, or {clause id: text}
        df = corpus if isinstance(corpus, pl.DataFrame) and {"clause_id", "text"} <= set(corpus.columns) else load_corpus(corpus)
        self.ids: list[str] = df["clause_id"].to_list()
        self.texts: list[str] = [t or "" for t in df["text"].to_list()]
        self.norm = [_norm(t) for t in self.texts]
        self.words = [_words(t) for t in self.texts]
        self.inv: dict[str, set[int]] = {}
        for i, ws in enumerate(self.words):
            for w in set(ws):
                self.inv.setdefault(w, set()).add(i)

    # ------------------------------------------------------------------ matching steps
    def _exact(self, q: str) -> list[tuple[int, int, int]]:
        hits = []
        for i, t in enumerate(self.texts):
            k = t.find(q)
            if k >= 0:
                hits.append((i, k, k + len(q)))
        return hits

    def _normalized(self, q: str, pool) -> list[tuple[int, int, int]]:
        nq, _ = _norm(q)
        if not nq:
            return []
        hits = []
        for i in pool:
            nt, idx = self.norm[i]
            k = nt.find(nq)
            if k >= 0:
                hits.append((i, idx[k], idx[k + len(nq) - 1] + 1))
        return hits

    def _ellipsis(self, parts: list[str], pool) -> list[tuple[int, int, int]]:
        nparts = [_norm(p)[0] for p in parts]
        nparts = [p for p in nparts if p]
        if len(nparts) < 2:
            return []
        hits = []
        for i in pool:
            nt, idx = self.norm[i]
            pos, first, last = 0, None, None
            for p in nparts:
                k = nt.find(p, pos)
                if k < 0:
                    break
                first = k if first is None else first
                last = k + len(p)
                pos = last
            else:
                hits.append((i, idx[first], idx[last - 1] + 1))
        return hits

    def _candidates(self, qw: list[str], top: int = 8) -> list[int]:
        qs = set(qw)
        score: dict[int, int] = {}
        for w in qs:
            for i in self.inv.get(w, ()):
                score[i] = score.get(i, 0) + 1
        return [i for i, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:top]]

    @staticmethod
    def _best_window(qw: list[str], cw: list[str]) -> tuple[float, int, int]:
        """Best ratio of the quote's words against any window of the clause's words."""
        L = len(qw)
        if not cw:
            return 0.0, 0, 0
        best = (0.0, 0, min(L, len(cw)))
        sm = SequenceMatcher(autojunk=False)
        sm.set_seq2(qw)
        for w in sorted({max(1, round(L * f)) for f in (0.8, 1.0, 1.2)}):
            w = min(w, len(cw))
            for s in range(0, len(cw) - w + 1):
                sm.set_seq1(cw[s:s + w])
                if sm.real_quick_ratio() <= best[0] or sm.quick_ratio() <= best[0]:
                    continue
                r = sm.ratio()
                if r > best[0]:
                    best = (r, s, s + w)
        return best

    def _char_span(self, i: int, ws: int, we: int) -> tuple[int, int]:
        spans = [m.span() for m in _WORD.finditer(_fold(self.texts[i]).lower())]
        if not spans:
            return 0, 0
        return spans[min(ws, len(spans) - 1)][0], spans[min(we, len(spans)) - 1][1]

    # ------------------------------------------------------------------ public
    def locate(self, quote: str, *, fuzzy: bool = True, min_confidence: float = MIN_CONFIDENCE) -> QuoteMatch:
        q = quote.strip().strip('"').strip()
        m = QuoteMatch(quote=quote)
        if not q:
            return m
        qw = _words(q)
        parts = [p for p in _ELLIPSIS.split(q) if p.strip()]
        pool = self._candidates(qw, top=len(self.ids)) if qw else range(len(self.ids))
        steps: list[tuple[str, float, Any]] = [
            ("exact", 1.0, lambda: self._exact(q)),
            ("normalized", 0.98, lambda: self._normalized(q, pool)),
        ]
        if len(parts) > 1:
            steps.append(("ellipsis", 0.95, lambda: self._ellipsis(parts, pool)))
        for method, conf, run in steps:
            hits = run()
            if hits:
                return self._finish(m, method, [(conf, i, a, b) for i, a, b in hits])
        # quote across two neighbouring clauses, word for word
        if qw:
            nq = _norm(q)[0]
            for i in self._candidates(qw, top=12):
                for j in (i - 1, i):
                    if j < 0 or j + 1 >= len(self.ids):
                        continue
                    na, nb = self.norm[j][0], self.norm[j + 1][0]
                    joined = na + " " + nb
                    k = joined.find(nq)
                    if k >= 0 and k < len(na) and k + len(nq) > len(na) + 1:
                        ia, ib = self.norm[j][1], self.norm[j + 1][1]
                        end = ib[k + len(nq) - len(na) - 2]
                        return self._finish(m, "normalized", [(0.97, j, ia[k], end + 1)], span_next=True)
        if not fuzzy or not qw:
            return m
        scored = []
        for i in self._candidates(qw):
            r, ws, we = self._best_window(qw, self.words[i])
            scored.append((r, i, ws, we, False))
            if i + 1 < len(self.ids) and r < min_confidence:  # maybe it runs into the next clause
                cw = self.words[i] + self.words[i + 1]
                r2, ws2, we2 = self._best_window(qw, cw)
                if r2 > r + 0.05 and ws2 < len(self.words[i]) < we2:
                    scored.append((r2, i, ws2, we2, True))
        scored.sort(key=lambda x: (-x[0], x[1]))
        if not scored or scored[0][0] < min_confidence:
            if scored:
                m.alternatives = [{"clause_id": self.ids[i], "confidence": round(r, 4)} for r, i, *_ in scored[:3]]
            return m
        r, i, ws, we, spans = scored[0]
        if spans:
            n0 = len(self.words[i])
            a, _ = self._char_span(i, ws, ws + 1)
            _, b = self._char_span(i + 1, we - n0 - 1, we - n0)
            return self._finish(m, "fuzzy", [(round(r, 4), i, a, b)], span_next=True)
        hits = [(round(rr, 4), ii, *self._char_span(ii, a, b)) for rr, ii, a, b, sp in scored if not sp]
        return self._finish(m, "fuzzy", hits)

    def _finish(self, m: QuoteMatch, method: str, hits: list[tuple[float, int, int, int]], span_next: bool = False) -> QuoteMatch:
        hits = sorted(hits, key=lambda h: (-h[0], h[1]))
        conf, i, a, b = hits[0]
        m.method, m.confidence, m.start, m.end = method, float(conf), int(a), int(b)
        m.clause_id = self.ids[i]
        m.clause_ids = [self.ids[i], self.ids[i + 1]] if span_next else [self.ids[i]]
        if span_next:
            m.matched_text = self.texts[i][a:] + " " + self.texts[i + 1][:b]
        else:
            m.matched_text = self.texts[i][a:b]
        ties = [h for h in hits[1:] if h[0] >= conf - AMBIGUOUS_WITHIN and h[1] != i]
        if ties:
            m.ambiguous = True
            m.alternatives = [{"clause_id": self.ids[h[1]], "confidence": float(h[0])} for h in ties[:5]]
        return m


def locate(quote: str, corpus: Any, *, fuzzy: bool = True, min_confidence: float = MIN_CONFIDENCE) -> QuoteMatch:
    """Which clause of `corpus` a quoted passage comes from. For many quotes build a
    `QuoteIndex` once, or call `resolve`."""
    idx = corpus if isinstance(corpus, QuoteIndex) else QuoteIndex(corpus)
    return idx.locate(quote, fuzzy=fuzzy, min_confidence=min_confidence)


def quote_column(df: pl.DataFrame) -> str | None:
    cols = {c.lower(): c for c in df.columns}
    return next((cols[c] for c in _QUOTE_COLS if c in cols), None)


def resolve(links: Any, corpus: Any, *, quote_col: str | None = None, source_col: str | None = None,
            fuzzy: bool = True, min_confidence: float = MIN_CONFIDENCE, output: str = "full") -> pl.DataFrame:
    """Turn (source_id, quote) rows into (source_id, target_id) rows.

    links: a table (or CSV/JSON/Parquet path) with a source column and a quote column
        (quote, quote_text, quoted_text, evidence_text, evidence, target_text, passage, excerpt).
        Other columns (score, label, ...) are kept.
    Returns one row per input row: source_id, quote, target_id (None when not found),
        target_ids (both ids when the quote spans two clauses), method, confidence, start,
        end, ambiguous, alternatives, reason. With output="reasons" the confidence is dropped.
    """
    from .io import _read_table

    df = links if isinstance(links, pl.DataFrame) else _read_table(__import__("pathlib").Path(links))
    qc = quote_col or quote_column(df)
    cols = {c.lower(): c for c in df.columns}
    sc = source_col or next((cols[c] for c in _SOURCE_COLS if c in cols), None)
    if qc is None or sc is None:
        raise ValueError(f"links need a source column and a quote column ({', '.join(_QUOTE_COLS)}); got {df.columns}")
    idx = corpus if isinstance(corpus, QuoteIndex) else QuoteIndex(corpus)
    rows = []
    cache: dict[str, QuoteMatch] = {}
    for r in df.iter_rows(named=True):
        q = str(r[qc] or "")
        m = cache.get(q) or idx.locate(q, fuzzy=fuzzy, min_confidence=min_confidence)
        cache[q] = m
        rows.append({
            "source_id": None if r[sc] is None else str(r[sc]), "quote": q, "target_id": m.clause_id,
            "target_ids": "; ".join(m.clause_ids), "method": m.method, "confidence": m.confidence if m.found else None,
            "start": m.start, "end": m.end, "ambiguous": m.ambiguous,
            "alternatives": "; ".join(a["clause_id"] for a in m.alternatives), "reason": m.reason(),
            **{k: v for k, v in r.items() if k not in (qc, sc)},
        })
    schema = {"source_id": pl.String, "quote": pl.String, "target_id": pl.String, "target_ids": pl.String,
              "method": pl.String, "confidence": pl.Float64, "start": pl.Int64, "end": pl.Int64,
              "ambiguous": pl.Boolean, "alternatives": pl.String, "reason": pl.String}
    out = pl.DataFrame(rows, schema_overrides=schema, infer_schema_length=None) if rows else pl.DataFrame(schema=schema)
    if output == "reasons":
        out = out.drop("confidence")
    return out


def to_mapping(resolved: pl.DataFrame) -> pl.DataFrame:
    """Resolved quotes as mapping rows (source_id, target_id + kept columns); a quote that spans
    two clauses links to both; quotes that were not found are dropped."""
    keep = [c for c in resolved.columns if c not in ("quote", "target_id", "method", "confidence", "start", "end",
                                                      "ambiguous", "alternatives", "reason", "target_ids")]
    return (resolved.filter(pl.col("target_id").is_not_null())
            .with_columns(pl.col("target_ids").str.split("; ").alias("target_id"))
            .explode("target_id").select(*keep[:1], "target_id", *keep[1:]))
