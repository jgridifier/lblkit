"""lblkit's tools for AI agents: one registry, three ways in (Python, CLI, MCP).

    from lblkit.agent import call, tool_schemas
    call("audit_mapping", {"source": "eu.md", "target": "us.md", "mapping": "map.csv"})
    tool_schemas("anthropic")   # or "openai", "mcp": definitions to hand to a model

Every tool is read-only and deterministic, takes JSON arguments and returns JSON. On a
problem it returns an `lblkit.error/v1` document (code, message, hint) instead of raising, so
the model sees what to change. Results are compact by default (no `evidence`, at most `limit`
findings, an even share per kind, `truncated` says what was left out) and each finding carries
`next`: the follow-up calls that check or fix it, with their arguments filled in.

Corpora can be a path (any format `lblkit split` reads), an object {clause_id: text}, or a
list of strings. A mapping can be a path, a list of [source_id, target_id] pairs, or a list of
objects with source_id / target_id. A `Workspace` caches loaded corpora and audits, so
explain_link after audit_mapping does not redo the audit.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import polars as pl

from ..errors import LblkitError, error_doc
from . import guide

# ----------------------------------------------------------------------------- argument shapes
_CORPUS = {
    "description": "Path to a document, folder or clause table; or {clause_id: text}; or a list of texts.",
    "anyOf": [{"type": "string"}, {"type": "object", "additionalProperties": {"type": "string"}},
              {"type": "array", "items": {"type": "string"}}],
}
_MAPPING = {
    "description": "Path to a links table (source_id, target_id columns), or a list of [source_id, target_id].",
    "anyOf": [{"type": "string"}, {"type": "array", "items": {"anyOf": [
        {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2},
        {"type": "object", "properties": {"source_id": {"type": "string"}, "target_id": {"type": "string"}},
         "required": ["source_id", "target_id"]}]}}],
}
_LIMIT = {"type": "integer", "minimum": 1, "default": 20, "description": "Most findings to return."}
_OUTPUT = {"enum": ["compact", "reasons", "full"], "default": "compact",
           "description": "reasons: no numbers, safe to quote; full: adds evidence (large)."}
_SID = {"type": "string", "description": "Source clause id."}
_TID = {"type": "string", "description": "Target clause id."}
_TRIPLE = {"source": _CORPUS, "target": _CORPUS, "mapping": _MAPPING}


def _obj(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    run: Callable[["Workspace", dict[str, Any]], Any]
    title: str = ""


# ----------------------------------------------------------------------------- workspace
class Workspace:
    """Resolves paths, loads corpora and mappings once, and caches audits.

    root     relative paths are read from here (default: the current directory)
    confine  refuse paths outside root (the MCP server turns this on by default)
    """

    def __init__(self, root: str | Path | None = None, *, confine: bool = False, cache_size: int = 8,
                 cache_dir: str | Path | None = None) -> None:
        self.root = Path(root or os.getcwd()).resolve()
        self.confine = confine
        # cache_dir: also keep audits on disk, so separate `lblkit call` processes reuse them. Keys hold
        # each file's path, size and modification time and the lblkit version, so an edit is a new key.
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else None
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._shown_warnings: set[str] = set()
        self._size = cache_size

    # paths --------------------------------------------------------------
    def path(self, p: str) -> Path:
        q = Path(os.path.expanduser(p))
        q = (q if q.is_absolute() else self.root / q).resolve()
        if self.confine and self.root not in q.parents and q != self.root:
            raise LblkitError(f"{p} is outside the folder this server may read ({self.root}).",
                              code="bad_input", hint="Use a path inside that folder, or start the server with --root.")
        if not q.exists():
            raise LblkitError(f"No such file or folder: {p} (looked in {self.root}).", code="input_not_found",
                              hint="Paths are relative to the server's root folder; call list_files to see what is there.")
        return q

    def _key(self, *parts: Any) -> str:
        def norm(x: Any) -> Any:
            if isinstance(x, str) and not x.startswith("{"):
                try:
                    q = self.path(x)
                    st = q.stat()
                    return f"{q}:{st.st_mtime_ns}:{st.st_size}"
                except LblkitError:
                    return x
            return x

        raw = json.dumps([norm(p) for p in parts], sort_keys=True, default=str, ensure_ascii=False)
        return hashlib.sha1(raw.encode()).hexdigest()

    def _memo(self, key: str, make: Callable[[], Any], disk: bool = False) -> Any:
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        val = self._disk_get(key) if disk else None
        if val is None:
            val = make()
            if disk:
                self._disk_put(key, val)
        self._cache[key] = val
        if len(self._cache) > self._size:
            self._cache.popitem(last=False)
        return val

    _DISK_KEEP = 64  # newest files kept in cache_dir

    def _disk_file(self, key: str) -> Path | None:
        from .. import __version__

        return self.cache_dir / f"{key}-{__version__}.pkl" if self.cache_dir else None

    def _disk_get(self, key: str) -> Any:
        import pickle

        f = self._disk_file(key)
        if f is None or not f.exists():
            return None
        try:
            with f.open("rb") as fh:
                val = pickle.load(fh)  # noqa: S301  files this workspace wrote, in the user's own cache folder
            os.utime(f)
            return val
        except Exception:  # noqa: BLE001  a broken cache file is just a miss
            return None

    def _disk_put(self, key: str, val: Any) -> None:
        import pickle
        import tempfile

        f = self._disk_file(key)
        if f is None:
            return
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("wb", dir=f.parent, delete=False, suffix=".tmp") as tmp:
                pickle.dump(val, tmp, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp.name, f)
            old = sorted(f.parent.glob("*.pkl"), key=lambda p: p.stat().st_mtime, reverse=True)[self._DISK_KEEP:]
            for p in old:
                p.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001  caching is best effort
            pass

    # inputs -------------------------------------------------------------
    def corpus(self, x: Any, doc_id: str) -> pl.DataFrame:
        from ..io import load_corpus

        def make() -> pl.DataFrame:
            if isinstance(x, str):
                return load_corpus(self.path(x))
            if isinstance(x, dict):
                ids = [str(k) for k in x]
                return pl.DataFrame({"clause_id": [i if ":" in i else f"{doc_id}:{i}" for i in ids],
                                     "text": [str(v) for v in x.values()]})
            if isinstance(x, list) and all(isinstance(v, str) for v in x):
                return pl.DataFrame({"clause_id": [f"{doc_id}:{i + 1}" for i in range(len(x))], "text": x})
            raise LblkitError(f"{doc_id} must be a path, an object {{clause_id: text}} or a list of strings.",
                              code="bad_input")

        df = self._memo(self._key("corpus", x, doc_id), make)
        if df.height == 0:
            raise LblkitError(f"The {doc_id} corpus has no clauses.", code="bad_input",
                              hint="Check the file; `lblkit split FILE` shows what lblkit reads from it.")
        return df

    def mapping(self, x: Any, src: pl.DataFrame, tgt: pl.DataFrame, warnings: list[str]) -> pl.DataFrame:
        from ..io import load_mapping, reconcile_ids

        if isinstance(x, str):
            m = load_mapping(self.path(x))
        elif isinstance(x, list):
            rows = [(r[0], r[1]) if isinstance(r, (list, tuple)) else (r.get("source_id"), r.get("target_id")) for r in x]
            m = load_mapping(pl.DataFrame({"source_id": [str(a) for a, _ in rows], "target_id": [str(b) for _, b in rows]}))
        else:
            raise LblkitError("mapping must be a path or a list of [source_id, target_id] pairs.", code="bad_mapping")
        return reconcile_ids(m, src["clause_id"].to_list(), tgt["clause_id"].to_list(), warnings)

    def triple(self, a: dict[str, Any]) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, list[str]]:
        warnings: list[str] = []
        src, tgt = self.corpus(a["source"], "source"), self.corpus(a["target"], "target")
        return src, tgt, self.mapping(a["mapping"], src, tgt, warnings), warnings

    def audit(self, a: dict[str, Any]) -> Any:
        from ..gaps import audit

        checks = a.get("checks")

        def make() -> Any:
            src, tgt, m, w = self.triple(a)
            res = audit(src, tgt, m, **({"checks": checks} if checks else {}))
            res.warnings[:0] = w
            res._frames = (src, tgt, m)  # type: ignore[attr-defined]
            return res

        return self._memo(self._key("audit", a["source"], a["target"], a["mapping"], checks), make, disk=True)


# ----------------------------------------------------------------------------- helpers
def _snippet(text: str, n: int = 300, around: list[str] | None = None) -> str:
    """The first n characters, or, with `around`, a window that reaches the latest first match."""
    text = " ".join(str(text).split())
    if len(text) <= n:
        return text
    if around:
        low = text.lower()
        hits = [m.start() for w in around for m in [re.search(r"(?:^|\W)" + re.escape(w.lower()), low)] if m]
        if hits and max(hits) > n // 2:  # show the word that appears last, so every word is in view once
            start = max(0, max(hits) - n // 3)
            body = text[start:start + n - 2].strip()
            return "…" + body + ("…" if start + n - 2 < len(text) else "")
    return text[: n - 1].rstrip() + "…"


def _texts(*frames: pl.DataFrame) -> dict[str, str]:
    out: dict[str, str] = {}
    for df in frames:
        out.update(dict(zip(df["clause_id"].to_list(), df["text"].to_list())))
    return out


def _headings(*frames: pl.DataFrame) -> dict[str, str]:
    """Section heading per clause: list items like "(e) other." mean little without it."""
    out: dict[str, str] = {}
    for df in frames:
        if "heading" in df.columns:
            out.update({k: v for k, v in zip(df["clause_id"].to_list(), df["heading"].to_list()) if v})
    return out


def _clause(cid: str, tx: dict[str, str], hd: dict[str, str], n: int = 300,
            around: list[str] | None = None) -> dict[str, str]:
    d = {"clause_id": cid, "text": _snippet(tx.get(cid, ""), n, around)}
    if cid in hd:
        d["heading"] = _snippet(hd[cid], 120)
    return d


def _resolve_id(cid: str, df: pl.DataFrame, side: str) -> str:
    """The corpus id an agent meant: exact, or ignoring case, spaces, quote marks or the document prefix."""
    from ..io import _IdIndex

    idx = _IdIndex(df["clause_id"].to_list())
    hit, why = idx.resolve(cid)
    if hit is None:
        near = idx.near(cid)
        raise LblkitError(f"No {side} clause with id {cid!r}" + (" (several match)" if why == "ambiguous" else "") + ".",
                          code="bad_input",
                          hint=f"Closest ids: {near}." if near else "Call get_clauses to list the ids.")
    return hit


def _fill_next(d: dict[str, Any], a: dict[str, Any]) -> None:
    """Put the call's own corpus and mapping arguments into each `next` call, so it runs as is."""
    base = {k: a[k] for k in ("source", "target", "mapping") if k in a and isinstance(a[k], str)}
    for f in d.get("findings", []):
        steps = []
        for step in f.get("next", []):
            args = dict(step["args"])
            if step["tool"] == "get_clauses":
                side = args.pop("side", "source")
                if side not in base:
                    continue
                args = {"corpus": base[side], **args}
            elif len(base) == 3:
                args = {**base, **args}
            else:  # needs a mapping this call did not have, or inline corpora we will not repeat
                continue
            steps.append({**step, "args": args})
        if steps:
            f["next"] = steps
        else:
            f.pop("next", None)


_MAX_IDS = 10


def _small(v: Any) -> bool:
    if isinstance(v, (str, int, float, bool)) or v is None:
        return True
    if isinstance(v, dict):
        return len(v) <= 12 and all(isinstance(x, (str, int, float, bool)) or x is None for x in v.values())
    return False


def _result(res: Any, a: dict[str, Any], frames: tuple[pl.DataFrame, ...] = ()) -> dict[str, Any]:
    out = a.get("output", "compact")
    d = res.to_dict(output=out, limit=a.get("limit", 20))
    named = {k: (a[k] if isinstance(a[k], str) else f"{len(a[k])} items given inline")
             for k in ("source", "target", "mapping") if k in a and a[k] is not None}
    if named:  # the files the caller passed, not "DataFrame"
        d["inputs"] = {**(d.get("inputs") or {}), **named}
    if getattr(res, "_filtered", None):
        d["filtered"] = res._filtered
    for i, f in enumerate(d["findings"], 1):
        f["rank"] = i  # reasons output has no score, so keep the order explicit
        if out != "full":  # a thin region can name 100+ clauses: keep the first few and the count
            for side in ("source", "target"):
                ids = f.get(side) or []
                if len(ids) > _MAX_IDS:
                    f[side] = ids[:_MAX_IDS]
                    f[f"{side}_count"] = len(ids)
    if out != "full":
        # counts and headline numbers only: fitted weights, intervals and timings cost tokens
        d["summary"] = {k: v for k, v in d["summary"].items() if _small(v) and k not in ("seconds",)}
        d["params"] = {k: v for k, v in (d.get("params") or {}).items() if _small(v)}  # the schema requires it
    if out == "compact":
        _fill_next(d, a)
    if a.get("with_text") and frames:
        tx, hd = _texts(*frames), _headings(*frames)
        ids = {i for f in d["findings"] for i in f.get("source", []) + f.get("target", [])}
        d["clauses"] = [_clause(i, tx, hd) for i in sorted(ids) if i in tx]
    return d


def _min_sev(res: Any, a: dict[str, Any]) -> Any:
    from ..schema import _SEV_RANK

    kinds, sev = a.get("kinds"), a.get("min_severity")
    if a.get("focus") == "review" and not kinds:
        kinds = ["conflict", "weak_link", "uncovered", "inconsistent_coverage"]
    before = len(res.findings)
    if kinds:
        res.findings = [f for f in res.findings if f.kind in set(kinds)]
    if sev:
        res.findings = [f for f in res.findings if _SEV_RANK[f.severity] <= _SEV_RANK[sev]]
    if len(res.findings) < before:  # say what the filter hid, or a short list reads as all there is
        res._filtered = {"left_out": before - len(res.findings),  # type: ignore[attr-defined]
                         "by": {k: v for k, v in (("kinds", kinds), ("min_severity", sev)) if v},
                         "note": "findings the filter left out; the summary counts all findings"}
    return res


# ----------------------------------------------------------------------------- tools
def _audit_mapping(ws: Workspace, a: dict[str, Any]) -> dict[str, Any]:
    import copy

    res = copy.copy(ws.audit(a))
    res.findings = list(res.findings)
    _min_sev(res, a)
    return _result(res, a, res._frames[:2])


def _explain_link(ws: Workspace, a: dict[str, Any]) -> dict[str, Any]:
    from ..explain import explain
    from ..gaps.natlog import compare_text

    res = ws.audit(a)
    src, tgt, m = res._frames
    tx = _texts(src, tgt)
    s = _resolve_id(a["source_id"], src, "source")
    t = _resolve_id(a["target_id"], tgt, "target")
    hd = _headings(src, tgt)
    out: dict[str, Any] = {"source": _clause(s, tx, hd, 600), "target": _clause(t, tx, hd, 600)}
    linked = m.filter((pl.col("source_id") == s) & (pl.col("target_id") == t)).height > 0
    out["in_mapping"] = linked
    hypothetical = False
    if not linked:  # score it as if it were added, on the same scale as the mapping's links
        added = pl.concat([m.select("source_id", "target_id"),
                           pl.DataFrame({"source_id": [s], "target_id": [t]})])
        res = ws.audit({**a, "mapping": [[x, y] for x, y in added.iter_rows()]})
        hypothetical = True
    pair = compare_text(tx[s], tx[t], output="reasons" if a.get("output") == "reasons" else "full")
    out["pair_verdict"] = {k: pair[k] for k in ("verdict", "olir", "reasons", "missing", "extra") if k in pair}
    if res is not None:
        ex = explain(res)
        loc = ex.local(s, t)
        flagged = bool(loc.get("flagged"))
        out["link_check"] = ("likely wrong link: weak support for this pair" if flagged
                             else "no sign of a wrong link") + (" (if it were added to the mapping)" if hypothetical else "")
        out["score"] = {"value": round(loc["score"], 3), "typical": round(loc["typical"], 3),
                        "threshold": round(loc["threshold"], 3) if loc.get("threshold") is not None else None,
                        "scale": loc.get("scale"), "flagged": flagged,
                        "meaning": "higher = more likely a wrong link; flagged above the threshold",
                        "sentence": loc.get("sentence")}
        out["pushes"] = [{"clue": st["label"], "push": round(st["push"], 3)} for st in loc.get("steps", [])]
        cf = ex.counterfactual(s, t)
        out["to_pass"] = [o["change"] for o in cf.get("options", [])]
        terms = ex.terms(s, t, top=6)
        out["shared_terms"] = [x["term"] for x in terms.get("shared", [])]
        out["missing_terms"] = [x["term"] for x in terms.get("missing", [])]
    if linked:
        tp = _transport(ws, a, s, t)
        if tp:
            out["transport"] = tp
            flagged_here = "likely wrong" in str(out.get("link_check", ""))
            def pct(x: float) -> str:
                return f"{x:.1%}" if x < 0.1 else f"{x:.0%}"

            where = (f"{tp['links_receiving_less']:.0%} of the mapping's links get less of their fair share than this "
                     f"one does (it gets {pct(tp['fair_share_received'])}, the median link "
                     f"{pct(tp['typical_fair_share'])})")
            if tp["doubts_link"] and flagged_here:
                out["second_opinion"] = f"Both checks doubt this link. In the transport plan, only {where}."
            elif tp["doubts_link"]:
                out["second_opinion"] = (f"The audit's check passes this link, but in the transport plan only {where}. "
                                         "Read both texts before relying on it.")
            elif flagged_here:
                out["second_opinion"] = (f"The transport plan does not single this link out: {where}. The doubt "
                                         "rests on the audit's check alone.")
            else:
                out["second_opinion"] = f"The transport plan does not single this link out either: {where}."
    if hypothetical:
        out["note"] = "This pair is not in the mapping; its score is what it would get if it were added."
    if a.get("output") == "reasons":
        if "transport" in out:
            out["transport"] = {k: out["transport"][k] for k in ("reason", "doubts_link", "note") if k in out["transport"]}
        out.pop("score", None)
        out.pop("pushes", None)
    return out


def _transport(ws: Workspace, a: dict[str, Any], s: str, t: str) -> dict[str, Any] | None:
    """How the transport plan treats a mapped link: its share of the source's mass, the unlinked
    target that competes hardest for it, and which clue (wording, the mapping's structure,
    competition for targets) tips the mass. Cached per corpus pair, like the audit."""
    from ..ot.explain import explain_links

    def make() -> pl.DataFrame | None:
        src, tgt, m, _ = ws.triple(a)
        try:
            return explain_links(src, tgt, m)
        except (ValueError, MemoryError):
            return None

    df = ws._memo(ws._key("ot_explain", a["source"], a["target"], a["mapping"]), make, disk=True)
    if df is None or "reason" not in df.columns:
        return None
    row = df.filter((pl.col("source_id") == s) & (pl.col("target_id") == t))
    if row.height == 0:
        return None
    r = row.row(0, named=True)
    got = r["share"] / r["fair"] * r["sent"]
    all_got = (df["share"] / df["fair"] * df["sent"]).to_numpy()
    below = float((all_got < got).mean()) if len(all_got) else 0.0
    rival = r["rival_share"] / max(r["share"], 1e-300)
    med = float(np.median(all_got)) if len(all_got) else 1.0
    return {
        "reason": r["reason"],
        "fair_share_received": round(float(min(got, 9.99)), 3),
        "typical_fair_share": round(float(min(np.median(all_got), 9.99)), 3) if len(all_got) else None,
        "links_receiving_less": round(below, 3),
        # a second opinion that does not reuse the audit's score: the plan puts this link in the bottom
        # quarter of the mapping's links by mass received (rule set before measuring it, Dec 21)
        "doubts_link": bool(below < 0.25),
        **({"note": (f"In this mapping the plan gives most links little of their fair share (the median "
                     f"link gets {med:.1%}), so a low share or a large 'times more' on its own says little; "
                     "links_receiving_less is the comparison that counts.")} if med < 0.25 else {}),
        "rival": {"target_id": r["rival_id"], "times_more": round(float(min(rival, 1e6)), 2)},
        "clues": {p: round(float(r[f"d_{p}"]), 3) for p in ("text", "structure", "demand")},
        "score": round(float(r["score"]), 3),
        "score_without": {p: round(float(r[f"score_without_{p}"]), 3) for p in ("text", "structure", "demand")},
        "meaning": ("The optimal transport view of the mapping: a link that gets well under its fair share "
                    "of the source's mass, compared with typical_fair_share for this mapping, is one the plan would rather "
                    "spend elsewhere. links_receiving_less is the fraction of mapped links that get less. clues are log-odds "
                    "(nats) for this target over the rival; positive favours this link. score is 0 when the "
                    "link gets its full share, 1 when it gets none; score_without drops one clue."),
    }


def _explain_gap(ws: Workspace, a: dict[str, Any]) -> dict[str, Any]:
    from ..explain import explain

    res = ws.audit(a)
    src, tgt, m = res._frames
    s = _resolve_id(a["source_id"], src, "source")
    tx = _texts(src, tgt)
    g = explain(res).gap(s, top=a.get("k", 3))
    hd = _headings(src, tgt)
    out = {"source": _clause(s, tx, hd, 600), "verdict": g.get("verdict"),
           "linked_targets": [_clause(t, tx, hd, 240) for t in m.filter(pl.col("source_id") == s)["target_id"].to_list()],
           "candidates": [{**_clause(c["target_id"], tx, hd, 240), "shared_words": c.get("shared", [])}
                          for c in g.get("candidates", [])]}
    out["next"] = [{"tool": "suggest_targets", "args": {k: a[k] for k in ("source", "target", "mapping")} | {"source_ids": [s]},
                    "why": "candidates ranked with what the mapping's links teach"}] if isinstance(a["source"], str) else []
    return out


def _suggest_targets(ws: Workspace, a: dict[str, Any]) -> dict[str, Any]:
    from ..gaps import suggest

    src, tgt, m, w = ws.triple(a)
    k = a.get("k", 5)
    if a.get("source_ids"):
        a = {**a, "source_ids": [_resolve_id(x, src, "source") for x in a["source_ids"]]}
    sug = suggest(src, tgt, m, sources=a.get("source_ids"), k=k)
    tx, hd = _texts(tgt), _headings(tgt)
    rows = sug.candidates.sort(["source_id", "rank"]).to_dicts()
    by: dict[str, list[dict[str, Any]]] = {}
    nbw = float(getattr(sug, "neighbour_weight", 0.0) or 0.0)
    for r in rows:
        cand = {**_clause(r["target_id"], tx, hd, 200), "rank": r["rank"], "score": round(float(r["score"]), 3),
                "already_linked": r.get("linked", False)}
        if nbw > 0 and hasattr(sug, "neighbours"):
            votes = sug.neighbours(r["source_id"], r["target_id"], top=3)
            if votes:  # linked look-alike source clauses that already point at this target
                cand["linked_lookalikes"] = [v.get("source_id") for v in votes if v.get("source_id")]
        by.setdefault(r["source_id"], []).append(cand)
    limit = a.get("limit", 20)
    order = a.get("source_ids") or list(dict.fromkeys(r["source_id"] for r in rows))
    for cands in by.values():  # how far the top candidate stands above the next one
        if len(cands) >= 2:
            cands[0]["lead_over_next"] = round(cands[0]["score"] - cands[1]["score"], 3)
    items = [(sid, by[sid]) for sid in order if sid in by] + [(k, v) for k, v in by.items() if k not in set(order)]
    out = {"suggestions": [{"source_id": s, "candidates": c} for s, c in items[:limit]], "warnings": w,
           "blend": {"text": round(1 - float(sug.weight) - nbw, 2), "word_bridge": round(float(sug.weight), 2),
                     "linked_lookalikes": round(nbw, 2)},
           "note": "Ranked by text similarity blended with words the mapping's own links pair up and with the "
                   "targets of linked look-alike source clauses (linked_lookalikes on a candidate names them); "
                   "blend gives the weights, chosen by cross-validation on the mapping's own links. score is "
                   "standardised over all targets for that source, so the top candidate nearly always scores high "
                   "(5 to 10 is common even when nothing fits): a high score alone does not mean a match. "
                   "lead_over_next (top candidate only) helps a little: when links were held out of real mappings, "
                   "the top candidate was right for about half of sources with a lead of 1 or more and about a "
                   "quarter below it (CFTC-EU margin; on NIST 800-171 to 800-53 it was right every time). A "
                   "candidate is a lead to read, not a verified link; check it with explain_link."}
    if len(items) > limit:
        out["truncated"] = {"shown": limit, "total": len(items)}
    return out


def _compare_pair(ws: Workspace, a: dict[str, Any]) -> dict[str, Any]:
    from ..gaps.natlog import compare_text

    return compare_text(a["source_text"], a["target_text"], output=a.get("output", "reasons") if a.get("output") != "compact" else "reasons")


def _locate_quote(ws: Workspace, a: dict[str, Any]) -> dict[str, Any]:
    from dataclasses import asdict

    from ..quotes import locate

    df = ws.corpus(a["corpus"], "corpus")
    m = locate(a["quote"], df, min_confidence=a.get("min_confidence", 0.7))
    d = asdict(m)
    d["found"] = m.found
    d["reason"] = m.reason()
    return d


def _get_clauses(ws: Workspace, a: dict[str, Any]) -> dict[str, Any]:
    df = ws.corpus(a["corpus"], "corpus")
    total = df.height
    if a.get("ids"):
        want = list(a["ids"])
        from ..io import _IdIndex

        idx = _IdIndex(df["clause_id"].to_list())
        resolved = {i: idx.resolve(i)[0] for i in want}
        df = df.filter(pl.col("clause_id").is_in([r for r in resolved.values() if r]))
        missing = [i for i, r in resolved.items() if r is None]
    else:
        missing = []
    if a.get("query"):
        import re

        hay = pl.concat_str([pl.col("clause_id"), pl.col("text")]
                            + ([pl.col("heading").fill_null("")] if "heading" in df.columns else []),
                            separator=" ").str.to_lowercase()
        words = a["query"].lower().split()
        hits = pl.lit(0)
        for word in words:  # every word must start a word somewhere in the id, heading or text
            pat = r"(?:^|\W)" + re.escape(word)
            df = df.filter(hay.str.contains(pat))
            hits = hits + hay.str.count_matches(pat)
        # most mentions first, then document order
        df = df.with_columns(_hits=hits, _ord=pl.int_range(pl.len())).sort(["_hits", "_ord"],
                                                                         descending=[True, False]).drop("_hits", "_ord")
    off, lim = a.get("offset", 0), a.get("limit", 50)
    n = df.height
    page = df.slice(off, lim)
    chars = a.get("max_chars", 400)
    out: dict[str, Any] = {"total_in_corpus": total, "matched": n, "offset": off,
                           "clauses": [_clause(cid, _texts(page), _headings(page), chars,
                                               a["query"].split() if a.get("query") else None)
                                       for cid in page["clause_id"].to_list()]}
    if missing:
        out["not_found"] = missing
    if off + lim < n:
        out["next_offset"] = off + lim
    return out


def _compare_corpora(ws: Workspace, a: dict[str, Any]) -> dict[str, Any]:
    method = a.get("method", "twosample")
    src, tgt = ws.corpus(a["source"], "source"), ws.corpus(a["target"], "target")
    w: list[str] = []
    m = ws.mapping(a["mapping"], src, tgt, w) if a.get("mapping") is not None else None
    if method == "ot":
        from ..ot import align

        res = align(src, tgt, m, keep_alignment=False)
        if m is None:  # nothing to calibrate against: every clause comes back as an untested info finding
            w.append("method=ot without a mapping only ranks clauses by how much of their mass finds no "
                     f"counterpart; all {len(res.findings)} findings are untested (info), and short list items "
                     "often rank first. Read the top few as leads, or pass a mapping (OT then tests its gaps), or "
                     "use method=twosample for tested, topic-level answers.")
    else:
        from ..twosample import compare

        res = compare(src, tgt, a_name="source", b_name="target", mapping=m,
                      near_q=0.25)  # near misses as info findings, so "0 flagged" still leaves places to read
    res.warnings[:0] = w
    return _result(_min_sev(res, a), a, (src, tgt))


def _calibrate_links(ws: Workspace, a: dict[str, Any]) -> dict[str, Any]:
    from ..calib import calibrate

    src, tgt, m, w = ws.triple(a)
    res = calibrate(src, tgt, m)
    res.warnings[:0] = w
    return _result(_min_sev(res, a), a, (src, tgt))


def _redline(ws: Workspace, a: dict[str, Any]) -> dict[str, Any]:
    from ..redline import compare

    def arg(x: Any) -> Any:
        return ws.path(x) if isinstance(x, str) else x

    res = compare(arg(a["old"]), arg(a["new"]), include_editorial=a.get("include_editorial", False))
    d = _result(_min_sev(res, a), a)
    # redline reads each version its own way (ids like "old:(c)(1)#2"); give each finding the clause id
    # that get_clauses and the other tools use for the same text, and the text itself on request
    ev = {f.id: f.evidence for f in res.findings}
    idx = {side: _clause_index(ws.corpus(a[side], side)) for side in ("old", "new")}
    for f in d["findings"]:
        e = ev.get(f.get("id"), {})
        for side in ("old", "new"):
            text = e.get(f"{side}_text")
            if not text:
                continue
            cid = _match_clause(text, e.get(f"{side}_path") or "", idx[side])
            if cid:
                f[f"{side}_clause_id"] = cid
            if a.get("with_text"):
                f[f"{side}_text"] = _snippet(text, 500)
        cid = f.get("new_clause_id") or f.get("old_clause_id")
        label = (e.get("new_path") or e.get("old_path") or "") + ":"
        if cid and isinstance(f.get("reason"), str) and f["reason"].startswith(label):
            f["reason"] = cid.split(":", 1)[-1] + f["reason"][len(label) - 1:]  # "§ 23.157(c)(1): ..." not "(c)(1): ..."
    return d


def _clause_key(text: str, n: int | None = None) -> str:
    t = re.sub(r"^\s*(\([0-9a-zA-Z]{1,6}\)\s*|[0-9a-zA-Z]{1,4}[.)]\s+)+", "", text)
    w = re.findall(r"[a-z0-9]+", t.lower())
    return " ".join(w[:n] if n else w)


def _clause_index(df: pl.DataFrame) -> dict[str, dict[str, list[str]]]:
    full: dict[str, list[str]] = {}
    head: dict[str, list[str]] = {}
    for cid, t in zip(df["clause_id"].to_list(), df["text"].to_list()):
        full.setdefault(_clause_key(t), []).append(cid)
        head.setdefault(_clause_key(t, 14), []).append(cid)
    return {"full": full, "head": head}


def _match_clause(text: str, path: str, idx: dict[str, dict[str, list[str]]]) -> str | None:
    """The corpus clause with the same text (or, failing that, the same first 14 words), preferring
    one whose id ends with the redline path's last label; None when it stays ambiguous."""
    for hits in (idx["full"].get(_clause_key(text), []), idx["head"].get(_clause_key(text, 14), [])):
        if len(hits) == 1:
            return hits[0]
        if hits:
            tail = re.findall(r"\([^)]*\)", path)
            for k in range(len(tail), 0, -1):
                suffix = "".join(tail[-k:])
                fit = [h for h in hits if h.endswith(suffix)]
                if len(fit) == 1:
                    return fit[0]
            return None
    return None


def _plan_arg(ws: Workspace, x: Any) -> Any:
    """A plan is a path, raw text (it has a line break), a list of section texts, or {id: text}."""
    if isinstance(x, dict):
        x = list(x.values())
    if isinstance(x, list):
        return "\n\n".join(str(v) for v in x)
    if isinstance(x, str) and "\n" not in x:
        return str(ws.path(x))
    return x


def _compare_plans(ws: Workspace, a: dict[str, Any]) -> dict[str, Any]:
    from ..recovery import compare
    from ..recovery.catalogs import list_catalogs

    from ..recovery.catalogs import ALIASES

    req = a.get("requirements")
    known = {c["id"] for c in list_catalogs()} | set(ALIASES)
    if isinstance(req, str) and not all(p in known for p in req.split("+")):
        if "/" in req or "\\" in req or req.endswith(".json"):
            req = str(ws.path(req))  # a catalog file of the caller's own
        else:
            raise LblkitError(f"Unknown catalog {req!r}.", code="bad_input",
                              hint="Built-in catalogs: " + ", ".join(sorted(c["id"] for c in list_catalogs()))
                                   + " (describe topic=catalogs gives each one's plan type and jurisdiction); "
                                     "join several with '+', or pass a path to a JSON catalog.")
    if a.get("plan_b") is None and req is None:
        raise LblkitError("compare_plans needs plan_b, requirements, or both.", code="bad_input",
                          hint="Give a second plan to compare versions, or a catalog id from describe "
                               "(topic=catalogs) to check one plan against its rules.")
    res = compare(_plan_arg(ws, a["plan_a"]), None if a.get("plan_b") is None else _plan_arg(ws, a["plan_b"]),
                  requirements=req, include_matched=False)
    d = _result(_min_sev(res, a), a)
    rq = res.summary.get("requirements")
    if rq:  # nested per plan, which the compact summary drops: flatten the counts an agent reports
        d["summary"]["requirements"] = {"catalog": rq["catalog"], **{
            f"{plan}_{status}": n for plan, counts in rq.items() if isinstance(counts, dict)
            for status, n in counts.items()}}
    return d


def _get_links(ws: Workspace, a: dict[str, Any]) -> dict[str, Any]:
    src, tgt, m, w = ws.triple(a)
    tx, hd = _texts(src, tgt), _headings(src, tgt)
    if a.get("source_id"):
        m = m.filter(pl.col("source_id") == _resolve_id(a["source_id"], src, "source"))
    if a.get("target_id"):
        m = m.filter(pl.col("target_id") == _resolve_id(a["target_id"], tgt, "target"))
    lim = a.get("limit", 50)
    out: dict[str, Any] = {"matched": m.height, "links": [
        {"source_id": s, "target_id": t, "source": _clause(s, tx, hd, 160), "target": _clause(t, tx, hd, 160)}
        for s, t in m.select("source_id", "target_id").head(lim).iter_rows()]}
    for d in out["links"]:
        d["source"].pop("clause_id")
        d["target"].pop("clause_id")
    if m.height > lim:
        out["truncated"] = {"shown": lim, "total": m.height}
    if not a.get("source_id") and not a.get("target_id"):
        top = m.group_by("target_id").len().sort(["len", "target_id"], descending=[True, False]).head(5)
        out["busiest_targets"] = [{"target_id": t, "links": n} for t, n in top.iter_rows()]
    return out


def _describe(ws: Workspace, a: dict[str, Any]) -> dict[str, Any]:
    topic = a.get("topic", "kinds")
    if topic == "kinds":
        return {"kinds": guide.kinds_table(a.get("tool"))}
    if topic == "outputs":
        from ..schema import json_schema

        return {"modes": {"compact": "default; findings without evidence, at most `limit`, with `next` calls",
                          "reasons": "verdicts and plain reasons, no scores or statistics; safe to quote to people",
                          "full": "everything including evidence; large"},
                "result_schema": json_schema()}
    if topic == "methods":
        from ..methods import methods

        return {"methods": [{"name": x.name, "kind": x.kind, "status": x.status, "summary": x.summary} for x in methods()]}
    if topic == "workflows":
        from .mcp import PROMPTS, _prompt

        def steps(n: str, p: dict[str, Any]) -> str:  # the prompt with <argument> in place of each file
            filled = {x["name"]: f"<{x['name']}>" for x in p["arguments"] if x.get("required")}
            return str(_prompt(n, filled)["messages"][0]["content"]["text"])

        return {"workflows": [{"name": n, "title": p["title"], "arguments": [x["name"] for x in p["arguments"]],
                               "steps": steps(n, p)} for n, p in PROMPTS.items()],
                "use": "the steps are the calls to make, in order; fill in the files you were given"}
    if topic == "catalogs":
        from ..recovery.catalogs import list_catalogs, load_catalog

        if a.get("catalog"):  # one catalog's requirements, to quote them
            cat = load_catalog(a["catalog"])
            return {"catalog": cat["id"], "title": cat.get("title"), "source": cat.get("source"),
                    "requirements": [{"id": r["id"], "text": r["text"]} for r in cat["requirements"]]}
        return {"catalogs": list_catalogs(),
                "use": "pass an id as compare_plans requirements; describe with catalog=<id> lists its requirements"}
    return {"tools": [{"name": t.name, "description": t.description} for t in TOOLS.values()]}


def _list_files(ws: Workspace, a: dict[str, Any]) -> dict[str, Any]:
    from ..io import _TABLE_SUFFIXES

    base = ws.path(a.get("folder", "."))
    exts = {".pdf", ".docx", ".html", ".htm", ".md", ".txt", ".xml", *_TABLE_SUFFIXES}
    files = sorted(p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in exts
                   and not any(part.startswith(".") for part in p.relative_to(base).parts))
    lim = a.get("limit", 200)

    def info(p: Path) -> dict[str, Any]:
        d: dict[str, Any] = {"path": str(p.relative_to(ws.root)), "kb": round(p.stat().st_size / 1024, 1)}
        if p.suffix.lower() in _TABLE_SUFFIXES or p.suffix.lower() == ".csv":
            try:
                head = pl.read_csv(p, n_rows=5, infer_schema_length=0) if p.suffix.lower() in (".csv", ".tsv") else None
            except Exception:  # noqa: BLE001
                head = None
            if head is not None:
                cols = [c.lower() for c in head.columns]
                d["columns"] = head.columns[:8]
                if any(c in cols for c in ("source_id", "source", "from", "src")) and \
                        any(c in cols for c in ("target_id", "target", "to", "tgt")):
                    d["looks_like"] = "mapping"
                elif any(c in cols for c in ("clause_id", "id")) and "text" in cols:
                    d["looks_like"] = "clause table"
        elif p.suffix.lower() in (".pdf", ".docx", ".html", ".htm", ".xml") or p.stat().st_size > 8000:
            d["looks_like"] = "document"
        return d

    return {"root": str(ws.root), "files": [info(p) for p in files[:lim]],
            **({"truncated": {"shown": lim, "total": len(files)}} if len(files) > lim else {})}


_SEV = {"enum": ["high", "medium", "low", "info"], "description": "Drop findings below this severity."}
_KINDS = {"type": "array", "items": {"type": "string"}, "description": "Only these finding kinds."}
_WITH_TEXT = {"type": "boolean", "default": False, "description": "Add id, heading and text of each clause named."}

TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("audit_mapping",
         "Audit an existing mapping between two corpora (e.g. EU rules -> US rules, policy -> controls). "
         "Finds source clauses with no credible link (uncovered), links with little support (weak_link), "
         "linked clauses that disagree (conflict), partial coverage and relation labels. Start here when you "
         "have two documents and a list of links; focus='review' gives the kinds a reviewer checks first. "
         "Returns findings by severity, each with a plain reason and `next`: the follow-up calls that check it.",
         _obj({**_TRIPLE, "limit": _LIMIT, "output": _OUTPUT, "min_severity": _SEV, "kinds": _KINDS,
               "with_text": _WITH_TEXT,
               "focus": {"enum": ["review", "all"], "default": "all",
                         "description": "review: only the kinds a reviewer checks first (conflict, weak_link, "
                                        "uncovered, inconsistent_coverage)."},
               "checks": {"type": "array", "items": {"type": "string"},
                          "description": "Subset of: uncovered, partial, combination, rough, jsm, weak, direction, "
                                         "conflict, cycles."}},
              ["source", "target", "mapping"]),
         _audit_mapping, "Audit a mapping"),
    Tool("explain_link",
         "Explain one link (source clause -> target clause): both texts, the pair verdict (equivalent, "
         "narrower, broader, overlap, conflict) with reasons, its score split into clue-by-clue pushes, and what "
         "would have to change for it to pass, and for a mapped link how the optimal transport plan spends the "
         "source's mass on it (its fair share, the rival target and which clue tips it). A pair not in the mapping is scored as if it were added, on the "
         "same scale. Use on weak_link, "
         "conflict and direction findings, or to check a candidate target before proposing it.",
         _obj({**_TRIPLE, "source_id": _SID, "target_id": _TID,
               "output": {"enum": ["full", "reasons"], "default": "full"}},
              ["source", "target", "mapping", "source_id", "target_id"]),
         _explain_link, "Explain a link"),
    Tool("explain_gap",
         "Explain why a source clause reads as uncovered: whether it is a real gap or a missing link, its "
         "linked targets, and the closest target clauses with the words they share. Use on uncovered and "
         "partial_coverage findings.",
         _obj({**_TRIPLE, "source_id": _SID, "k": {"type": "integer", "default": 3, "minimum": 1}},
              ["source", "target", "mapping", "source_id"]),
         _explain_gap, "Explain a gap"),
    Tool("suggest_targets",
         "Rank candidate target clauses for source clauses (default: every source with no link), using text "
         "similarity blended with a word bridge learned from the mapping's own links and with the targets of "
         "linked look-alike source clauses (named on each candidate as linked_lookalikes). Use to propose links "
         "for uncovered clauses; read each candidate before proposing it.",
         _obj({**_TRIPLE, "source_ids": {"type": "array", "items": {"type": "string"}},
               "k": {"type": "integer", "default": 5, "minimum": 1}, "limit": _LIMIT},
              ["source", "target", "mapping"]),
         _suggest_targets, "Suggest targets"),
    Tool("get_links",
         "List the mapping's links for a source clause, a target clause, or all of them, with both texts. Use "
         "to see what a clause is already linked to, or to find targets that many sources point at.",
         _obj({**_TRIPLE, "source_id": _SID, "target_id": _TID,
               "limit": {"type": "integer", "default": 50, "minimum": 1}}, ["source", "target", "mapping"]),
         _get_links, "List links"),
    Tool("compare_pair",
         "Compare two passages of plain text, no documents needed: verdict (equivalent, narrower, broader, "
         "overlap, conflict, undetermined), the NIST OLIR relation, and reasons such as different numbers or "
         "must vs may. Use when you hold two clauses or a clause and a quote.",
         _obj({"source_text": {"type": "string"}, "target_text": {"type": "string"},
               "output": {"enum": ["reasons", "full"], "default": "reasons"}}, ["source_text", "target_text"]),
         _compare_pair, "Compare two passages"),
    Tool("locate_quote",
         "Find which clause of a corpus a quoted passage comes from (exact, punctuation-insensitive, ellipsis, "
         "then fuzzy), with the matched span and a confidence. Says so when two clauses match equally well.",
         _obj({"quote": {"type": "string"}, "corpus": _CORPUS,
               "min_confidence": {"type": "number", "default": 0.7, "minimum": 0, "maximum": 1}},
              ["quote", "corpus"]),
         _locate_quote, "Locate a quote"),
    Tool("get_clauses",
         "Read clauses from a corpus: by id, by words (a clause must contain every word, each at the start of "
         "a word in the id, heading or text, so 'reconcil' finds reconciliation; most mentions first, and a long "
         "clause's text is cut to show the match), or page through all of them. Use to see the ids lblkit assigns and to read the text a finding is about.",
         _obj({"corpus": _CORPUS, "ids": {"type": "array", "items": {"type": "string"}},
               "query": {"type": "string"}, "offset": {"type": "integer", "default": 0, "minimum": 0},
               "limit": {"type": "integer", "default": 50, "minimum": 1},
               "max_chars": {"type": "integer", "default": 400, "minimum": 20}}, ["corpus"]),
         _get_clauses, "Read clauses"),
    Tool("compare_corpora",
         "Compare two corpora without a mapping (or with one): where one side covers ground the other lacks. "
         "method=twosample gives thin topics and regions (kernel two-sample tests); method=ot gives gaps on both "
         "sides by optimal transport. Use for a first look before any mapping exists.",
         _obj({"source": _CORPUS, "target": _CORPUS, "mapping": _MAPPING,
               "method": {"enum": ["twosample", "ot"], "default": "twosample"},
               "limit": _LIMIT, "output": _OUTPUT, "min_severity": _SEV, "kinds": _KINDS,
               "with_text": _WITH_TEXT}, ["source", "target"]),
         _compare_corpora, "Compare two corpora"),
    Tool("calibrate_links",
         "Label-free probability that each link in a mapping is wrong (decoy links made from the same "
         "corpora), with right / unsure / likely-wrong labels and the mapping's estimated error rate.",
         _obj({**_TRIPLE, "limit": _LIMIT, "output": _OUTPUT, "min_severity": _SEV,
               "with_text": _WITH_TEXT}, ["source", "target", "mapping"]),
         _calibrate_links, "Calibrate links"),
    Tool("redline",
         "Compare two versions of a document clause by clause and list material changes (obligations added "
         "or removed, must/may shifts, changed thresholds, conditions, parties and dates, moved or split clauses). "
         "old and new are paths, lists of clause texts, or {clause_id: text} objects. Each finding carries "
         "old_clause_id / new_clause_id, the ids get_clauses uses for the same text.",
         _obj({"old": _CORPUS, "new": _CORPUS, "limit": _LIMIT, "output": _OUTPUT, "min_severity": _SEV,
               "kinds": _KINDS, "include_editorial": {"type": "boolean", "default": False},
               "with_text": {"type": "boolean", "default": False,
                             "description": "Add old_text and new_text (up to 500 characters) to each finding, "
                                            "to quote without another call."}}, ["old", "new"]),
         _redline, "Redline two versions"),
    Tool("compare_plans",
         "Compare two versions of a recovery or resolution plan section by section (sections added, dropped, "
         "split or merged; scenarios, indicators, strategies and figures that changed), and/or check a plan "
         "against a requirement catalog (covered, partial or missing, with the sentence that covers each). "
         "requirements is a catalog id (describe topic=catalogs lists them, e.g. us-165d-public, "
         "eu-brrd-annex-a) or a path to a catalog file. Same-meaning rewrites come back as info, not changes.",
         _obj({"plan_a": {"description": "Path to a plan (pdf, docx, html, md, txt), raw text, or a list of "
                                         "section texts.", "anyOf": [{"type": "string"},
                                                   {"type": "array", "items": {"type": "string"}}]},
               "plan_b": {"description": "The other plan or the newer version, in the same forms. Optional "
                                         "when requirements is given.", "anyOf": [{"type": "string"},
                                                   {"type": "array", "items": {"type": "string"}}]},
               "requirements": {"type": "string", "description": "Catalog id or path to a catalog (json/yaml)."},
               "limit": _LIMIT, "output": _OUTPUT, "min_severity": _SEV, "kinds": _KINDS},
              ["plan_a"]),
         _compare_plans, "Compare plans"),
    Tool("list_files",
         "List the documents and tables this server can read (relative to its root folder).",
         _obj({"folder": {"type": "string", "default": "."}, "limit": {"type": "integer", "default": 200}}, []),
         _list_files, "List files"),
    Tool("describe",
         "What lblkit's finding kinds mean and what to do about each (topic=kinds), the output modes and "
         "result schema (outputs), the pluggable methods (methods), the requirement catalogs for "
         "compare_plans (catalogs), step-by-step workflows for common jobs (workflows), or the tools (tools). "
         "Start with topic=workflows if unsure which calls to make.",
         _obj({"topic": {"enum": ["kinds", "outputs", "methods", "catalogs", "workflows", "tools"],
                         "default": "kinds"},
               "catalog": {"type": "string", "description": "With topic=catalogs: one catalog's requirements, "
                                                            "with their text."},
               "tool": {"type": "string", "description": "With topic=kinds: only the kinds this tool returns (an agent tool name such as compare_plans, or gaps, ot, twosample, calib, redline, recovery)."}},
              []),
         _describe, "Describe lblkit"),
]}


def call(name: str, args: dict[str, Any] | None = None, *, workspace: Workspace | None = None) -> dict[str, Any]:
    """Run one tool. Never raises for bad input: returns an lblkit.error/v1 document instead."""
    from ..schema import COMPACT_HOOKS  # noqa: F401  (hooks live there)

    guide.install()
    ws = workspace or _default()
    tool = TOOLS.get(name)
    if tool is None:
        return error_doc(LblkitError(f"Unknown tool {name!r}.", code="unknown_tool",
                                     hint=f"Tools: {', '.join(TOOLS)}."))
    a = dict(args or {})
    missing = [k for k in tool.input_schema.get("required", []) if k not in a]
    # arguments another lblkit tool takes (an agent passing its usual source/target/mapping to every call)
    # are dropped and named; anything else is likely a typo and stays an error
    shared = {k for t in TOOLS.values() for k in t.input_schema["properties"]}
    ignored = [k for k in a if k not in tool.input_schema["properties"] and k in shared]
    for k in ignored:
        a.pop(k)
    unknown = [k for k in a if k not in tool.input_schema["properties"]]
    if missing or unknown:
        return error_doc(LblkitError(
            f"{name}: " + "; ".join(([f"missing {', '.join(missing)}"] if missing else [])
                                    + ([f"unknown argument(s) {', '.join(unknown)}"] if unknown else [])) + ".",
            code="bad_input", hint=f"Arguments: {', '.join(tool.input_schema['properties'])}."))
    try:
        d = tool.run(ws, a)
        if isinstance(d, dict) and d.get("schema") == "lblkit.result/v1":
            d["agent_tool"] = name  # `tool` names the module that made the findings (gaps, twosample, ...)
        if ignored and isinstance(d, dict):
            d["ignored_arguments"] = ignored
        if isinstance(d.get("warnings"), list) and d["warnings"]:
            # a long-lived workspace (the MCP server) says each warning once, then counts repeats
            seen = ws._shown_warnings
            fresh = [w for w in d["warnings"] if w not in seen]
            if len(fresh) < len(d["warnings"]):
                # still say what they were, in a few words: a bare count reads as a clean result
                d["warnings_repeated"] = [w.split(". ")[0].rstrip(".")[:120] + " (as before)"
                                          for w in d["warnings"] if w in seen]
            d["warnings"] = fresh
            seen.update(fresh)
        return d
    except Exception as e:  # noqa: BLE001
        if os.environ.get("LBLKIT_DEBUG"):
            raise
        return error_doc(e)


_WS: Workspace | None = None


def _default() -> Workspace:
    global _WS
    if _WS is None:
        _WS = Workspace()
    return _WS


def tool_schemas(fmt: str = "mcp") -> list[dict[str, Any]]:
    """Tool definitions for a model: "mcp", "anthropic" (Messages API tools) or "openai"
    (Chat Completions / Responses function tools)."""
    out = []
    for t in TOOLS.values():
        if fmt == "anthropic":
            out.append({"name": t.name, "description": t.description, "input_schema": t.input_schema})
        elif fmt == "openai":
            out.append({"type": "function", "function": {"name": t.name, "description": t.description,
                                                          "parameters": t.input_schema}})
        elif fmt == "mcp":
            out.append({"name": t.name, "title": t.title or t.name, "description": t.description,
                        "inputSchema": t.input_schema,
                        "annotations": {"readOnlyHint": True, "idempotentHint": True, "openWorldHint": False}})
        else:
            raise LblkitError(f"Unknown format {fmt!r}.", code="bad_input", hint="Use mcp, anthropic or openai.")
    return out


__all__ = ["Tool", "TOOLS", "Workspace", "call", "tool_schemas"]
