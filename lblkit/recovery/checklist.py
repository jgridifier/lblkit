"""Requirements checklist: is each requirement in a catalog covered, partly covered or
missing in a plan, where is the evidence, and how sure are we.

Two signals per (requirement, section):

* anchors: the requirement's `core` and `detail` term groups (see catalogs.py). A group is
  hit when any of its terms starts a word in the section text.
* similarity: TF-IDF cosine between the requirement text and the section text.

Status rules (per requirement, on the best section, then on the best <=3 sections together):

* covered  - every core group hit and at least half of the detail groups hit
* partial  - at least one core group hit, or a third of detail groups, or similarity >= sim_partial
* missing  - otherwise

A requirement with no anchors falls back to similarity only (sim_covered / sim_partial).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from .. import io as lio
from ..schema import Finding
from . import extract as X
from . import kernels as K
from .catalogs import load_catalog

STATUSES = ("covered", "partial", "missing")


def _group_re(group: list[str]) -> re.Pattern:
    return re.compile("|".join(X.term_re(t).pattern for t in group), re.I)


@dataclass
class Coverage:
    requirement_id: str
    facet: str
    status: str
    confidence: float
    section_ids: list[str]
    section_titles: list[str]
    clause_ids: list[str]
    snippet: str
    core_hit: int
    core_total: int
    detail_hit: int
    detail_total: int
    similarity: float
    missing_terms: list[str] = field(default_factory=list)

    def as_row(self, plan: str, text: str) -> dict:
        return {
            "plan": plan, "requirement_id": self.requirement_id, "facet": self.facet, "status": self.status,
            "confidence": round(self.confidence, 3), "section": "; ".join(self.section_titles),
            "section_id": "; ".join(self.section_ids), "snippet": self.snippet,
            "core": f"{self.core_hit}/{self.core_total}", "detail": f"{self.detail_hit}/{self.detail_total}",
            "similarity": round(self.similarity, 3), "requirement": text,
        }


def _hits(groups: list[re.Pattern], text: str) -> np.ndarray:
    return np.array([bool(g.search(text)) for g in groups], dtype=bool)


def _status(core: np.ndarray, detail: np.ndarray, sim: float, sim_covered: float, sim_partial: float) -> str:
    if core.size == 0 and detail.size == 0:
        return "covered" if sim >= sim_covered else ("partial" if sim >= sim_partial else "missing")
    det_frac = detail.mean() if detail.size else 1.0
    if core.size:
        if core.all() and (det_frac >= 0.5 or sim >= sim_covered):
            return "covered"
        if core.any():
            return "partial"
        # no core anchor at all: only strong wording overlap counts, as partial
        return "partial" if sim >= sim_covered else "missing"
    if det_frac >= 0.5:
        return "covered"
    return "partial" if (det_frac >= 1 / 3 or sim >= sim_partial) else "missing"


def _confidence(status: str, core: np.ndarray, detail: np.ndarray, sim: float, sim_partial: float) -> float:
    cf = core.mean() if core.size else 1.0
    df = detail.mean() if detail.size else 1.0
    s = min(1.0, sim / max(sim_partial * 2, 1e-9))
    if status == "covered":
        x = 0.5 * (df - 0.5) / 0.5 + 0.3 * s + 0.2 * cf
    elif status == "missing":
        x = 1.0 - max(cf, df, s)
    else:  # partial: most sure in the middle of the band
        x = 1.0 - abs(0.5 * cf + 0.5 * df - 0.5) * 2 * 0.6
    return float(0.5 + 0.45 * max(0.0, min(1.0, x)))


def _is_described(core_g: list[re.Pattern], titles: list[str], bodies: list[str],
                  min_sentences: int = 2, min_share: float = 0.1) -> bool:
    """False when the requirement is only named in passing: no section heading carries a core
    anchor, fewer than `min_sentences` sentences do, and those are under `min_share` of the
    evidence sections (a long section on something else). Short dedicated sections pass."""
    if any(g.search(t) for g in core_g for t in titles):
        return True
    n = total = 0
    for body in bodies:
        for s in X.sentences(body):
            total += 1
            if any(g.search(s) for g in core_g):
                n += 1
    return n >= min_sentences or (total > 0 and n / total >= min_share)


def _best_sentence(text: str, pats: list[re.Pattern]) -> str:
    best, bs = "", -1
    for s in X.sentences(text):
        n = sum(1 for p in pats if p.search(s))
        if n > bs:
            best, bs = s, n
    return best if len(best) <= 300 else best[:299].rstrip() + "…"


def check_sections(
    sections: pl.DataFrame,
    catalog,
    sim_covered: float = 0.25,
    sim_partial: float = 0.12,
    max_union: int = 3,
) -> list[Coverage]:
    """Coverage of every requirement in `catalog` by a plan's sections (sections.to_sections)."""
    cat = load_catalog(catalog)
    reqs = cat["requirements"]
    texts = [(t or "") + "\n" + (b or "") for t, b in zip(sections["title"].to_list(), sections["text"].to_list())]
    if not texts:
        texts = [""]
    req_tok = [lio.tokens(r["text"]) for r in reqs]
    sec_tok = [lio.tokens(t) for t in texts]
    x, _ = K._kernel_tfidf(req_tok + sec_tok)
    sim = K._kernel_cosine(x[: len(reqs)], x[len(reqs):])
    out: list[Coverage] = []
    for r_i, r in enumerate(reqs):
        core_g = [_group_re(g) for g in r["core"]]
        det_g = [_group_re(g) for g in r["detail"]]
        core_m = np.array([_hits(core_g, t) for t in texts]).reshape(len(texts), len(core_g))
        det_m = np.array([_hits(det_g, t) for t in texts]).reshape(len(texts), len(det_g))
        # rank sections: anchors first, similarity breaks ties
        cf = core_m.mean(axis=1) if core_g else np.zeros(len(texts))
        df = det_m.mean(axis=1) if det_g else np.zeros(len(texts))
        rank = 0.45 * cf + 0.3 * df + 0.25 * np.minimum(1.0, sim[r_i] / 0.3)
        order = np.argsort(-rank, kind="stable")
        best = int(order[0])
        st = _status(core_m[best], det_m[best], float(sim[r_i, best]), sim_covered, sim_partial)
        used = [best]
        c_hits, d_hits = core_m[best].copy(), det_m[best].copy()
        if st != "covered" and (core_g or det_g):
            # try the union of the top few sections (a requirement often spans sections)
            for k in order[1:max_union]:
                if rank[k] <= 0:
                    break
                nc, nd = c_hits | core_m[k], d_hits | det_m[k]
                if nc.sum() + nd.sum() > c_hits.sum() + d_hits.sum():
                    c_hits, d_hits = nc, nd
                    used.append(int(k))
            st2 = _status(c_hits, d_hits, float(sim[r_i, best]), sim_covered, sim_partial)
            if STATUSES.index(st2) < STATUSES.index(st):
                st = st2
            else:
                used, c_hits, d_hits = [best], core_m[best], det_m[best]
        incidental = False
        if st == "covered" and core_g and not _is_described(core_g, [sections["title"][k] or "" for k in used], [sections["text"][k] or "" for k in used]):
            st, incidental = "partial", True  # named in passing, not described
        conf = _confidence(st, c_hits, d_hits, float(sim[r_i, best]), sim_partial)
        if len(used) > 1:
            conf *= 0.92  # evidence spread over sections is a little less certain
        pats = core_g + det_g
        clause_ids: list[str] = []
        snippet = ""
        if st != "missing":
            for k in used:
                clause_ids.extend(sections["clause_ids"][k].to_list() if hasattr(sections["clause_ids"][k], "to_list") else sections["clause_ids"][k])
            body = sections["text"][best] or texts[best]
            sents = X.sentences(body)
            snippet = _best_sentence(body, pats) if pats else (sents[0] if sents else "")
        missing = [g[0] for g, h in zip(r["core"] + r["detail"], list(c_hits) + list(d_hits)) if not h]
        out.append(Coverage(
            requirement_id=r["id"], facet=r.get("facet", "other"), status=st, confidence=conf,
            section_ids=[sections["section_id"][k] for k in used] if st != "missing" else [],
            section_titles=[sections["title"][k] for k in used] if st != "missing" else [],
            clause_ids=clause_ids[:20], snippet=snippet,
            core_hit=int(c_hits.sum()), core_total=len(core_g), detail_hit=int(d_hits.sum()), detail_total=len(det_g),
            similarity=float(sim[r_i, best]), missing_terms=missing + (["described, not just mentioned"] if incidental else []),
        ))
    return out


def coverage_findings(cov: list[Coverage], catalog, plan_label: str) -> list[Finding]:
    cat = load_catalog(catalog)
    text_of = {r["id"]: r["text"] for r in cat["requirements"]}
    out: list[Finding] = []
    for c in cov:
        req = text_of.get(c.requirement_id, "")
        short = req if len(req) <= 140 else req[:139].rstrip() + "…"
        if c.status == "covered":
            score = 0.1 * (1 - c.confidence) + 0.05
            reason = f"{plan_label} covers {c.requirement_id} (\"{short}\") in \"{'; '.join(c.section_titles)}\"."
        elif c.status == "partial":
            terms = [t for t in c.missing_terms if t != "described, not just mentioned"][:4]
            score = 0.45 + 0.2 * c.confidence
            reason = f"{plan_label} only partly covers {c.requirement_id} (\"{short}\")"
            if terms:
                reason += f": nothing found on {', '.join(terms)}"
            if "described, not just mentioned" in c.missing_terms:
                reason += ("; " if terms else ": ") + "it is mentioned in passing but not described"
            reason += "."
        else:
            score = 0.55 + 0.4 * c.confidence
            reason = f"{plan_label} has no evidence for {c.requirement_id}: \"{short}\""
        out.append(Finding(
            kind=f"requirement_{c.status}", score=score, reason=reason, method="anchors+tfidf",
            source=[f"req:{c.requirement_id}"], target=c.clause_ids, label=c.facet,
            evidence={"plan": plan_label, "requirement_id": c.requirement_id, "catalog": cat["id"], "status": c.status,
                      "confidence": round(c.confidence, 3), "section_ids": c.section_ids, "section_titles": c.section_titles,
                      "snippet": c.snippet, "core": [c.core_hit, c.core_total], "detail": [c.detail_hit, c.detail_total],
                      "similarity": round(c.similarity, 4), "missing_terms": c.missing_terms},
        ))
    return out


def change_findings(cov_a: list[Coverage], cov_b: list[Coverage]) -> list[Finding]:
    """Requirements whose status differs between plan A and plan B."""
    b = {c.requirement_id: c for c in cov_b}
    out: list[Finding] = []
    for ca in cov_a:
        cb = b.get(ca.requirement_id)
        if cb is None or cb.status == ca.status:
            continue
        worse = STATUSES.index(cb.status) > STATUSES.index(ca.status)
        conf = min(ca.confidence, cb.confidence)
        out.append(Finding(
            kind="requirement_coverage_changed", score=(0.55 + 0.4 * conf) if worse else (0.25 + 0.2 * conf),
            reason=f"Coverage of {ca.requirement_id} went from {ca.status} in plan A to {cb.status} in plan B.",
            method="anchors+tfidf", source=ca.clause_ids, target=cb.clause_ids, label=ca.facet,
            evidence={"requirement_id": ca.requirement_id, "a_status": ca.status, "b_status": cb.status,
                      "direction": "worse" if worse else "better", "confidence": round(conf, 3)},
        ))
    return out


def checklist_frame(cov: list[Coverage], catalog, plan_label: str) -> pl.DataFrame:
    cat = load_catalog(catalog)
    text_of = {r["id"]: r["text"] for r in cat["requirements"]}
    return pl.DataFrame([c.as_row(plan_label, text_of.get(c.requirement_id, "")) for c in cov])
