"""Differences between two aligned plans: text changes inside matched sections, changed
figures and thresholds, and named items (recovery options, indicators, scenarios,
resolution strategies, legal entities) that appear in only one plan."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import polars as pl

from .. import io as lio
from ..schema import Finding
from . import equivalence as E
from . import extract as X
from . import kernels as K
from .align import Alignment

KEY_CATEGORIES = {
    "recovery_options", "indicators_thresholds", "scenarios", "governance", "communication",
    "resolution_strategy", "capital_liquidity",
}


@dataclass
class Sent:
    text: str
    section: int
    clause_id: str
    tokens: list[str]


def _sentences_of(sections: pl.DataFrame, clauses: pl.DataFrame) -> list[Sent]:
    by_id = dict(zip(clauses["clause_id"].to_list(), clauses["text"].to_list()))
    out: list[Sent] = []
    for k, row in enumerate(sections.iter_rows(named=True)):
        for cid in row["clause_ids"]:
            text = by_id.get(cid, "")
            if _BULLET.match(text) and X.bullet_label(text) and len(text) < 1500:
                out.append(Sent(text.strip(), k, cid, lio.tokens(text)))  # a labelled bullet is one unit
                continue
            for s in X.sentences(text):
                out.append(Sent(s, k, cid, lio.tokens(s)))
    return out


_BULLET = re.compile(r"^\s*(?:[-•*]|\(?[a-z0-9]{1,3}[.)])\s+")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9%$.]+", " ", s.lower()).strip()


def _weight(cat: str) -> float:
    return 1.0 if cat in KEY_CATEGORIES else (0.5 if cat == "other" else 0.75)


def _about(cat: str) -> str:
    return "other matters" if cat == "other" else cat.replace("_", " ").replace("indicators thresholds", "indicators and thresholds")


def _short(s: str, n: int = 160) -> str:
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def _same_figures(a: str, b: str) -> bool:
    """Same quantities by value, however they are written (EUR 2 billion == EUR 2,000 million)."""
    qa, qb = E.quantities(a), E.quantities(b)
    return len(qa) == len(qb) and all(x.same_as(y) for x, y in zip(qa, qb))


def text_differences(
    sec_a: pl.DataFrame,
    sec_b: pl.DataFrame,
    cl_a: pl.DataFrame,
    cl_b: pl.DataFrame,
    al: Alignment,
    match_threshold: float = 0.5,
    moved_threshold: float = 0.85,
) -> list[Finding]:
    """Sentence-level added / removed / modified / moved findings for matched sections.

    Table line items ("Total assets 658,968.") are compared row by row and reported as one
    table_changed finding per section; bullets that start with the same label ("- COSL: ..."
    and "- Capital One Services, LLC: ...", via the abbreviations each plan defines) are paired
    as rewrites even when their wording has little in common.
    """
    sa = _sentences_of(sec_a, cl_a)
    sb = _sentences_of(sec_b, cl_b)
    aliases = X.defined_terms(" ".join(sec_a["text"].to_list()) + " " + " ".join(sec_b["text"].to_list()))
    if not sa and not sb:
        return []
    vocab_a = E.plan_vocab(sec_a["text"].to_list(), aliases)
    vocab_b = E.plan_vocab(sec_b["text"].to_list(), aliases)
    x, _ = K._kernel_tfidf([s.tokens for s in sa] + [s.tokens for s in sb])
    xa, xb = x[: len(sa)], x[len(sa):]
    glob = K._kernel_cosine(xa, xb) if sa and sb else np.zeros((len(sa), len(sb)))
    # which B sections belong to each A section (pairs + splits) and vice versa (merges)
    groups: list[tuple[set[int], set[int]]] = [({i}, {j}) for i, j, _, _ in al.pairs]
    for i, js in al.splits:
        for g in groups:
            if i in g[0]:
                g[1].update(js)
    for is_, j in al.merges:
        for g in groups:
            if j in g[1]:
                g[0].update(is_)
    out: list[Finding] = []
    sa_idx_by_sec: dict[int, list[int]] = {}
    for n, s in enumerate(sa):
        sa_idx_by_sec.setdefault(s.section, []).append(n)
    sb_idx_by_sec: dict[int, list[int]] = {}
    for n, s in enumerate(sb):
        sb_idx_by_sec.setdefault(s.section, []).append(n)
    for ga, gb in groups:
        ia = [n for k in sorted(ga) for n in sa_idx_by_sec.get(k, [])]
        ib = [n for k in sorted(gb) for n in sb_idx_by_sec.get(k, [])]
        if not ia and not ib:
            continue
        sec_ids_a = [sec_a["section_id"][k] for k in sorted(ga)]
        sec_ids_b = [sec_b["section_id"][k] for k in sorted(gb)]
        rows_a = [n for n in ia if X.is_table_row(sa[n].text)]
        rows_b = [n for n in ib if X.is_table_row(sb[n].text)]
        if rows_a or rows_b:
            tf = _table_finding(sa, sb, rows_a, rows_b, sec_ids_a, sec_ids_b)
            if tf is not None:
                out.append(tf)
            ra_set, rb_set = set(rows_a), set(rows_b)
            ia = [n for n in ia if n not in ra_set]
            ib = [n for n in ib if n not in rb_set]
            if not ia and not ib:
                continue
        sub = glob[np.ix_(ia, ib)] if ia and ib else np.zeros((len(ia), len(ib)))
        # exact matches first, then best cosine one-to-one (greedy, descending)
        matched_a: dict[int, int] = {}
        matched_b: set[int] = set()
        norm_b: dict[str, list[int]] = {}
        for q, n in enumerate(ib):
            norm_b.setdefault(_norm(sb[n].text), []).append(q)
        for p, n in enumerate(ia):
            qs = norm_b.get(_norm(sa[n].text))
            while qs:
                q = qs.pop(0)
                if q not in matched_b:
                    matched_a[p] = q
                    matched_b.add(q)
                    break
        # bullets with the same label are the same item, however much it was rewritten
        lab_b: dict[str, list[int]] = {}
        for q, n in enumerate(ib):
            lb = X.bullet_label(sb[n].text, aliases)
            if lb and q not in matched_b:
                lab_b.setdefault(lb, []).append(q)
        relabelled: set[int] = set()
        for p, n in enumerate(ia):
            if p in matched_a:
                continue
            la = X.bullet_label(sa[n].text, aliases)
            qs = lab_b.get(la) if la else None
            while qs:
                q = qs.pop(0)
                if q not in matched_b:
                    matched_a[p] = q
                    matched_b.add(q)
                    relabelled.add(p)
                    break
        if sub.size:
            # short or number-heavy sentences score low on TF-IDF; let in-order word overlap count too
            for p_, n in enumerate(ia):
                for q_, m in enumerate(ib):
                    if 0.05 <= sub[p_, q_] < match_threshold:
                        sub[p_, q_] = max(sub[p_, q_], K._kernel_lcs_ratio(sa[n].tokens, sb[m].tokens))
            order = np.dstack(np.unravel_index(np.argsort(-sub, axis=None), sub.shape))[0]
            for p, q in order:
                if sub[p, q] < match_threshold:
                    break
                if p in matched_a or q in matched_b:
                    continue
                matched_a[int(p)] = int(q)
                matched_b.add(int(q))
            # a looser second pass: similar vocabulary AND a fair share of words in the same order
            loose = match_threshold * 0.8
            for p, q in order:
                if sub[p, q] < loose:
                    break
                if p in matched_a or q in matched_b:
                    continue
                if K._kernel_lcs_ratio(sa[ia[p]].tokens, sb[ib[q]].tokens) >= 0.3:
                    matched_a[int(p)] = int(q)
                    matched_b.add(int(q))
        for p, q in matched_a.items():
            s1, s2 = sa[ia[p]], sb[ib[q]]
            if _norm(s1.text) == _norm(s2.text):
                continue
            v = E.compare_sentences(s1.text, s2.text, aliases, vocab_a, vocab_b)
            if v.kind == "identical":
                continue
            lcs = K._kernel_lcs_ratio(s1.tokens, s2.tokens)
            cat = X.category(s1.text + " " + s2.text)
            base_ev = {"category": cat, "a": s1.text, "b": s2.text, "a_section": sec_ids_a, "b_section": sec_ids_b,
                       "similarity": float(sub[p, q]) if sub.size else 1.0,
                       "paired_by": "label" if p in relabelled else "text", "equivalence": v.kind,
                       "restated_figures": [list(x) for x in v.restated], "swaps": [list(x) for x in v.swaps]}
            if v.same_substance:
                bits = []
                if v.restated:
                    bits.append("figures written another way (" + "; ".join(f"{x} = {y}" for x, y in v.restated[:3]) + ")")
                if v.swaps:
                    bits.append("words swapped (" + "; ".join(f"{x} -> {y}" for x, y in v.swaps[:3]) + ")")
                what = ", ".join(bits) or "figures, dates, names or layout written another way"
                out.append(Finding(kind="text_reworded" if v.kind == "reworded" else "text_restated", score=0.1,
                                   severity="info", method="sentence_align+equivalence", label=cat,
                                   reason=f"Sentence about {_about(cat)} says the same thing another way: {what}.",
                                   source=[s1.clause_id], target=[s2.clause_id],
                                   evidence={**base_ev, "old_figures": [], "new_figures": []}))
                continue
            old, new = v.old_figures, v.new_figures
            mag = 1.0 - lcs
            score = 0.2 + 0.6 * mag * _weight(cat) + (0.25 if (old or new) else 0.0)
            what = "; ".join(v.changes[:4])
            if any(c.startswith("negation") or "(obligation or tense)" in c for c in v.changes):
                score = max(score, 0.6)  # a must / may / not change is never minor
            ra, rb = X.roles(s1.text), X.roles(s2.text)
            if ra != rb and (ra - rb) and (rb - ra):
                kind = "responsibility_changed"
                cat = "governance"
                score = max(score, 0.8)
                reason = (f"Responsibility moved from {', '.join(sorted(ra - rb))} to {', '.join(sorted(rb - ra))} "
                          f"in a sentence about {_about(cat)}.")
            elif (old or new) and lcs >= 0.6:
                kind = "figure_changed"
                reason = f"Figures changed from {', '.join(old) or 'none'} to {', '.join(new) or 'none'} in a sentence about {_about(cat)}."
                direction = _direction(old, new)
                if direction:  # higher or lower only: whether that is stronger depends on what the figure is
                    reason = reason[:-1] + f" ({'the figure is' if len(old) == 1 else 'all are'} {direction})."
            else:
                kind = "text_modified"
                reason = f"Sentence about {_about(cat)} changed: {what}." if what else \
                    f"Sentence about {_about(cat)} was reworded ({round(100 * lcs)}% of words kept in order)."
                if p in relabelled and lcs < 0.5:
                    reason = f"The entry for \"{_short(X.bullet_label(s2.text, aliases) or '', 60)}\" was rewritten ({round(100 * lcs)}% of words kept in order)."
                    score = max(score, 0.55)
            out.append(Finding(kind=kind, score=min(score, 1.0), reason=reason, method="sentence_align+equivalence",
                               source=[s1.clause_id], target=[s2.clause_id], label=cat,
                               evidence={**base_ev, "changes": v.changes, "old_figures": old, "new_figures": new,
                                         **({"direction": _direction(old, new)} if kind == "figure_changed"
                                            and _direction(old, new) else {})}))
        for p, n in enumerate(ia):
            if p in matched_a:
                continue
            s1 = sa[n]
            best = int(np.argmax(glob[n])) if glob.shape[1] else -1
            bsim = float(glob[n, best]) if best >= 0 else 0.0
            cat = X.category(s1.text)
            if bsim >= moved_threshold:
                out.append(Finding(kind="text_moved", score=0.1, reason=f"Sentence about {_about(cat)} moved to another section.",
                                   method="sentence_align", source=[s1.clause_id], target=[sb[best].clause_id], label=cat, severity="info",
                                   evidence={"category": cat, "a": s1.text, "b": sb[best].text, "similarity": bsim}))
                continue
            score = 0.25 + 0.65 * (1.0 - bsim) * _weight(cat)
            ev = {"category": cat, "a": s1.text, "a_section": sec_ids_a, "b_section": sec_ids_b, "best_similarity": bsim}
            if bsim >= 0.3:
                ev["closest_in_b"] = sb[best].text  # possibly the same point, rewritten
            out.append(Finding(kind="text_removed", score=score, reason=f"Sentence about {_about(cat)} in plan A has no counterpart in plan B: \"{_short(s1.text)}\"",
                               method="sentence_align", source=[s1.clause_id], target=[], label=cat, evidence=ev))
        for q, n in enumerate(ib):
            if q in matched_b:
                continue
            s2 = sb[n]
            best = int(np.argmax(glob[:, n])) if glob.shape[0] else -1
            bsim = float(glob[best, n]) if best >= 0 else 0.0
            cat = X.category(s2.text)
            if bsim >= moved_threshold:
                continue  # reported once, from the A side
            score = 0.25 + 0.65 * (1.0 - bsim) * _weight(cat)
            ev = {"category": cat, "b": s2.text, "a_section": sec_ids_a, "b_section": sec_ids_b, "best_similarity": bsim}
            if bsim >= 0.3:
                ev["closest_in_a"] = sa[best].text
            out.append(Finding(kind="text_added", score=score, reason=f"Sentence about {_about(cat)} is new in plan B: \"{_short(s2.text)}\"",
                               method="sentence_align", source=[], target=[s2.clause_id], label=cat, evidence=ev))
    return out


_CUR_TAIL = re.compile(r"\s+(?:usd|eur|gbp|chf|jpy|cad|us\$)$", re.I)


def _table_finding(sa: list[Sent], sb: list[Sent], rows_a: list[int], rows_b: list[int], sec_ids_a, sec_ids_b) -> Finding | None:
    """One finding for all table line items of a matched section group."""
    def keyed(idx, ss):
        out, seen = {}, {}
        for n in idx:
            lab = _CUR_TAIL.sub("", X.row_label(ss[n].text))
            if not lab:
                continue
            k = seen.get(lab, 0)
            seen[lab] = k + 1
            out[(lab, k)] = n
        return out
    ka, kb = keyed(rows_a, sa), keyed(rows_b, sb)
    changed, removed, added = [], [], []
    for key in ka.keys() & kb.keys():
        fa = [f.raw for f in X.figures(sa[ka[key]].text)]
        fb = [f.raw for f in X.figures(sb[kb[key]].text)]
        if fa != fb and not _same_figures(sa[ka[key]].text, sb[kb[key]].text):
            changed.append({"row": key[0], "a": ", ".join(fa), "b": ", ".join(fb),
                            "a_text": sa[ka[key]].text, "b_text": sb[kb[key]].text})
    # rows whose labels differ only in wording and whose figures are the same value are the same row
    left_a = sorted(ka.keys() - kb.keys(), key=lambda k: ka[k])
    left_b = sorted(kb.keys() - ka.keys(), key=lambda k: kb[k])
    for k in list(left_a):
        for k2 in left_b:
            if E.compare_sentences(sa[ka[k]].text, sb[kb[k2]].text).same_substance:
                left_a.remove(k)
                left_b.remove(k2)
                break
    removed = [sa[ka[k]].text for k in left_a]
    added = [sb[kb[k]].text for k in left_b]
    if not (changed or removed or added):
        return None
    changed.sort(key=lambda c: c["row"])
    bits = []
    if changed:
        bits.append(f"{len(changed)} row(s) changed value")
    if added:
        bits.append(f"{len(added)} row(s) only in plan B")
    if removed:
        bits.append(f"{len(removed)} row(s) only in plan A")
    eg = "; ".join(f"{c['row']}: {c['a']} -> {c['b']}" for c in changed[:3])
    cat = X.category(" ".join(sa[n].text for n in rows_a[:20]) + " " + " ".join(sb[n].text for n in rows_b[:20]))
    src = sorted({sa[n].clause_id for n in rows_a})[:10]
    tgt = sorted({sb[n].clause_id for n in rows_b})[:10]
    return Finding(kind="table_changed", score=0.3 + min(0.3, 0.02 * (len(changed) + len(added) + len(removed))), method="table_rows",
                   label=cat, reason=f"Table figures about {_about(cat)}: {', '.join(bits)}" + (f" (e.g. {eg})." if eg else "."),
                   source=src, target=tgt,
                   evidence={"category": cat, "a_section": sec_ids_a, "b_section": sec_ids_b, "changed": changed[:40],
                             "only_in_a": removed[:40], "only_in_b": added[:40]})


def section_findings(sec_a: pl.DataFrame, sec_b: pl.DataFrame, al: Alignment) -> list[Finding]:
    out: list[Finding] = []
    for i, j, s, c in al.pairs:
        out.append(Finding(kind="section_matched", score=c, severity="info", method="hungarian_tfidf_title",
                           reason=f"\"{sec_a['title'][i]}\" lines up with \"{sec_b['title'][j]}\" (similarity {s:.2f}).",
                           source=[sec_a["section_id"][i]], target=[sec_b["section_id"][j]],
                           evidence={"similarity": s, "content": float(al.content[i, j]), "title": float(al.title[i, j]), "confidence": c}))
    for i, s in al.only_a:
        cat = X.category(sec_a["text"][i] + " " + sec_a["title"][i])
        out.append(Finding(kind="section_removed", score=0.35 + 0.6 * (1 - s) * _weight(cat), method="hungarian_tfidf_title", label=cat,
                           reason=f"Section \"{sec_a['title'][i]}\" in plan A has no matching section in plan B (best similarity {s:.2f}).",
                           source=[sec_a["section_id"][i]], target=[], evidence={"best_similarity": s, "category": cat, "chars": len(sec_a["text"][i])}))
    for j, s in al.only_b:
        cat = X.category(sec_b["text"][j] + " " + sec_b["title"][j])
        out.append(Finding(kind="section_added", score=0.35 + 0.6 * (1 - s) * _weight(cat), method="hungarian_tfidf_title", label=cat,
                           reason=f"Section \"{sec_b['title'][j]}\" is new in plan B (best similarity to plan A {s:.2f}).",
                           source=[], target=[sec_b["section_id"][j]], evidence={"best_similarity": s, "category": cat, "chars": len(sec_b["text"][j])}))
    for i, js in al.splits:
        out.append(Finding(kind="section_split", score=0.4, method="hungarian_tfidf_title",
                           reason=f"Section \"{sec_a['title'][i]}\" is spread over {len(js)} sections in plan B.",
                           source=[sec_a["section_id"][i]], target=[sec_b["section_id"][j] for j in js]))
    for is_, j in al.merges:
        out.append(Finding(kind="section_merged", score=0.4, method="hungarian_tfidf_title",
                           reason=f"{len(is_)} sections of plan A are combined in \"{sec_b['title'][j]}\" in plan B.",
                           source=[sec_a["section_id"][i] for i in is_], target=[sec_b["section_id"][j]]))
    return out


# --------------------------------------------------------------------------- named items

_ITEM_KINDS = {
    "option": (X.OPTIONS, "recovery_options", "recovery option"),
    "indicator": (X.INDICATORS, "indicators_thresholds", "indicator"),
    "scenario": (X.SCENARIOS, "scenarios", "scenario"),
    "strategy": (X.STRATEGIES, "resolution_strategy", "resolution strategy element"),
}


def _items_by_clause(clauses: pl.DataFrame, lexicon) -> dict[str, list[tuple[str, str]]]:
    """item -> [(clause_id, snippet sentence)]"""
    out: dict[str, list[tuple[str, str]]] = {}
    for cid, text in zip(clauses["clause_id"].to_list(), clauses["text"].to_list()):
        for s in X.sentences(text):
            for item in X.find_items(s, lexicon):
                out.setdefault(item, []).append((cid, s))
    return out


def item_differences(cl_a: pl.DataFrame, cl_b: pl.DataFrame) -> list[Finding]:
    out: list[Finding] = []
    for prefix, (lex, cat, noun) in _ITEM_KINDS.items():
        ia, ib = _items_by_clause(cl_a, lex), _items_by_clause(cl_b, lex)
        for item in sorted(set(ia) - set(ib)):
            ev = ia[item]
            out.append(Finding(kind=f"{prefix}_removed", score=min(0.95, 0.55 + 0.1 * len(ev)), method="lexicon", label=cat,
                               reason=f"The {noun} \"{item.replace('_', ' ')}\" appears in plan A ({len(ev)} mention(s)); plan B never uses these words, though it may say the same in others.",
                               source=sorted({c for c, _ in ev})[:10], target=[], evidence={"item": item, "category": cat, "a_examples": [s for _, s in ev[:3]]}))
        for item in sorted(set(ib) - set(ia)):
            ev = ib[item]
            out.append(Finding(kind=f"{prefix}_added", score=min(0.95, 0.55 + 0.1 * len(ev)), method="lexicon", label=cat,
                               reason=f"The {noun} \"{item.replace('_', ' ')}\" appears in plan B ({len(ev)} mention(s)); plan A never uses these words, though it may say the same in others.",
                               source=[], target=sorted({c for c, _ in ev})[:10], evidence={"item": item, "category": cat, "b_examples": [s for _, s in ev[:3]]}))
    # thresholds: indicators named in both, with different figures in trigger-context sentences
    ma = _threshold_values(cl_a)
    mb = _threshold_values(cl_b)
    for ind in sorted(set(ma) & set(mb)):
        va, vb = ma[ind], mb[ind]
        ka, kb = {E.figure_key(f) for f, _, _ in va}, {E.figure_key(f) for f, _, _ in vb}
        if ka and kb and ka != kb:
            old = sorted({f.raw for f, _, _ in va if E.figure_key(f) not in kb})
            new = sorted({f.raw for f, _, _ in vb if E.figure_key(f) not in ka})
            out.append(Finding(kind="threshold_changed", score=0.8, method="lexicon+figures", label="indicators_thresholds",
                               reason=f"Threshold figures for {ind.replace('_', ' ')} differ: plan A has {', '.join(old) or '-'}, plan B has {', '.join(new) or '-'}.",
                               source=sorted({c for _, c, _ in va})[:10], target=sorted({c for _, c, _ in vb})[:10],
                               evidence={"indicator": ind, "a_values": sorted({f.raw for f, _, _ in va}), "b_values": sorted({f.raw for f, _, _ in vb}),
                                         "a_examples": [s for _, _, s in va[:3]], "b_examples": [s for _, _, s in vb[:3]]}))
    # legal entities
    ea, eb = _entities_by_clause(cl_a), _entities_by_clause(cl_b)
    for n in sorted(set(ea) - set(eb)):
        name, cids = ea[n]
        out.append(Finding(kind="entity_removed", score=0.5 + min(0.3, 0.1 * len(cids)), method="entity_regex", label="structure_entities",
                           reason=f"Legal entity \"{name}\" is named in plan A and not in plan B.", source=cids[:10], target=[], evidence={"entity": name}))
    for n in sorted(set(eb) - set(ea)):
        name, cids = eb[n]
        out.append(Finding(kind="entity_added", score=0.5 + min(0.3, 0.1 * len(cids)), method="entity_regex", label="structure_entities",
                           reason=f"Legal entity \"{name}\" is named in plan B and not in plan A.", source=[], target=cids[:10], evidence={"entity": name}))
    return out


def _threshold_values(clauses: pl.DataFrame):
    out: dict[str, list] = {}
    for cid, text in zip(clauses["clause_id"].to_list(), clauses["text"].to_list()):
        for m in X.indicator_mentions(text):
            if not m.trigger_context:
                continue
            for f in X.threshold_figures(m.sentence, m.figures):
                if f.unit in ("%", "bps", "x"):
                    out.setdefault(m.indicator, []).append((f, cid, m.sentence))
    return out


def _entities_by_clause(clauses: pl.DataFrame) -> dict[str, tuple[str, list[str]]]:
    out: dict[str, tuple[str, list[str]]] = {}
    for cid, text in zip(clauses["clause_id"].to_list(), clauses["text"].to_list()):
        for e in X.entities(text):
            k = X.norm_entity(e)
            if k not in out:
                out[k] = (e, [])
            if cid not in out[k][1]:
                out[k][1].append(cid)
    return out


def _direction(old: list[str], new: list[str]) -> str | None:
    """'higher' / 'lower' when figures became others of the same kind, in the same order, all one way
    (EUR 800 million -> EUR 650 million; 11.5%, 10.5% -> 12%, 11%)."""
    from .equivalence import quantities

    if not old or len(old) != len(new):
        return None
    ways = set()
    for x, y in zip(old, new):
        qa, qb = quantities(x), quantities(y)
        if len(qa) != 1 or len(qb) != 1 or qa[0].dim != qb[0].dim or qa[0].value == qb[0].value:
            return None
        ways.add("higher" if qb[0].value > qa[0].value else "lower")
    return ways.pop() if len(ways) == 1 else None
