"""Benchmark lblkit.gaps on EU margin rules (RTS 2016/2251) vs CFTC margin rules (17 CFR 23.150-23.161).

Ground truth is the element-level crosswalk in crosswalk.json, taken from the CFTC's 2017
comparability determination for the EU margin rules. Unlike the NIST benchmark, the two texts
were written separately, by different drafters, in different legal styles, so this is the
cross-jurisdiction case lblkit is meant for.

Text caveat: data/eu_paraphrase.md and data/us_paraphrase.md are close paraphrases, not the official wording (see
data/*_provenance.md). Paragraph structure, numbers and cross-references are kept. Numbers
here measure the method on paraphrased text and may move on the official text.

  R1 align    for each EU clause in a cited element, rank all US clauses. Is a clause from the
              same element in the top k? Also at section level (rank the 12 CFR sections).
              TF-IDF alone and with a 14-entry EU/US glossary.
  R2 weak     analyst-style mapping: each EU clause in an element linked to its best US clause
              inside that element. Rewire 10% of links to a US clause of another element,
              random (easy) or the most similar one (hard). 20 seeds.
  R3 issues   audit the clean mapping. Where do conflict / direction / partial flags land:
              elements with differences the CFTC noted vs elements with none noted?
  R4 gaps     uncovered EU clauses in articles the determination never cites. What does the
              audit call them (likely gap vs missing link) and where does it point?

  The determination cites whole articles and CFR paragraphs, so the clause-level mapping in
  R2-R4 is my inference (best clause inside the element). U1-U4 repeat the tests at the
  determination's own granularity: EU article (or annex) vs top-level CFR paragraph
  (23.15N(x), or one definition in 23.151).

    python benchmarks/cftc_eu_margin/run.py [--seeds 20] [--text paraphrase|official]

--text official runs the same tests on the official wording, fetched by fetch_official.py into
data/*_official.md (provenance in data/official_provenance.json), and writes results_official.json.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import polars as pl

from lblkit import load_corpus
from lblkit.gaps import audit
from lblkit.gaps.calibrate import auc
from lblkit.gaps.text import Vectorizer, _kernel_cosine, apply_synonyms

HERE = Path(__file__).parent
DATA = HERE / "data"

# EU term -> shared term, US term -> shared term. Written from the two rulebooks' vocabulary;
# no term is taken from the determination's crosswalk.
GLOSSARY = {
    "covered swap entity": "counterparty",
    "covered swap entities": "counterparty",
    "CSE": "counterparty",
    "non-centrally cleared OTC derivative contracts": "uncleared swap",
    "non-centrally cleared OTC derivative contract": "uncleared swap",
    "non-centrally cleared OTC derivatives": "uncleared swap",
    "OTC derivative contracts": "swap",
    "OTC derivative contract": "swap",
    "intragroup transactions": "affiliate swap",
    "intragroup transaction": "affiliate swap",
    "same group": "margin affiliate",
    "margin period of risk": "time horizon",
    "financial counterparties": "financial end user",
    "financial counterparty": "financial end user",
    "third country": "foreign jurisdiction",
    "third-country": "foreign jurisdiction",
    "competent authorities": "regulator",
    "competent authority": "regulator",
}


def unit_of(local: str, units: list[str]) -> str | None:
    for u in units:
        if local == u or (local.startswith(u) and local[len(u)] in "( ¶#"):
            return u
    return None


def section_of(local: str) -> str:
    m = re.match(r"§ 23\.\d+|Article \d+|Annex [IVX]+", local)
    return m.group(0) if m else local


TEXTS = ("paraphrase", "official")


def text_choice(text: str | None = None) -> str:
    """Which wording to use: the argument, else $LBLKIT_MARGIN_TEXT, else the paraphrase."""
    t = text or os.environ.get("LBLKIT_MARGIN_TEXT") or "paraphrase"
    if t not in TEXTS:
        raise ValueError(f"text must be one of {TEXTS}, not {t!r}")
    if not (DATA / f"eu_{t}.md").exists():
        raise FileNotFoundError(f"data/eu_{t}.md is missing; run benchmarks/cftc_eu_margin/fetch_official.py first")
    return t


def load(text: str | None = None):
    t = text_choice(text)
    eu = load_corpus(DATA / f"eu_{t}.md", doc_id="eu")
    us = load_corpus(DATA / f"us_{t}.md", doc_id="us")
    cw = json.loads((HERE / "crosswalk.json").read_text())["elements"]
    return eu, us, cw


def membership(eu, us, cw):
    """element id per clause (None when the clause is in no cited unit)."""
    def assign(df, side):
        out = {}
        for cid in df["clause_id"].to_list():
            local = cid.split(":", 1)[1]
            for e in cw:
                if unit_of(local, e[side]):
                    out.setdefault(cid, []).append(e["id"])
        return out

    return assign(eu, "eu"), assign(us, "us")


def sim_matrix(eu, us, glossary=None):
    a = [apply_synonyms(t, glossary) for t in eu["text"].to_list()]
    b = [apply_synonyms(t, glossary) for t in us["text"].to_list()]
    vec = Vectorizer().fit(a + b)
    return _kernel_cosine(vec.transform(a), vec.transform(b))


# ----------------------------------------------------------------------------- R1


def r1_align(eu, us, cw, eu_el, us_el, tiers=("A",)):
    keep = {e["id"] for e in cw if e["tier"] in tiers}
    uids = us["clause_id"].to_list()
    usec = [section_of(c.split(":", 1)[1]) for c in uids]
    secs = sorted(set(usec))
    out = {}
    for name, gl in (("tfidf", None), ("tfidf+glossary", GLOSSARY)):
        S = sim_matrix(eu, us, gl)
        hits = {k: [] for k in (1, 3, 5, 10)}
        sec_hits = {k: [] for k in (1, 3)}
        rand = []
        for i, cid in enumerate(eu["clause_id"].to_list()):
            els = [e for e in eu_el.get(cid, []) if e in keep]
            if not els:
                continue
            good = np.array([bool(set(us_el.get(u, [])) & set(els)) for u in uids])
            if not good.any():
                continue
            order = np.argsort(-S[i])
            for k in hits:
                hits[k].append(bool(good[order[:k]].any()))
            rand.append(float(good.mean()))
            good_secs = {usec[j] for j in np.flatnonzero(good)}
            best = {s: 0.0 for s in secs}
            for j, s in enumerate(usec):
                best[s] = max(best[s], float(S[i, j]))
            ranked = sorted(secs, key=lambda s: -best[s])
            for k in sec_hits:
                sec_hits[k].append(bool(set(ranked[:k]) & good_secs))
        out[name] = {
            "eu_clauses": len(rand),
            **{f"hit@{k}": float(np.mean(v)) for k, v in hits.items()},
            **{f"section_hit@{k}": float(np.mean(v)) for k, v in sec_hits.items()},
        }
        out["random_hit@1"] = float(np.mean(rand))
        out["random_hit@10"] = float(np.mean([1 - (1 - p) ** 10 for p in rand]))
        out["sections"] = len(secs)
    return out


# ----------------------------------------------------------------------------- mapping


def gold_mapping(eu, us, cw, eu_el, us_el, S, tiers=("A", "B")):
    """Each EU clause in an element -> its most similar US clause inside that element."""
    keep = {e["id"] for e in cw if e["tier"] in tiers}
    uids = us["clause_id"].to_list()
    rows = []
    for i, cid in enumerate(eu["clause_id"].to_list()):
        for el in eu_el.get(cid, []):
            if el not in keep:
                continue
            cand = [j for j, u in enumerate(uids) if el in us_el.get(u, [])]
            if not cand:
                continue
            j = max(cand, key=lambda j: S[i, j])
            rows.append({"source_id": cid, "target_id": uids[j], "element": el})
    return pl.DataFrame(rows).unique(subset=["source_id", "target_id"], keep="first", maintain_order=True)


# ----------------------------------------------------------------------------- R2


def r2_weak(eu, us, gold, us_el, S, seed, hard, frac=0.1):
    rng = random.Random(seed)
    uids = us["clause_id"].to_list()
    eidx = {c: i for i, c in enumerate(eu["clause_id"].to_list())}
    rows = gold.to_dicts()
    bad = set(rng.sample(range(len(rows)), max(1, int(round(frac * len(rows))))))
    out = []
    for k, r in enumerate(rows):
        if k in bad:
            el = r["element"]
            pool = [j for j, u in enumerate(uids) if el not in us_el.get(u, [])]
            if hard:
                i = eidx[r["source_id"]]
                j = max(pool, key=lambda j: S[i, j])
            else:
                j = rng.choice(pool)
            out.append({"source_id": r["source_id"], "target_id": uids[j], "correct": False})
        else:
            out.append({"source_id": r["source_id"], "target_id": r["target_id"], "correct": True})
    mc = pl.DataFrame(out).unique(subset=["source_id", "target_id"], keep="first", maintain_order=True)
    res = audit(eu, us, mc.select("source_id", "target_id"), checks=("weak",), seed=seed)
    lt = res.link_table.join(mc, on=["source_id", "target_id"])
    wrong = (~lt["correct"]).to_numpy()
    raw = lt["weak_raw"].to_numpy()
    k = int(wrong.sum())
    flagged = {(f.source[0], f.target[0]) for f in res.findings if f.kind == "weak_link"}
    fl = np.array([(a, b) in flagged for a, b in zip(lt["source_id"], lt["target_id"])])
    return {
        "links": lt.height,
        "wrong": k,
        "auc_weak_score": auc(raw, wrong),
        "auc_similarity_only": auc(-lt["sim"].to_numpy(), wrong),
        "precision_at_k": float(wrong[np.argsort(-raw)[:k]].mean()),
        "flag_precision": float((fl & wrong).sum() / max(fl.sum(), 1)),
        "flag_recall": float((fl & wrong).sum() / max(k, 1)),
    }


def summarize(runs):
    keys = runs[0].keys()
    return {k: {"mean": float(np.mean([r[k] for r in runs])), "sd": float(np.std([r[k] for r in runs]))} for k in keys}


# ----------------------------------------------------------------------------- R3 / R4


def r3_r4(eu, us, cw, gold, eu_el):
    res = audit(eu, us, gold.select("source_id", "target_id"), direction="all", seed=0)
    lt = res.link_table.join(gold.select("source_id", "target_id", "element"), on=["source_id", "target_id"])
    diff_el = {e["id"] for e in cw if e["diffs"]}
    per = []
    issue_links = set()
    for f in res.findings:
        if f.kind in ("conflict", "partial_coverage") or (f.kind == "direction" and f.label in ("narrower", "broader", "conflict")):
            for s in f.source:
                for t in (f.target or []):
                    issue_links.add((s, t))
                if f.kind == "partial_coverage":
                    issue_links.add((s, "*"))
    for e in cw:
        sub = lt.filter(pl.col("element") == e["id"])
        n = sub.height
        flagged = sum(1 for s, t in zip(sub["source_id"], sub["target_id"]) if (s, t) in issue_links or (s, "*") in issue_links)
        per.append(
            {
                "element": e["id"],
                "tier": e["tier"],
                "noted_differences": len(e["diffs"]),
                "links": n,
                "flagged_links": flagged,
                "conflicts": int(sum(1 for c in sub["conflicts"].to_list() if c)),
                "direction": dict(sorted(sub["direction"].value_counts().iter_rows())),
            }
        )
    with_d = [p for p in per if p["noted_differences"]]
    without = [p for p in per if not p["noted_differences"]]
    rate = lambda ps: sum(p["flagged_links"] for p in ps) / max(sum(p["links"] for p in ps), 1)
    weak_clean = [
        {"source": f.source[0], "target": f.target[0], "score": round(f.score, 3), "reason": f.reason}
        for f in res.findings
        if f.kind == "weak_link"
    ]
    conflicts = [
        {"source": f.source[0], "target": f.target[0], "reason": f.reason}
        for f in res.findings
        if f.kind == "conflict"
    ]
    # R4: uncovered EU clauses, grouped by whether the determination cites their unit
    cited = set(eu_el)
    unc = []
    for f in res.findings:
        if f.kind != "uncovered":
            continue
        cid = f.source[0]
        cands = (f.evidence or {}).get("candidates") or [{}]
        bc = cands[0]
        unc.append(
            {
                "clause": cid,
                "article": section_of(cid.split(":", 1)[1]),
                "cited_in_determination": cid in cited,
                "label": f.label,
                "score": round(f.score, 3),
                "best_us": bc.get("target_id"),
            }
        )
    arts = {}
    for u in unc:
        a = arts.setdefault(u["article"], {"clauses": 0, "likely_gap": 0, "missing_link": 0, "undetermined": 0, "best_us_sections": {}})
        a["clauses"] += 1
        a[u["label"]] = a.get(u["label"], 0) + 1
        if u["best_us"]:
            s = section_of(u["best_us"].split(":", 1)[1])
            a["best_us_sections"][s] = a["best_us_sections"].get(s, 0) + 1
    return {
        "per_element": per,
        "flag_rate_elements_with_noted_differences": rate(with_d),
        "flag_rate_elements_without": rate(without),
        "conflicts": conflicts,
        "weak_flags_on_clean_mapping": weak_clean,
        "uncovered_total": len(unc),
        "uncovered_in_cited_units": sum(u["cited_in_determination"] for u in unc),
        "uncovered_by_article": arts,
        "summary": res.summary,
    }


# ----------------------------------------------------------------------------- unit level


def _top_us(local: str) -> str:
    m = re.match(r'§ 23\.151 "[^"]+"|§ 23\.\d+(?:\([a-z]\))?', local)
    return m.group(0) if m else local


def unit_corpora(eu, us):
    def group(df, key):
        g = (
            df.with_columns(pl.col("clause_id").map_elements(lambda c: key(c.split(":", 1)[1]), return_dtype=pl.String).alias("u"))
            .group_by("u", maintain_order=True)
            .agg(pl.col("text").str.join(" "))
        )
        return pl.DataFrame({"clause_id": g["u"], "text": g["text"]})

    return group(eu, section_of), group(us, _top_us)


def unit_gold(eu_u, us_u, cw, tiers=("A", "B")):
    uids = us_u["clause_id"].to_list()
    rows = []
    for e in cw:
        if e["tier"] not in tiers:
            continue
        arts = sorted({section_of(u) for u in e["eu"]})
        tops = set()
        for u in e["us"]:
            for t in uids:
                if unit_of(t, [u]) or unit_of(u, [t]) or t == u:
                    tops.add(t)
        for a in arts:
            for t in sorted(tops):
                rows.append({"source_id": a, "target_id": t, "element": e["id"], "tier": e["tier"]})
    return pl.DataFrame(rows).unique(subset=["source_id", "target_id"], keep="first", maintain_order=True)


def u1_align(eu_u, us_u, ug, tiers=("A",)):
    good = {}
    for r in ug.filter(pl.col("tier").is_in(list(tiers))).iter_rows(named=True):
        good.setdefault(r["source_id"], set()).add(r["target_id"])
    sids, uids = eu_u["clause_id"].to_list(), us_u["clause_id"].to_list()
    out = {}
    for name, gl in (("tfidf", None), ("tfidf+glossary", GLOSSARY)):
        S = sim_matrix(eu_u, us_u, gl)
        hits = {k: [] for k in (1, 3, 5, 10)}
        rand = []
        for i, a in enumerate(sids):
            if a not in good:
                continue
            g = np.array([u in good[a] for u in uids])
            order = np.argsort(-S[i])
            for k in hits:
                hits[k].append(bool(g[order[:k]].any()))
            rand.append(float(g.mean()))
        out[name] = {"eu_articles": len(rand), **{f"hit@{k}": float(np.mean(v)) for k, v in hits.items()}}
    out["random_hit@1"] = float(np.mean(rand))
    out["random_hit@3"] = float(np.mean([1 - (1 - p) ** 3 for p in rand]))
    out["us_units"] = len(uids)
    return out


def u2_weak(eu_u, us_u, ug, S, seed, hard, frac=0.1):
    rng = random.Random(seed)
    uids = us_u["clause_id"].to_list()
    sidx = {c: i for i, c in enumerate(eu_u["clause_id"].to_list())}
    el_targets = {}
    for r in ug.iter_rows(named=True):
        el_targets.setdefault(r["element"], set()).add(r["target_id"])
    rows = ug.to_dicts()
    bad = set(rng.sample(range(len(rows)), max(1, int(round(frac * len(rows))))))
    out = []
    for k, r in enumerate(rows):
        if k in bad:
            pool = [j for j, u in enumerate(uids) if u not in el_targets[r["element"]]]
            j = max(pool, key=lambda j: S[sidx[r["source_id"]], j]) if hard else rng.choice(pool)
            out.append({"source_id": r["source_id"], "target_id": uids[j], "correct": False})
        else:
            out.append({"source_id": r["source_id"], "target_id": r["target_id"], "correct": True})
    mc = pl.DataFrame(out).unique(subset=["source_id", "target_id"], keep="first", maintain_order=True)
    res = audit(eu_u, us_u, mc.select("source_id", "target_id"), checks=("weak",), seed=seed)
    lt = res.link_table.join(mc, on=["source_id", "target_id"])
    wrong = (~lt["correct"]).to_numpy()
    raw = lt["weak_raw"].to_numpy()
    k = int(wrong.sum())
    flagged = {(f.source[0], f.target[0]) for f in res.findings if f.kind == "weak_link"}
    fl = np.array([(a, b) in flagged for a, b in zip(lt["source_id"], lt["target_id"])])
    return {
        "links": lt.height,
        "wrong": k,
        "auc_weak_score": auc(raw, wrong),
        "auc_similarity_only": auc(-lt["sim"].to_numpy(), wrong),
        "precision_at_k": float(wrong[np.argsort(-raw)[:k]].mean()),
        "flag_precision": float((fl & wrong).sum() / max(fl.sum(), 1)),
        "flag_recall": float((fl & wrong).sum() / max(k, 1)),
    }


def u3_u4(eu_u, us_u, cw, ug):
    res = audit(eu_u, us_u, ug.select("source_id", "target_id"), direction="all", seed=0)
    lt = res.link_table.join(ug.select("source_id", "target_id", "element"), on=["source_id", "target_id"])
    per = []
    for e in cw:
        sub = lt.filter(pl.col("element") == e["id"])
        per.append(
            {
                "element": e["id"],
                "tier": e["tier"],
                "noted_differences": len(e["diffs"]),
                "links": sub.height,
                "direction": dict(sorted(sub["direction"].value_counts().iter_rows())),
                "conflicts": [c for c in sub["conflicts"].to_list() if c],
            }
        )
    weak = [{"source": f.source[0], "target": f.target[0], "reason": f.reason} for f in res.findings if f.kind == "weak_link"]
    cited = set(ug["source_id"])
    unc = []
    for f in res.findings:
        if f.kind != "uncovered":
            continue
        c = (f.evidence or {}).get("candidates") or [{}]
        unc.append({"article": f.source[0], "cited": f.source[0] in cited, "label": f.label,
                    "p": round((f.evidence or {}).get("p", float("nan")), 3),
                    "best_us": [x.get("target_id") for x in c[:3]]})
    others = [
        {"kind": f.kind, "source": f.source, "target": f.target, "reason": f.reason}
        for f in res.findings
        if f.kind in ("combination_gap", "gap_pattern", "inconsistent_coverage", "conflict")
    ]
    return {"per_element": per, "weak_flags_on_clean_mapping": weak, "uncovered": unc, "other_findings": others,
            "summary": res.summary}


def checks(text: str | None = None) -> dict:
    """The conflict and direction checks alone (R3), on one wording; compared across wordings by --checks."""
    t = text_choice(text)
    eu, us, cw = load(t)
    eu_el, us_el = membership(eu, us, cw)
    gold = gold_mapping(eu, us, cw, eu_el, us_el, sim_matrix(eu, us))
    r = r3_r4(eu, us, cw, gold, eu_el)
    links = sum(p["links"] for p in r["per_element"])
    flags = sum(p["conflicts"] for p in r["per_element"])
    return {"text": t, "eu_clauses": eu.height, "us_clauses": us.height, "links": links,
            "conflict_flags_on_comparable_links": flags, "conflict_false_alarm_rate": flags / max(links, 1),
            "direction_labels": r["summary"]["direction_labels"],
            "flag_rate_elements_with_noted_differences": r["flag_rate_elements_with_noted_differences"],
            "flag_rate_elements_without": r["flag_rate_elements_without"],
            "conflicts": r["conflicts"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--text", choices=TEXTS, help="wording to test (default: $LBLKIT_MARGIN_TEXT or paraphrase)")
    ap.add_argument("--checks", action="store_true",
                    help="run only the conflict and direction checks on every wording present; write checks.json")
    a = ap.parse_args(argv)
    if a.checks:
        got = {t: checks(t) for t in TEXTS if (DATA / f"eu_{t}.md").exists()}
        (HERE / "checks.json").write_text(json.dumps(got, indent=2, ensure_ascii=False))
        keys = ("links", "conflict_flags_on_comparable_links", "flag_rate_elements_with_noted_differences",
                "flag_rate_elements_without", "direction_labels")
        for k in keys:
            print(f"{k:<45}", "  ".join(f"{t}: {got[t][k] if not isinstance(got[t][k], float) else round(got[t][k], 3)}" for t in got))
        return
    t0 = time.time()
    text = text_choice(a.text)
    eu, us, cw = load(text)
    eu_el, us_el = membership(eu, us, cw)
    out = {
        "corpora": {"eu_clauses": eu.height, "us_clauses": us.height,
                    "eu_in_elements": len(eu_el), "us_in_elements": len(us_el)},
        "R1_align_tierA": r1_align(eu, us, cw, eu_el, us_el, ("A",)),
        "R1_align_tierAB": r1_align(eu, us, cw, eu_el, us_el, ("A", "B")),
    }
    S = sim_matrix(eu, us)
    gold = gold_mapping(eu, us, cw, eu_el, us_el, S)
    out["gold_links"] = gold.height
    for hard in (False, True):
        runs = [r2_weak(eu, us, gold, us_el, S, s, hard) for s in range(a.seeds)]
        out[f"R2_weak_{'hard' if hard else 'random'}"] = summarize(runs)
    out["R3_R4"] = r3_r4(eu, us, cw, gold, eu_el)
    eu_u, us_u = unit_corpora(eu, us)
    ug = unit_gold(eu_u, us_u, cw)
    Su = sim_matrix(eu_u, us_u)
    out["units"] = {"eu_units": eu_u.height, "us_units": us_u.height, "gold_links": ug.height}
    out["U1_align_tierA"] = u1_align(eu_u, us_u, ug, ("A",))
    out["U1_align_tierAB"] = u1_align(eu_u, us_u, ug, ("A", "B"))
    for hard in (False, True):
        runs = [u2_weak(eu_u, us_u, ug, Su, s, hard) for s in range(a.seeds)]
        out[f"U2_weak_{'hard' if hard else 'random'}"] = summarize(runs)
    out["U3_U4"] = u3_u4(eu_u, us_u, cw, ug)
    sfx = "" if text == "paraphrase" else f"_{text}"  # the paraphrase files keep their old names
    ug.write_csv(HERE / f"gold_mapping_units{sfx}.csv")
    out["seconds"] = round(time.time() - t0, 1)
    out["text"] = text
    (HERE / f"results{sfx}.json").write_text(json.dumps(out, indent=2, default=str))
    gold.write_csv(HERE / f"gold_mapping{sfx}.csv")
    brief = lambda d: {k: (round(v["mean"], 3) if isinstance(v, dict) and "mean" in v else v) for k, v in d.items()}  # noqa: E731
    for k, v in out.items():
        if k not in ("R3_R4", "U3_U4"):
            print(k, json.dumps(brief(v) if isinstance(v, dict) else v, default=str))
    r = out["R3_R4"]
    print("R3 flag rate with noted differences", round(r["flag_rate_elements_with_noted_differences"], 3),
          "without", round(r["flag_rate_elements_without"], 3))
    for p in r["per_element"]:
        print(p)
    print("conflicts", r["conflicts"])
    print("uncovered", r["uncovered_total"], "in cited units", r["uncovered_in_cited_units"])
    for k, v in r["uncovered_by_article"].items():
        print(k, v)


if __name__ == "__main__":
    main()
