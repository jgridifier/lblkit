"""Redline on a domain its rules were not written on, plus meaning changes with no trigger word.

    python -m eval.suite.redline_heldout                # both CFTC/EU paraphrase texts, seeds 7, 8, 9
    python -m eval.suite.redline_heldout --seeds 1      # dev seed (used while writing the rules)
    python -m eval.suite.redline_heldout --degree       # quantifier / urgency / exclusivity edits

The rules in lblkit.redline.classify were written and checked on CFPB regulations
(benchmarks/redline). Here the same planted edits from benchmarks/redline/synthetic_eval.py go into
the EU margin RTS and the CFTC margin rule (the repo's paraphrased texts), which the rules never saw.
Five more edit types change meaning without any word the original rules look for:

    bound_flip        at least <-> at most, not less than <-> not more than, minimum <-> maximum
    time_flip         before <-> after, no later than -> no earlier than, prior to -> after
    condition_flip    if <-> unless, only if -> unless
    connective_flip   one "and" -> "or" (all conditions -> any condition) or "or" -> "and"
    party_flip        the two named parties of a clause swap places (who must do what to whom)
    quantifier_flip   all / every / each -> some
    urgency_flip      immediately / promptly / timely -> as soon as practicable / within a reasonable period
    exclusivity_flip  solely / exclusively / only -> primarily

These were written before the new checks were. Seed 1 was used while writing them; seeds 7-9 are
the report. Truth and scoring are synthetic_eval's own (`build`, `evaluate`).
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks" / "redline"))

import synthetic_eval as SE  # noqa: E402
from lblkit import load_corpus  # noqa: E402
from lblkit.redline import compare  # noqa: E402

DATA = ROOT / "benchmarks" / "cftc_eu_margin" / "data"


def _swap_once(pairs, t):
    for a, b in pairs:
        m = re.search(rf"\b{a}\b", t, re.I)
        if m:
            rep = b if m.group(0)[0].islower() else b[0].upper() + b[1:]
            return t[: m.start()] + rep + t[m.end():]
    return None


def e_bound(t):
    return _swap_once([("at least", "at most"), ("at most", "at least"), ("not less than", "not more than"),
                       ("not more than", "not less than"), ("no less than", "no more than"),
                       ("no more than", "no less than"), ("minimum", "maximum"), ("maximum", "minimum")], t)


def e_time(t):
    return _swap_once([("no later than", "no earlier than"), ("prior to", "after"), ("before", "after"),
                       ("after", "before")], t)


def e_condition(t):
    return _swap_once([("only if", "unless"), ("unless", "if"), ("if", "unless")], t)


def e_connective(t):
    m = re.search(r"\b(\w+) and (\w+)\b", t)
    if m and m.group(1).lower() not in ("terms", "between") :
        return t[: m.start()] + f"{m.group(1)} or {m.group(2)}" + t[m.end():]
    m = re.search(r"\b(\w+) or (\w+)\b", t)
    if m:
        return t[: m.start()] + f"{m.group(1)} and {m.group(2)}" + t[m.end():]
    return None


PARTIES = ["covered swap entity", "counterparty", "collecting counterparty", "posting counterparty", "custodian",
           "competent authority", "financial end user", "Commission", "dealer", "third party"]


def e_party(t):
    found = [(m.start(), p) for p in PARTIES for m in [re.search(rf"\b{re.escape(p)}\b", t)] if m]
    names = []
    for _, p in sorted(found):
        if p not in names and not any(p in q or q in p for q in names):
            names.append(p)
    if len(names) < 2:
        return None
    a, b = names[0], names[1]
    return re.sub(rf"\b({re.escape(a)}|{re.escape(b)})\b", lambda m: b if m.group(0) == a else a, t)


def e_quantifier(t):  # all of them -> some of them
    return _swap_once([("all", "some"), ("every", "some"), ("each", "some")], t)


def e_urgency(t):  # a hard clock -> a soft one
    return _swap_once([("immediately", "as soon as practicable"), ("promptly", "within a reasonable period"),
                       ("without undue delay", "within a reasonable period"), ("timely", "eventual")], t)


def e_exclusivity(t):  # only this -> mostly this
    m = re.search(r"\b(solely|exclusively)\b", t, re.I)
    if m:
        return t[: m.start()] + "primarily" + t[m.end():]
    m = re.search(r"\bonly\b(?! if\b)", t)
    if m:
        return t[: m.start()] + "primarily" + t[m.end():]
    return None


SILENT = {
    "bound_flip": (e_bound, {"threshold_changed", "condition_changed"}, True),
    "time_flip": (e_time, {"condition_changed", "date_changed"}, True),
    "condition_flip": (e_condition, {"condition_changed", "scope_changed"}, True),
    "connective_flip": (e_connective, {"condition_changed", "scope_changed"}, True),
    "party_flip": (e_party, {"party_changed"}, True),
}

# --degree: three more silent kinds, run with the editorial and neutral controls only, so the
# numbers above stay comparable. Written before any check for them (Dec 21); seed 1 was used to
# develop the checks and seeds 7-9 are the report.
DEGREE = {
    "quantifier_flip": (e_quantifier, {"scope_changed", "condition_changed"}, True),
    "urgency_flip": (e_urgency, {"condition_changed", "date_changed"}, True),
    "exclusivity_flip": (e_exclusivity, {"scope_changed", "condition_changed"}, True),
}


def rows_of(path: Path) -> list[dict]:
    df = load_corpus(path)
    return [{"label": c.split(":", 1)[-1], "kind": "para", "level": 0, "text": t}
            for c, t in zip(df["clause_id"].to_list(), df["text"].to_list())]


def run(seeds: list[int], per_type: int = 8, degree: bool = False) -> pl.DataFrame:
    edits = ({k: SE.EDITS[k] for k in ("editorial", "neutral_wording")} | DEGREE
             if degree else {**SE.EDITS, **SILENT})
    out = []
    saved = SE.EDITS
    SE.EDITS = edits
    try:
        for doc in ("eu_paraphrase.md", "us_paraphrase.md"):
            rows = rows_of(DATA / doc)
            for seed in seeds:
                new_rows, truth = SE.build(rows, per_type, seed)
                old_txt = "\n\n".join(r["text"] for r in rows) + "\n"
                new_txt = "\n\n".join(r["text"] for r in new_rows) + "\n"
                res = compare(old_txt, new_txt, old_id="orig", new_id="edited")
                per, misses, spurious = SE.evaluate(res, truth)
                f_by = {}
                for f in res.findings:
                    for k in ("new_text", "old_text"):
                        if f.evidence.get(k):
                            f_by.setdefault(SE.norm_key(f.evidence[k]), []).append(f)
                material = Counter()
                for t in truth:
                    fs = f_by.get(SE.norm_key(t["new"] or ""), []) + f_by.get(SE.norm_key(t["old"] or ""), [])
                    if t["material"] and any(f.severity in ("high", "medium") for f in fs):
                        material[t["type"]] += 1
                for typ, c in per.items():
                    out.append((doc.split("_")[0], seed, typ, c["n"], c["kind_hit"], c["any_hit"],
                                material[typ], c["overstated"]))
                out.append((doc.split("_")[0], seed, "(spurious material elsewhere)", len(spurious), 0, 0, 0, 0))
    finally:
        SE.EDITS = saved
    return pl.DataFrame(out, schema=["doc", "seed", "type", "n", "kind_hit", "any_hit", "flagged_material",
                                     "overstated"], orient="row")


def summary(df: pl.DataFrame) -> pl.DataFrame:
    return (df.group_by("type").agg(pl.col("n", "kind_hit", "any_hit", "flagged_material", "overstated").sum())
            .sort("type"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="7,8,9")
    ap.add_argument("--out", default=None)
    ap.add_argument("--degree", action="store_true", help="quantifier, urgency and exclusivity edits")
    a = ap.parse_args(argv)
    s = summary(run([int(x) for x in a.seeds.split(",")], degree=a.degree))
    with pl.Config(tbl_rows=40):
        print(s)
    if a.out:
        s.write_csv(a.out)


if __name__ == "__main__":
    main()
