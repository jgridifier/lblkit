"""Synthetic edits with exact truth: classification precision and recall per change type.

Takes one real regulation version (public CFPB RegML), applies known edits to chosen
paragraphs (shall to may, number changes, dates, scope words, insertions, deletions,
moves, editorial fixes, neutral rewording), and checks that the redline reports each edit
with the expected kind at the right place, and reports nothing material elsewhere.

    python synthetic_eval.py --xml /path/to/regulation/1005/2018-01305.xml --per-type 15
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from cfpb_render import lines_of  # noqa: E402
from lblkit.redline import compare  # noqa: E402
from lblkit.redline.text import norm_key  # noqa: E402

MONTHS = "January February March April May June July August September October November December".split()


def _sub_once(rx, repl, text):
    m = re.search(rx, text)
    if not m:
        return None
    return text[: m.start()] + (repl(m) if callable(repl) else repl) + text[m.end():]


# Each edit: (name, applies(text)->new text or None, expected kinds (any of), material?)
def e_shall_may(t):
    return _sub_once(r"\bshall(?! not)\b", "may", t)


def e_may_shall(t):
    if re.search(r"\bmay not\b", t):
        return None
    return _sub_once(r"\bmay\b(?= [a-z]+)", "shall", t)


def e_insert_not(t):
    return _sub_once(r"\bshall(?! not)\b", "shall not", t)


def e_number(t):
    def r(m):
        n = int(m.group(1))
        return f"{n + max(1, n // 2)} {m.group(2)}"
    return _sub_once(r"\b(\d{1,4}) (days|months|years|percent|business days|calendar days)\b", r, t)


def e_dollar(t):
    def r(m):
        v = int(m.group(1).replace(",", ""))
        return f"${v * 2:,}"
    return _sub_once(r"\$(\d{1,3}(?:,\d{3})*)(?![\d.,]*\d)", r, t)


def e_date(t):
    def r(m):
        return f"{m.group(1)} {m.group(2)}, {int(m.group(3)) + 1}"
    return _sub_once(r"\b(" + "|".join(MONTHS) + r") (\d{1,2}), (\d{4})\b", r, t)


def e_scope_narrow(t):
    if len(t) < 120 or not re.search(r"\.\s*$", t):
        return None
    return re.sub(r"\.\s*$", ", except as otherwise provided by the Bureau.", t)


def e_scope_broad(t):
    return _sub_once(r"\bany ([a-z]+) that\b", lambda m: f"any {m.group(1)}, including any affiliate, that", t)


def e_editorial(t):
    # punctuation and case only
    if ", " not in t:
        return None
    return t.replace(", ", "; ", 1)


def e_neutral(t):
    for a, b in (("consumer", "customer"), ("institution", "entity"), ("information", "data")):
        if re.search(rf"\b{a}\b", t):
            return _sub_once(rf"\b{a}\b", b, t)
    return None


EDITS = {
    "shall_to_may": (e_shall_may, {"deontic_shift"}, True),
    "may_to_shall": (e_may_shall, {"deontic_shift", "obligation_added"}, True),
    "insert_not": (e_insert_not, {"deontic_shift", "negation_change"}, True),
    "number_change": (e_number, {"threshold_changed", "number_changed"}, True),
    "dollar_change": (e_dollar, {"threshold_changed", "number_changed"}, True),
    "date_change": (e_date, {"date_changed"}, True),
    "scope_narrow": (e_scope_narrow, {"scope_changed"}, True),
    "scope_broad": (e_scope_broad, {"scope_changed"}, True),
    "editorial": (e_editorial, {"editorial"}, False),
    "neutral_wording": (e_neutral, {"text_modified", "definition_changed"}, False),
}
STRUCT = {
    "insert_obligation": ({"obligation_added"}, True),
    "delete_obligation": ({"obligation_removed"}, True),
    "move_paragraph": ({"clause_moved"}, False),
}
MATERIAL = {"deontic_shift", "obligation_added", "obligation_removed", "negation_change", "threshold_changed",
            "number_changed", "date_changed", "scope_changed", "definition_changed", "definition_added",
            "definition_removed", "clause_added", "clause_deleted"}


def build(rows, per_type: int, seed: int):
    rnd = random.Random(seed)
    paras = [k for k, r in enumerate(rows) if r["kind"] == "para" and len(r["text"]) > 60]
    # keep edited paragraphs apart so findings map cleanly
    used: set[int] = set()

    def free(k):
        return all(abs(k - u) > 2 for u in used)

    new = [dict(r) for r in rows]
    truth = []  # {type, expected, material, key_new, key_old}
    for name, (fn, expected, material) in EDITS.items():
        order = paras[:]
        rnd.shuffle(order)
        n = 0
        for k in order:
            if n >= per_type:
                break
            if not free(k):
                continue
            out = fn(rows[k]["text"])
            if not out or out == rows[k]["text"]:
                continue
            # skip paragraphs whose text exists twice: ambiguous truth
            if sum(1 for r in rows if r["text"] == rows[k]["text"]) > 1:
                continue
            new[k]["text"] = out
            used.add(k)
            truth.append({"type": name, "expected": sorted(expected), "material": material,
                          "old": rows[k]["text"], "new": out, "label": rows[k]["label"]})
            n += 1
    # structural edits on the new list (apply from the end so indexes stay valid)
    ops = []
    order = paras[:]
    rnd.shuffle(order)
    shall_paras = [k for k in order if re.search(r"\bshall\b", rows[k]["text"]) and free(k)]
    for k in shall_paras[:per_type]:
        used.add(k)
        ops.append(("delete_obligation", k))
    for k in [k for k in order if free(k)][:per_type]:
        used.add(k)
        ops.append(("insert_obligation", k))
    movers = [k for k in order if free(k) and len(rows[k]["text"]) > 150][:per_type]
    for k in movers:
        used.add(k)
    targets = [k for k in order if free(k)][: len(movers)]
    for k, dest in zip(movers, targets):
        used.add(dest)
        ops.append(("move_paragraph", k, dest))

    inserts: dict[int, list[str]] = defaultdict(list)
    drop: set[int] = set()
    for op in ops:
        if op[0] == "delete_obligation":
            k = op[1]
            drop.add(k)
            truth.append({"type": "delete_obligation", "expected": ["obligation_removed"], "material": True,
                          "old": rows[k]["text"], "new": None, "label": rows[k]["label"]})
        elif op[0] == "insert_obligation":
            k = op[1]
            n = len([t for t in truth if t["type"] == "insert_obligation"])
            txt = (f"A covered person shall retain evidence of compliance with the requirements of "
                   f"this paragraph for not less than {n + 2} years after the date of the action, "
                   f"and shall provide it to the Bureau on request (synthetic clause {n}).")
            inserts[k].append(txt)
            truth.append({"type": "insert_obligation", "expected": ["obligation_added"], "material": True,
                          "old": None, "new": txt, "label": None})
        else:
            _, k, dest = op
            drop.add(k)
            inserts[dest].append(rows[k]["text"])
            truth.append({"type": "move_paragraph", "expected": ["clause_moved"], "material": False,
                          "old": rows[k]["text"], "new": rows[k]["text"], "label": rows[k]["label"]})
    out = []
    for k, r in enumerate(new):
        if k not in drop:
            out.append(r)
        for t in inserts.get(k, []):
            out.append({"label": None, "kind": "para", "level": r["level"], "text": t})
    return out, truth


def evaluate(res, truth):
    f_by_new = {}
    f_by_old = {}
    for f in res.findings:
        ev = f.evidence
        if ev.get("new_text"):
            f_by_new.setdefault(norm_key(ev["new_text"]), []).append(f)
        if ev.get("old_text"):
            f_by_old.setdefault(norm_key(ev["old_text"]), []).append(f)
    per = defaultdict(Counter)
    matched_ids = set()
    misses = []
    for t in truth:
        fs = []
        if t["new"]:
            fs += f_by_new.get(norm_key(t["new"]), [])
        if t["old"]:
            fs += f_by_old.get(norm_key(t["old"]), [])
        fs = list({id(f): f for f in fs}.values())
        for f in fs:
            matched_ids.add(id(f))
        kinds = {f.kind for f in fs}
        cats = {c for f in fs for c in f.evidence.get("categories", [])}
        exp = set(t["expected"])
        per[t["type"]]["n"] += 1
        if kinds & exp:
            per[t["type"]]["kind_hit"] += 1
        if (kinds | cats) & exp:
            per[t["type"]]["any_hit"] += 1
        if fs:
            per[t["type"]]["located"] += 1
        if not t["material"] and any(f.severity in ("high", "medium") for f in fs if f.kind not in exp):
            per[t["type"]]["overstated"] += 1
        if not ((kinds | cats) & exp):
            misses.append({"type": t["type"], "label": t["label"], "got": sorted(kinds),
                           "old": (t["old"] or "")[:160], "new": (t["new"] or "")[:160]})
    spurious = [f for f in res.findings if id(f) not in matched_ids and f.severity in ("high", "medium")]
    return per, misses, spurious


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True)
    ap.add_argument("--per-type", type=int, default=15)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(HERE / "results" / "synthetic.json"))
    a = ap.parse_args(argv)
    rows = lines_of(a.xml)
    new_rows, truth = build(rows, a.per_type, a.seed)
    old_txt = "\n\n".join(r["text"] for r in rows) + "\n"
    new_txt = "\n\n".join(r["text"] for r in new_rows) + "\n"
    t0 = time.time()
    res = compare(old_txt, new_txt, old_id="orig", new_id="edited")
    secs = time.time() - t0
    per, misses, spurious = evaluate(res, truth)
    table = []
    for typ, c in per.items():
        table.append({"type": typ, "n": c["n"], "located": c["located"], "kind_hit": c["kind_hit"],
                      "any_hit": c["any_hit"], "overstated": c["overstated"]})
    tot = Counter()
    for r in table:
        for k in ("n", "located", "kind_hit", "any_hit", "overstated"):
            tot[k] += r[k]
    report = {"source": Path(a.xml).name, "seconds": round(secs, 2), "per_type": table, "total": dict(tot),
              "spurious_material": len(spurious),
              "spurious_examples": [{"kind": f.kind, "summary": f.evidence.get("summary"),
                                     "where": f.evidence.get("new_path") or f.evidence.get("old_path")}
                                    for f in spurious[:15]],
              "misses": misses[:40]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2))
    print(f"{'type':20} {'n':>3} {'found':>5} {'kind':>5} {'any':>5} {'over':>5}")
    for r in table:
        print(f"{r['type']:20} {r['n']:>3} {r['located']:>5} {r['kind_hit']:>5} {r['any_hit']:>5} {r['overstated']:>5}")
    print("total", dict(tot), "spurious material findings:", len(spurious), f"{secs:.1f}s")
    return report


if __name__ == "__main__":
    main()
