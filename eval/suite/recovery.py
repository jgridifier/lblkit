"""Plan comparison checks (lblkit.recovery).

Two questions per tier:
  * recall: of the 10 hand-labelled changes between the invented plan v1 and v2, how many are
    reported, after plan v2 has been disturbed the tier's way?
  * false alarms: compare plan v1 with a copy disturbed the same way but with no real change;
    every non-info finding (other than "moved") is a false alarm. Reported per 10k words.

  T0  the files as written (the tool was developed on this pair: in-sample)
  T1  OCR noise, hard wraps, page headers/footers
  T2  sentences reworded ("shall" -> "must", "in order to" -> "to", ...)
  T3  sections shuffled and numbered, one section split in two
  T4  every figure said another way with the same value (EUR 2 billion -> EUR 2,000 million,
      11.5% -> 11.50 per cent, one business day -> 1 business day), including the changed ones
  T5  the real Capital One pair, if its local-only transcriptions are present (never published)
"""

from __future__ import annotations

import difflib
import json
import random
import re
from pathlib import Path

import numpy as np

from . import perturb as P
from . import stats

ROOT = Path(__file__).resolve().parents[2]
SYN = ROOT / "tests" / "data" / "recovery"
REAL = ROOT / "eval" / "recovery" / "real"
BENIGN = {"section_matched", "text_moved"}


def _sections(text: str):
    head, *rest = re.split(r"(?m)^(?=## )", text)
    return head, rest


def t1(text, rng):
    out = []
    for i, block in enumerate(text.split("\n\n")):
        if block.startswith("#"):
            out.append(block)
        else:
            out.append(P.wrap_lines(P.ocr_noise(block, rng, rate=0.03), width=rng.choice([60, 72, 90])))
        if i and i % 6 == 0:
            out.append(f"Example Bank AG | Recovery Plan | Page {i // 6}")
    return "\n\n".join(out)


PLAN_WORDS = [("decides whether to", "determines whether to"), ("reviews", "examines"), ("approved", "signed off"),
              ("monitors", "tracks"), ("monitored", "tracked"), ("around", "approximately"), ("up to", "a maximum of"),
              ("describes", "sets out"), ("owns", "is responsible for"), ("informs", "notifies"), ("contains", "includes"),
              ("would generate", "is expected to generate"), ("following", "after"), ("significant", "material")]


def t2(text, rng):
    return "\n\n".join(b if b.startswith("#") else P._sub_words(P.paraphrase(b, rng, p=1.0), PLAN_WORDS, rng, 1.0)
                       for b in text.split("\n\n"))


def t3(text, rng):
    head, secs = _sections(text)
    secs = [s.rstrip() + "\n\n" for s in secs]
    k = rng.randrange(len(secs))
    title, _, body = secs[k].partition("\n")
    sents = re.split(r"(?<=\.)\s+", body.strip())
    if len(sents) >= 4:
        h = len(sents) // 2
        secs[k] = f"{title}\n\n{' '.join(sents[:h])}\n\n"
        secs.insert(k + 1, f"{title} (continued)\n\n{' '.join(sents[h:])}\n\n")
    rng.shuffle(secs)
    secs = [re.sub(r"^## ", f"## {i + 1}. ", s) for i, s in enumerate(secs)]
    return head + "".join(secs)


_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "ten": "10"}


def t4(text, rng):
    def billions(m):
        return f"{m.group(1)} {float(m.group(2)) * 1000:,.0f} million"

    def millions(m):
        v = float(m.group(2).replace(",", ""))
        return f"{m.group(1)} {v / 1000:g} billion" if v >= 100 else m.group(0)

    def pct(m):
        v = m.group(1)
        return (f"{v}0 per cent" if "." in v else f"{v}.0 per cent")

    text = re.sub(r"\b(EUR|USD|\$)\s?(\d+(?:\.\d+)?) billion", billions, text)
    text = re.sub(r"\b(EUR|USD|\$)\s?(\d[\d,]*(?:\.\d+)?) million", millions, text)
    text = re.sub(r"\b(\d+(?:\.\d+)?)%", pct, text)
    text = re.sub(r"\b(" + "|".join(_WORDS) + r")( business day| business days| days| months| years)\b",
                  lambda m: _WORDS[m.group(1)] + m.group(2), text)
    return text


TIERS = {"T0": lambda t, r: t, "T1": t1, "T2": t2, "T3": t3, "T4": t4}
VARIANT = {"T0": "files as written (in-sample)", "T1": "OCR noise, wraps, page headers",
           "T2": "sentences reworded", "T3": "sections shuffled, numbered, one split",
           "T4": "figures restated with the same value"}


def _key(f):
    ev = f.evidence
    return ev.get("item") or ev.get("indicator") or ev.get("entity") or ""


def found_changes(fs, labels):
    out = []
    for want in labels["changes"]:
        k, kk = want["kind"], want["key"]
        hits = [f for f in fs if f.kind == k]
        if k == "figure_changed":
            ok = any(kk in f.evidence.get("old_figures", []) for f in hits)
        elif k == "responsibility_changed":
            ok = any(kk in f.reason.lower() for f in hits)
        elif k == "section_added":
            ok = any(kk in f.reason for f in hits)
        else:
            ok = any(_key(f) == kk for f in hits)
        out.append(ok)
    return out


def false_alarms(fs):
    return sum(1 for f in fs if f.kind not in BENIGN and f.severity != "info")


def difflib_alarms(a: str, b: str):
    sa = [s for s in re.split(r"(?<=[.!?])\s+|\n+", a) if s.strip()]
    sb = [s for s in re.split(r"(?<=[.!?])\s+|\n+", b) if s.strip()]
    sm = difflib.SequenceMatcher(a=[s.strip() for s in sa], b=[s.strip() for s in sb], autojunk=False)
    return sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")


def run(board, seeds: int):
    from lblkit.recovery import compare

    labels = json.loads((SYN / "plan_v1_v2_labels.json").read_text())
    v1, v2 = (SYN / "plan_v1.md").read_text(), (SYN / "plan_v2.md").read_text()
    words = len(v1.split()) / 10_000
    for tier, fn in TIERS.items():
        hits, fa, fa_base = [], [], []
        for s in range(seeds if tier != "T0" else 1):
            rng = random.Random(100 + s)
            b = fn(v2, rng)
            hits += found_changes(compare(v1, b, doc_ids=("A", "B")).findings, labels)
            rng = random.Random(200 + s)
            c = fn(v1, rng)
            fa.append(false_alarms(compare(v1, c, doc_ids=("A", "B")).findings))
            fa_base.append(difflib_alarms(v1, c))
        ds = "invented EU plan v1 -> v2"
        board.add("recovery", "find labelled changes", ds, tier, "lblkit_recovery", "recall",
                  stats.mean_ci(hits), n=len(hits), variant=VARIANT[tier])
        w = np.full(len(fa), words)
        board.add("recovery", "no change, disturbed copy", ds, tier, "lblkit_recovery", "false_alarms_per_10k_words",
                  stats.ratio_ci(np.array(fa), w), n=int(sum(fa)), variant=VARIANT[tier])
        board.add("recovery", "no change, disturbed copy", ds, tier, "difflib_sentences", "false_alarms_per_10k_words",
                  stats.ratio_ci(np.array(fa_base), w), n=int(sum(fa_base)), variant=VARIANT[tier])
    real(board)


def real(board):
    lab = REAL / "capone_2025_2026_labels.json"
    if not lab.exists():
        return
    import sys

    sys.path.insert(0, str(ROOT / "eval" / "recovery"))
    from .data import _module

    R = _module(ROOT / "eval" / "recovery" / "run_eval.py", "lbl_eval_recovery_run")
    r = R.eval_real()
    if r is None:
        return
    labels = json.loads(lab.read_text())
    found = [c["id"] not in {m.split(" ")[0] for m in r["changes_missed"]} for c in labels["changes"]]
    v = "real Capital One public sections 2025 -> 2026 (local-only text; labels frozen before tuning)"
    board.add("recovery", "find labelled changes", "capone (local only)", "T5", "lblkit_recovery", "recall",
              stats.mean_ci(found), n=len(found), variant=v)
    viol = len(r["non_change_violations"])
    board.add("recovery", "labelled non-changes", "capone (local only)", "T5", "lblkit_recovery",
              "false_alarms_per_10k_words", (viol / (sum(r["words"]) / 2 / 10_000),) * 3, n=viol, variant=v)
