"""The base datasets the suite perturbs. Each is a public document pair with known truth.

  nist         NIST SP 800-171r3 requirements -> SP 800-53r5 controls, NIST's own source-control
               links (97 x 1014, 157 links). Same drafters on both sides: the easy case.
  cftc_units   EU margin RTS 2016/2251 articles -> CFTC 17 CFR 23.150-161 paragraphs, links from
               the CFTC's 2017 comparability determination (44 x 79, 152 links, many-to-many).
               Texts are close paraphrases of the official wording (see the benchmark README).
  cftc_clause  the same pair at clause level, with the analyst-style mapping the CFTC benchmark
               builds (best US clause inside each cited element).
  attack_nist, kev_attack, ics_mitigation, dfars_far, dfars_far_hard, cuad   held-out cross-domain pairs with
               published answer keys (benchmarks/cross_domain; build.py fetches them).
  cfpb         CFPB Regulation E (12 CFR 1005) as published, from the CFPB's RegML history
               (github.com/cfpb/regulations-xml). Needs CFPB_REGML pointing at a clone.

Every loader returns plain Polars tables, so a new dataset is one more function.
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import polars as pl

ROOT = Path(__file__).resolve().parents[2]  # lbl-tools/
BENCH = ROOT / "benchmarks"


@dataclass
class LinkData:
    name: str
    domain: str
    src: pl.DataFrame  # clause_id, text
    tgt: pl.DataFrame  # clause_id, text
    gold: pl.DataFrame  # source_id, target_id
    family: Callable[[str], str]  # target id -> group used for "same family" (near-miss) rewires
    notes: dict = field(default_factory=dict)


def _module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def nist() -> LinkData | None:
    d = BENCH / "nist_171_53" / "data"
    if not (d / "source.csv").exists():
        return None
    src = pl.read_csv(d / "source.csv").select("clause_id", "text")
    tgt = pl.read_csv(d / "target.csv").select("clause_id", "text")
    gold = pl.read_csv(d / "mapping.csv").select("source_id", "target_id")
    return LinkData("nist", "nist", src, tgt, gold, lambda c: c.split(":")[1].split("-")[0],
                    {"truth": "NIST official source controls", "same_drafter": True})


def _cftc():
    return _module(BENCH / "cftc_eu_margin" / "run.py", "lbl_eval_cftc_run")


def _margin_text() -> str:
    return os.environ.get("LBLKIT_MARGIN_TEXT") or "paraphrase"


def cftc_units() -> LinkData | None:
    if not (BENCH / "cftc_eu_margin" / "data" / f"eu_{_margin_text()}.md").exists():
        return None
    m = _cftc()
    eu, us, cw = m.load()
    eu_u, us_u = m.unit_corpora(eu, us)
    ug = m.unit_gold(eu_u, us_u, cw)
    fam = lambda c: m.section_of(c)  # noqa: E731  same CFR section, other paragraph
    return LinkData("cftc_units", "cftc", eu_u, us_u, ug.select("source_id", "target_id", "element", "tier"), fam,
                    {"truth": "CFTC 2017 determination, element level", "same_drafter": False,
                     "paraphrased_text": _margin_text() == "paraphrase"})


def cftc_clause() -> LinkData | None:
    if not (BENCH / "cftc_eu_margin" / "gold_mapping.csv").exists():
        return None
    if not (BENCH / "cftc_eu_margin" / "data" / f"eu_{_margin_text()}.md").exists():
        return None
    m = _cftc()
    eu, us, cw = m.load()
    if _margin_text() == "paraphrase":
        gold = pl.read_csv(BENCH / "cftc_eu_margin" / "gold_mapping.csv")
    else:  # clause ids follow the wording, so rebuild the clause-level links the same way
        eu_el, us_el = m.membership(eu, us, cw)
        gold = m.gold_mapping(eu, us, cw, eu_el, us_el, m.sim_matrix(eu, us))
    fam = lambda c: m.section_of(c.split(":", 1)[1])  # noqa: E731
    return LinkData("cftc_clause", "cftc", eu.select("clause_id", "text"), us.select("clause_id", "text"),
                    gold.select("source_id", "target_id", "element"), fam,
                    {"truth": "best US clause inside each CFTC-cited element (inferred)", "same_drafter": False})


XDOMAIN = ("attack_nist", "kev_attack", "ics_mitigation", "dfars_far", "dfars_far_hard", "cuad")
_XFAMILY = {
    "attack_nist": lambda c: c.split(":")[1].split("-")[0],             # 800-53 control family
    "kev_attack": lambda c: c.split(":")[1].split(".")[0],              # parent ATT&CK technique
    "ics_mitigation": lambda c: c,                                      # 52 mitigations, no grouping
    "dfars_far": lambda c: c.split(":")[1].split("-")[0][:-2] or c,     # FAR subpart (15.403-1 -> 15.4)
    "dfars_far_hard": lambda c: c.split(":")[1].split("-")[0][:-2] or c,
}


_XDOMAIN_VOCAB = {"attack_nist": "nist", "kev_attack": "attack", "ics_mitigation": "ics", "dfars_far": "far", "dfars_far_hard": "far", "cuad": "cuad"}


def cross_domain(name: str) -> LinkData | None:
    """A pair from benchmarks/cross_domain (python benchmarks/cross_domain/build.py). Held out:
    none of these documents was used to build or tune any method. Extra truth the publisher gives
    (real_gaps, retracted) is in notes."""
    d = BENCH / "cross_domain" / "data" / name
    if not (d / "gold.csv").exists():
        return None
    src = pl.read_csv(d / "source.csv").select("clause_id", "text")
    tgt = pl.read_csv(d / "target.csv")
    gold = pl.read_csv(d / "gold.csv")
    if name == "cuad":  # the checklist's own groups; ungrouped categories are their own family
        grp = {c: (g if g not in ("-", "", None) else c) for c, g in zip(tgt["clause_id"], tgt["group"])}
        fam = lambda c: str(grp.get(c, c))  # noqa: E731
    else:
        fam = _XFAMILY[name]
    notes = {"truth": "published answer key, held out", "same_drafter": False, "dir": str(d)}
    for extra in ("real_gaps", "retracted"):
        if (d / f"{extra}.csv").exists():
            notes[extra] = pl.read_csv(d / f"{extra}.csv")
    # the shared harness sees linked sources only (as for nist and cftc); sources the publisher says
    # have no counterpart are kept aside for the real-gap test (benchmarks/cross_domain/run.py)
    linked = set(gold["source_id"].to_list())
    notes["gap_src"] = src.filter(~pl.col("clause_id").is_in(list(linked)))
    src = src.filter(pl.col("clause_id").is_in(list(linked)))
    return LinkData(name, _XDOMAIN_VOCAB[name], src, tgt.select("clause_id", "text"),
                    gold.select("source_id", "target_id"), fam, notes)


def link_datasets(names=("nist", "cftc_units")) -> list[LinkData]:
    fns = {"nist": nist, "cftc_units": cftc_units, "cftc_clause": cftc_clause}
    fns.update({n: (lambda n=n: cross_domain(n)) for n in XDOMAIN})
    out = [fns[n]() for n in names]
    return [d for d in out if d is not None]


# ----------------------------------------------------------------------------- CFPB RegML


def cfpb_root() -> Path | None:
    p = os.environ.get("CFPB_REGML")
    return Path(p) if p and Path(p).exists() else None


def cfpb_paragraphs(reg: str = "1005", version: str | None = None) -> list[dict] | None:
    """Paragraph rows (label, kind, level, text) of one RegML version."""
    root = cfpb_root()
    if root is None:
        return None
    files = sorted((root / "regulation" / reg).glob("*.xml"))
    if not files:
        return None
    path = next((f for f in files if version and f.stem == version), files[-1])
    render = _module(BENCH / "redline" / "cfpb_render.py", "lbl_eval_cfpb_render")
    return render.lines_of(str(path)), path.name


def cfpb_pairs(reg: str = "1005", n: int = 40, seed: int = 0) -> LinkData | None:
    """Self-pairs from one regulation: each paragraph linked to its own copy. The hard tiers
    rewrite the copy (paraphrase, flips), so truth is exact. Paragraphs with a modal verb only."""
    got = cfpb_paragraphs(reg)
    if not got:
        return None
    rows, fname = got
    import random

    rng = random.Random(seed)
    paras = [r for r in rows if r["kind"] == "para" and 120 < len(r["text"]) < 900
             and re.search(r"\b(shall|must)\b(?!\s+not)", r["text"])]
    seen, uniq = set(), []
    for r in paras:
        if r["text"] not in seen:
            seen.add(r["text"])
            uniq.append(r)
    rng.shuffle(uniq)
    pick = uniq[:n]
    ids = [f"p{i:03d}" for i in range(len(pick))]
    src = pl.DataFrame({"clause_id": [f"a:{i}" for i in ids], "text": [r["text"] for r in pick]})
    tgt = pl.DataFrame({"clause_id": [f"b:{i}" for i in ids], "text": [r["text"] for r in pick]})
    gold = pl.DataFrame({"source_id": src["clause_id"], "target_id": tgt["clause_id"]})
    return LinkData(f"cfpb_{reg}_pairs", "cfpb", src, tgt, gold, lambda c: c, {"file": fname})
