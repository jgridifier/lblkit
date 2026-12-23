"""Build the cross-domain benchmark: four corpus pairs with published answer keys, none used to
build or tune any lblkit method.

    python benchmarks/cross_domain/build.py                 # clones pinned sources into ~/.cache/lblkit-xdomain
    python benchmarks/cross_domain/build.py --cache DIR     # or reuse clones already there

Writes benchmarks/cross_domain/data/<pair>/ (not committed): source.csv, target.csv, gold.csv,
plus real_gaps.csv / retracted.csv where the source publishes them, and provenance.json.

Pairs (see SOURCES.md for licences and what each answer key really says):

  attack_nist   MITRE ATT&CK v16.1 techniques -> NIST SP 800-53 Rev 5 base controls.
                Answer key: MITRE CTID Mappings Explorer (ATT&CK 16.1, rev5), "mitigates" links.
                Real gaps: techniques CTID marked non_mappable. Real near misses: links CTID
                published for ATT&CK 10.1/12.1/14.1 and removed by 16.1.
  kev_attack    CISA KEV vulnerabilities (title only) -> ATT&CK v16.1 techniques.
                Answer key: CTID KEV mappings (exploitation technique, primary and secondary impact).
  dfars_far     DFARS sections -> FAR sections (defence contracting rules -> the base rules).
                Answer key: the DFARS numbering convention (DFARS 2xx.yyy supplements FAR xx.yyy).
                Real gaps: DoD-unique sections (any number part 70 or above, the DFARS convention).
                dfars_far keeps titles and citations as published; dfars_far_hard strips titles,
                section numbers and "FAR x.y" citations, which give the answer away.
  ics_mitigation  ATT&CK for ICS v16.1 techniques (attacks on industrial control systems: PLCs,
                safety instrumented systems, HMIs) -> ATT&CK for ICS mitigations. Answer key: MITRE's own
                "mitigates" relationships. Real gaps: techniques whose only mitigation is MITRE's
                "Mitigation Limited or Not Effective".
  cuad          Contract clauses (CUAD v1, 510 commercial contracts on EDGAR) -> the 37 clause
                categories of the CUAD review checklist. Answer key: Atticus Project lawyers' labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "data"

# pinned commits: rebuilding gives the same corpora
REPOS = {
    "cti": ("https://github.com/mitre/cti", "ATT&CK-v16.1", ["/enterprise-attack/enterprise-attack.json", "/ics-attack/ics-attack.json"]),
    "mapex": ("https://github.com/center-for-threat-informed-defense/mappings-explorer",
              "c533ebed8f31549b1016c8f7de55e3051b70c7f5",
              ["/mappings/nist_800_53/attack-10.1/nist_800_53-rev5/", "/mappings/nist_800_53/attack-12.1/nist_800_53-rev5/",
               "/mappings/nist_800_53/attack-14.1/nist_800_53-rev5/", "/mappings/nist_800_53/attack-16.1/nist_800_53-rev5/",
               "/mappings/kev/attack-16.1/"]),
    "far": ("https://github.com/GSA/GSA-Acquisition-FAR", "da52ccbbe114e1f031a7f4c59195c508dbfa485f", ["/dita/"]),
    "dfars": ("https://github.com/GSA/GSA-Acquisition-DFARS", "7e609f791af9cc6d8e7d75a7b05c83b1f62c0cb8", ["/dita/"]),
    "cuad": ("https://github.com/TheAtticusProject/cuad", "67faa0e6023b04fcaae6cc09497ab00e5d63a2a2",
             ["/data.zip", "/category_descriptions.csv"]),
}
MAX_CHARS = 6000


def sh(*args, cwd=None):
    subprocess.run(args, cwd=cwd, check=True, stdout=subprocess.DEVNULL)


def checkout(cache: Path, key: str) -> Path:
    url, ref, paths = REPOS[key]
    d = cache / key
    if not (d / ".git").exists():
        d.mkdir(parents=True, exist_ok=True)
        sh("git", "init", "-q", cwd=d)
        sh("git", "remote", "add", "origin", url, cwd=d)
    sh("git", "sparse-checkout", "set", "--no-cone", *paths, cwd=d)
    fetch_ref = f"refs/tags/{ref}" if not re.fullmatch(r"[0-9a-f]{40}", ref) else ref
    sh("git", "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", fetch_ref, cwd=d)
    sh("git", "checkout", "-q", "FETCH_HEAD", cwd=d)
    return d


def head(d: Path) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=d, capture_output=True, text=True).stdout.strip()


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(name: str, src: pl.DataFrame, tgt: pl.DataFrame, gold: pl.DataFrame, prov: dict, **extra: pl.DataFrame):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    src.write_csv(d / "source.csv")
    tgt.write_csv(d / "target.csv")
    gold.write_csv(d / "gold.csv")
    for k, df in extra.items():
        df.write_csv(d / f"{k}.csv")
    prov = dict(prov, n_source=src.height, n_target=tgt.height, n_links=gold.height,
                **{f"n_{k}": df.height for k, df in extra.items()})
    (d / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"{name}: {src.height} sources, {tgt.height} targets, {gold.height} links "
          + " ".join(f"{k}={df.height}" for k, df in extra.items()))


# ----------------------------------------------------------------------------- ATT&CK + CTID

_CIT = re.compile(r"\(Citation:[^)]*\)")
_MDLINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")


def attack_text(o: dict) -> str:
    t = _MDLINK.sub(r"\1", _CIT.sub("", o.get("description", "")))
    t = re.sub(r"</?code>", "", t)
    return re.sub(r"\s+", " ", f"{o['name']}. {t}").strip()[:MAX_CHARS]


def attack_techniques(cti: Path) -> pl.DataFrame:
    d = json.loads((cti / "enterprise-attack" / "enterprise-attack.json").read_text(encoding="utf-8"))
    rows = []
    for o in d["objects"]:
        if o["type"] != "attack-pattern" or o.get("revoked") or o.get("x_mitre_deprecated"):
            continue
        tid = next(r["external_id"] for r in o["external_references"] if r.get("source_name") == "mitre-attack")
        rows.append({"clause_id": f"attack:{tid}", "text": attack_text(o)})
    return pl.DataFrame(rows).sort("clause_id")


def ctl(c: str) -> str | None:
    m = re.match(r"([A-Z]{2})-0*(\d+)(?:\((\d+)\))?$", c.strip())
    return None if not m else f"53:{m[1].lower()}-{m[2]}" + (f".{int(m[3])}" if m[3] else "")


def ctid(mapex: Path, v: str) -> list[dict]:
    f = mapex / f"mappings/nist_800_53/attack-{v}/nist_800_53-rev5/enterprise/nist_800_53-rev5_attack-{v}-enterprise.json"
    return json.loads(f.read_text(encoding="utf-8"))["mapping_objects"]


def build_attack_nist(cti: Path, mapex: Path, nist_target: Path):
    tech = attack_techniques(cti)
    objs = ctid(mapex, "16.1")
    reviewed = {o["attack_object_id"] for o in objs}
    nonmap = {o["attack_object_id"] for o in objs if o["status"] == "non_mappable"}
    gold = pl.DataFrame([{"source_id": f"attack:{o['attack_object_id']}", "target_id": ctl(o["capability_id"])}
                         for o in objs if o["status"] == "complete"]).unique().sort("source_id", "target_id")
    nonmap -= {s.split(":")[1] for s in gold["source_id"]}  # a technique is a gap only if it has no link at all
    src = tech.filter(pl.col("clause_id").str.replace("attack:", "").is_in(list(reviewed)))
    tgt = pl.read_csv(nist_target).select("clause_id", "text")
    tgt = tgt.filter(~pl.col("clause_id").str.contains(r"\."))  # CTID maps to base controls only
    gold = gold.filter(pl.col("source_id").is_in(src["clause_id"].to_list()) & pl.col("target_id").is_in(tgt["clause_id"].to_list()))
    gaps = pl.DataFrame({"source_id": sorted(f"attack:{t}" for t in nonmap if f"attack:{t}" in set(src["clause_id"]))})
    # links CTID published for an earlier ATT&CK release and dropped by 16.1 (technique still mapped)
    have = set(zip(gold["source_id"], gold["target_id"]))
    mapped = set(gold["source_id"])
    ret = {}
    for v in ("10.1", "12.1", "14.1"):
        for o in ctid(mapex, v):
            if o["status"] != "complete":
                continue
            s, t = f"attack:{o['attack_object_id']}", ctl(o["capability_id"])
            if s in mapped and t in set(tgt["clause_id"]) and (s, t) not in have:
                ret.setdefault((s, t), v)
    retracted = pl.DataFrame([{"source_id": s, "target_id": t, "last_seen_in": v} for (s, t), v in sorted(ret.items())])
    return src, tgt, gold, gaps, retracted


def build_kev_attack(cti: Path, mapex: Path):
    tech = attack_techniques(cti)
    f = mapex / "mappings/kev/attack-16.1/kev-07.28.2025/enterprise/kev-07.28.2025_attack-16.1-enterprise.json"
    objs = [o for o in json.loads(f.read_text(encoding="utf-8"))["mapping_objects"] if o["status"] == "complete"]
    # only the KEV title: CTID's comments explain the mapping and would give it away
    src = pl.DataFrame([{"clause_id": f"cve:{o['capability_id']}", "text": o["capability_description"]} for o in objs]) \
        .unique("clause_id").sort("clause_id")
    gold = pl.DataFrame([{"source_id": f"cve:{o['capability_id']}", "target_id": f"attack:{o['attack_object_id']}",
                          "role": o["mapping_type"]} for o in objs]).unique(["source_id", "target_id"]).sort("source_id", "target_id")
    gold = gold.filter(pl.col("target_id").is_in(tech["clause_id"].to_list()))
    return src, tech, gold


def build_ics(cti: Path):
    d = json.loads((cti / "ics-attack" / "ics-attack.json").read_text(encoding="utf-8"))["objects"]
    live = lambda o: not o.get("revoked") and not o.get("x_mitre_deprecated")  # noqa: E731
    xid = lambda o: next(r["external_id"] for r in o["external_references"] if r.get("source_name") == "mitre-attack")  # noqa: E731
    T = {o["id"]: o for o in d if o["type"] == "attack-pattern" and live(o)}
    M = {o["id"]: o for o in d if o["type"] == "course-of-action" and live(o)}
    limited = {k for k, o in M.items() if o["name"].startswith("Mitigation Limited")}
    rel = [o for o in d if o["type"] == "relationship" and o["relationship_type"] == "mitigates" and live(o)
           and o["source_ref"] in M and o["target_ref"] in T]
    gold = pl.DataFrame([{"source_id": f"ics:{xid(T[r['target_ref']])}", "target_id": f"icsm:{xid(M[r['source_ref']])}"}
                         for r in rel if r["source_ref"] not in limited]).unique().sort("source_id", "target_id")
    flagged = {f"ics:{xid(T[r['target_ref']])}" for r in rel if r["source_ref"] in limited}
    linked = set(gold["source_id"].to_list())
    src = pl.DataFrame([{"clause_id": f"ics:{xid(o)}", "text": attack_text(o)} for o in T.values()]).sort("clause_id")
    tgt = pl.DataFrame([{"clause_id": f"icsm:{xid(o)}", "text": attack_text(o)} for k, o in M.items() if k not in limited]).sort("clause_id")
    # a real gap: MITRE says no effective mitigation and links none
    gaps = pl.DataFrame({"source_id": sorted(flagged - linked)}, schema={"source_id": pl.String})
    src = src.filter(pl.col("clause_id").is_in(sorted(linked | set(gaps["source_id"].to_list()))))
    return src, tgt, gold, gaps, len(flagged & linked)


# ----------------------------------------------------------------------------- FAR / DFARS

def dita_text(p: Path) -> tuple[str, str]:
    root = ET.parse(p).getroot()
    title_el = root.find(".//title")
    title = " ".join("".join(title_el.itertext()).split()) if title_el is not None else ""
    body = root.find(".//conbody")
    text = " ".join("".join(body.itertext()).split()) if body is not None else ""
    return title, text


_SEC = re.compile(r"^(\d+)\.(\d+)(?:-(\d+))?$")


def far_sections(far: Path) -> dict[str, tuple[str, str]]:
    out = {}
    for p in sorted((far / "dita").glob("*.dita")):
        if _SEC.match(p.stem):
            out[p.stem] = dita_text(p)
    return out


def dod_unique(sec: str) -> bool:
    """DFARS convention: text with no FAR counterpart is numbered 70 and up (subpart 2xx.70, section
    2xx.371, subsection 215.404-71, clause 252.204-7012)."""
    m = _SEC.match(sec)
    part, rest, sub = m[1], m[2], m[3]
    subpart, section = (rest[:-2] or "0", rest[-2:]) if len(rest) >= 3 else (rest, "0")
    nums = [int(subpart), int(section)] + ([int(sub)] if sub else [])
    return any(n >= 70 for n in nums)


_FARCITE = re.compile(r"\b(?:FAR|DFARS|PGI|subpart|part|section|sections)\s+\d[\d.\-()a-zA-Z]*", re.I)
_NUM = re.compile(r"\b\d{1,3}\.\d{2,4}(?:-\d+)*(?:\([a-zA-Z0-9]+\))*")


def strip_cites(t: str) -> str:
    return re.sub(r"\s+", " ", _NUM.sub("", _FARCITE.sub("", t))).strip()


def build_dfars_far(far: Path, dfars: Path, hard: bool):
    F = far_sections(far)
    rows, gold, gaps = [], [], []
    for p in sorted((dfars / "dita").glob("*.dita")):
        m = _SEC.match(p.stem)
        if not m or not m[1].startswith("2") or len(m[1]) != 3:
            continue
        title, text = dita_text(p)
        if not text or len(text) < 40:  # [Reserved], headings only
            continue
        title = re.sub(r"^\S+\s*", "", title)  # drop the section number
        cid = f"dfars:{p.stem}"
        far_id = f"{int(m[1][1:])}.{m[2]}" + (f"-{m[3]}" if m[3] else "")
        if dod_unique(p.stem):
            gaps.append(cid)
        elif far_id in F and len(F[far_id][1]) >= 40:
            gold.append({"source_id": cid, "target_id": f"far:{far_id}"})
        else:
            continue  # neither unique nor with a FAR twin in this edition: no answer, leave out
        rows.append({"clause_id": cid, "text": (text if hard else f"{title}. {text}")})
    tgt = []
    for k, (title, text) in F.items():
        if len(text) < 40:
            continue
        title = re.sub(r"^\S+\s*", "", title)
        tgt.append({"clause_id": f"far:{k}", "text": (text if hard else f"{title}. {text}")})
    src, tgt = pl.DataFrame(rows), pl.DataFrame(tgt)
    if hard:
        src = src.with_columns(pl.col("text").map_elements(strip_cites, return_dtype=pl.String))
        tgt = tgt.with_columns(pl.col("text").map_elements(strip_cites, return_dtype=pl.String))
    src = src.with_columns(pl.col("text").str.slice(0, MAX_CHARS))
    tgt = tgt.with_columns(pl.col("text").str.slice(0, MAX_CHARS))
    return src, tgt, pl.DataFrame(gold), pl.DataFrame({"source_id": gaps})


# ----------------------------------------------------------------------------- CUAD

CUAD_SKIP = {"Document Name", "Parties", "Agreement Date", "Effective Date"}  # names and dates, not clauses


def build_cuad(cuad: Path, per_cat: int = 25, seed: int = 0):
    cats = pl.read_csv(cuad / "category_descriptions.csv", encoding="utf8-lossy")
    cats.columns = ["category", "description", "fmt", "group"]
    cats = cats.with_columns(*(pl.col(c).str.replace(r"^[A-Za-z ]+:\s*", "").str.strip_chars() for c in cats.columns))
    cats = cats.filter(~pl.col("category").is_in(list(CUAD_SKIP)))
    slug = lambda c: "cuad:" + re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_")  # noqa: E731
    tgt = pl.DataFrame({"clause_id": [slug(c) for c in cats["category"]],
                        "text": [f"{c}. {d}" for c, d in zip(cats["category"], cats["description"])],
                        "group": cats["group"].to_list()})
    with zipfile.ZipFile(cuad / "data.zip") as z:
        data = json.loads(z.read("CUADv1.json"))
    by_text: dict[str, set[str]] = {}
    by_cat: dict[str, list[str]] = {}
    for doc in data["data"]:
        for par in doc["paragraphs"]:
            for qa in par["qas"]:
                cat = qa["id"].split("__", 1)[1]
                if cat in CUAD_SKIP or qa["is_impossible"]:
                    continue
                for a in qa["answers"]:
                    t = " ".join(a["text"].split())
                    if 60 <= len(t) <= 1500:
                        by_text.setdefault(t, set()).add(slug(cat))
                        by_cat.setdefault(slug(cat), []).append(t)
    rng = random.Random(seed)
    pick: list[str] = []
    for c in sorted(by_cat):
        xs = sorted(set(by_cat[c]))
        rng.shuffle(xs)
        pick += xs[:per_cat]
    pick = sorted(set(pick))
    rng.shuffle(pick)
    ids = {t: f"clause:{i:04d}" for i, t in enumerate(pick)}
    src = pl.DataFrame({"clause_id": [ids[t] for t in pick], "text": pick}).sort("clause_id")
    gold = pl.DataFrame([{"source_id": ids[t], "target_id": c} for t in pick for c in sorted(by_text[t])]).sort("source_id")
    return src, tgt.select("clause_id", "text", "group"), gold


# ----------------------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(Path.home() / ".cache" / "lblkit-xdomain"))
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    cache = Path(a.cache)
    want = set(a.only or ["attack_nist", "kev_attack", "ics_mitigation", "dfars_far", "cuad"])
    nist_target = ROOT / "benchmarks" / "nist_171_53" / "data" / "target.csv"
    if "attack_nist" in want and not nist_target.exists():
        sh(sys.executable, str(ROOT / "benchmarks" / "nist_171_53" / "prepare.py"))
    paths = {}
    need = {"attack_nist": ["cti", "mapex"], "kev_attack": ["cti", "mapex"], "ics_mitigation": ["cti"], "dfars_far": ["far", "dfars"], "cuad": ["cuad"]}
    for k in sorted({r for w in want for r in need[w]}):
        paths[k] = checkout(cache, k)

    def prov(*keys, **kw):
        return {"sources": {k: {"repo": REPOS[k][0], "ref": REPOS[k][1], "commit": head(paths[k])} for k in keys}, **kw}

    if "attack_nist" in want:
        s, t, g, gaps, ret = build_attack_nist(paths["cti"], paths["mapex"], nist_target)
        write("attack_nist", s, t, g, prov("cti", "mapex", nist_target_sha256=sha256(nist_target)), real_gaps=gaps, retracted=ret)
    if "kev_attack" in want:
        s, t, g = build_kev_attack(paths["cti"], paths["mapex"])
        write("kev_attack", s, t, g, prov("cti", "mapex"))
    if "ics_mitigation" in want:
        s, t, g, gaps, both = build_ics(paths["cti"])
        write("ics_mitigation", s, t, g, prov("cti", limited_but_also_mitigated=both), real_gaps=gaps)
    if "dfars_far" in want:
        for hard in (False, True):
            s, t, g, gaps = build_dfars_far(paths["far"], paths["dfars"], hard)
            write("dfars_far_hard" if hard else "dfars_far", s, t, g, prov("far", "dfars", stripped=hard), real_gaps=gaps)
    if "cuad" in want:
        s, t, g = build_cuad(paths["cuad"])
        write("cuad", s, t, g, prov("cuad"))


if __name__ == "__main__":
    main()
