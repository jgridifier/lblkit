"""Build the NIST benchmark: SP 800-171 Rev 3 requirements -> SP 800-53 Rev 5 controls.

Ground truth: NIST's own "source controls" for each 800-171r3 requirement (the OSCAL
catalog links each requirement to the 800-53r5 controls it was derived from).
Downloads two public OSCAL catalogs from github.com/usnistgov/oscal-content.

    python benchmarks/nist_171_53/prepare.py [outdir]   # writes source.csv, target.csv, mapping.csv
"""

from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

import polars as pl

BASE = "https://raw.githubusercontent.com/usnistgov/oscal-content/main/nist.gov"
URLS = {
    "171": f"{BASE}/SP800-171/rev3/json/NIST_SP800-171_rev3_catalog.json",
    "53": f"{BASE}/SP800-53/rev5/json/NIST_SP-800-53_rev5_catalog.json",
}


def fetch(url: str, cache: Path) -> dict:
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 (fixed public URL)
            cache.write_bytes(r.read())
    return json.loads(cache.read_text(encoding="utf-8"))


def _params(ctl: dict) -> dict[str, str]:
    out = {}
    for p in ctl.get("params", []):
        out[p["id"]] = "[" + (p.get("label") or p.get("usage") or "assignment") + "]"
        if p.get("select"):
            out[p["id"]] = "[" + "; ".join(p["select"].get("choice", [])) + "]"
    return out


def _prose(part: dict, params: dict[str, str]) -> list[str]:
    out = []
    if part.get("prose"):
        out.append(part["prose"])
    for sub in part.get("parts", []):
        if sub.get("name") in ("item", "statement"):
            out.extend(_prose(sub, params))
    txt = []
    for t in out:
        t = re.sub(r"\{\{\s*insert:\s*param,\s*([^}\s]+)\s*\}\}", lambda m: params.get(m.group(1), "[assignment]"), t)
        txt.append(t)
    return txt


def _statement(ctl: dict, params: dict[str, str]) -> str:
    for p in ctl.get("parts", []):
        if p.get("name") == "statement":
            return " ".join(_prose(p, params))
    return ""


def _withdrawn(ctl: dict) -> bool:
    return any(p.get("name") == "status" and p.get("value") in ("withdrawn", "Withdrawn") for p in ctl.get("props", []))


def walk(controls):
    for c in controls:
        yield c
        yield from walk(c.get("controls", []))


def norm53(label: str) -> str | None:
    """'AC-02(03)' -> 'ac-2.3' (OSCAL id of 800-53r5)."""
    m = re.fullmatch(r"([A-Z]{2})-0*(\d+)(?:\(0*(\d+)\))?", label.strip())
    if not m:
        return None
    fam, n, e = m.groups()
    return f"{fam.lower()}-{n}" + (f".{e}" if e else "")


def main(out: Path) -> None:
    cache = out / "cache"
    c171 = fetch(URLS["171"], cache / "171r3.json")["catalog"]
    c53 = fetch(URLS["53"], cache / "53r5.json")["catalog"]

    tgt_rows = []
    for g in c53["groups"]:
        for ctl in walk(g.get("controls", [])):
            if _withdrawn(ctl):
                continue
            params = _params(ctl)
            text = f"{ctl['title']}. {_statement(ctl, params)}".strip()
            tgt_rows.append({"clause_id": f"53:{ctl['id']}", "heading": g["title"], "text": text})
    target = pl.DataFrame(tgt_rows)
    tset = set(target["clause_id"])

    res = {r["uuid"]: r for r in c171.get("back-matter", {}).get("resources", [])}
    src_rows, links = [], []
    for g in c171["groups"]:
        for ctl in walk(g.get("controls", [])):
            if ctl.get("class") != "requirement" or _withdrawn(ctl):
                continue
            params = _params(ctl)
            stmt = _statement(ctl, params)
            if not stmt:
                continue
            sid = "171:" + ctl["id"].replace("SP_800_171_", "")
            src_rows.append({"clause_id": sid, "heading": g["title"], "text": f"{ctl['title']}. {stmt}"})
            for ln in ctl.get("links", []):
                r = res.get(ln.get("href", "#")[1:])
                if not r:
                    continue
                t = norm53(r.get("title", ""))
                if t and f"53:{t}" in tset:
                    links.append({"source_id": sid, "target_id": f"53:{t}"})
    source = pl.DataFrame(src_rows)
    mapping = pl.DataFrame(links).unique(maintain_order=True)
    out.mkdir(parents=True, exist_ok=True)
    source.write_csv(out / "source.csv")
    target.write_csv(out / "target.csv")
    mapping.write_csv(out / "mapping.csv")
    print(f"source {source.height} requirements, target {target.height} controls, {mapping.height} official links")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data")
