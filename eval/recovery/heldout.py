"""Held-out check of the restatement / rewording logic in lblkit.recovery.

    python eval/recovery/heldout.py [--json out.json]

Each pair in heldout_pairs.json (written and frozen before the logic was built, never used
to tune it) is put into two one-section plans and compared. A 'same' pair that still gets
a reviewable finding (any severity above info, other than section matching) is a false
alarm; a 'changed' pair with no such finding is a miss.

If eval/recovery/real/modified_pairs_labels.json exists (local only: it quotes plan text),
the same is done for the 33 sentence pairs the tool reported as modified on the real
Capital One pair before the fix, which were labelled by hand before the fix too.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lblkit.recovery import compare  # noqa: E402

HERE = Path(__file__).resolve().parent
QUIET = {"section_matched", "text_moved"}


def flagged(a: str, b: str) -> list:
    res = compare(f"# Plan\n\n## 1. Section\n\n{a}\n", f"# Plan\n\n## 1. Section\n\n{b}\n", doc_ids=("A", "B"))
    return [f for f in res.findings if f.kind not in QUIET and f.severity != "info"]


def score(pairs: list[dict], same=("same",), changed=("changed",)) -> dict:
    rows = []
    for p in pairs:
        fs = flagged(p["a"], p["b"])
        rows.append({"label": p["label"], "what": p.get("what", ""), "flagged": bool(fs),
                     "kinds": sorted({f.kind for f in fs})})
    s = [r for r in rows if r["label"] in same]
    c = [r for r in rows if r["label"] in changed]
    return {
        "same_n": len(s), "same_flagged": sum(r["flagged"] for r in s),
        "changed_n": len(c), "changed_caught": sum(r["flagged"] for r in c),
        "false_alarms": [r["what"] for r in s if r["flagged"]],
        "missed": [r["what"] for r in c if not r["flagged"]],
        "rows": rows,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json")
    ap.add_argument("--pairs", default="heldout_pairs.json",
                    help="pairs file in eval/recovery (heldout_pairs_2.json is the second, run-once set)")
    args = ap.parse_args(argv)
    out = {"heldout": score(json.loads((HERE / args.pairs).read_text())["pairs"]), "pairs_file": args.pairs}
    real = HERE / "real" / "modified_pairs_labels.json"
    if real.exists():
        r = score(json.loads(real.read_text())["pairs"], same=("S", "T"), changed=("C",))
        r["false_alarms"] = len(r["false_alarms"])  # do not print plan text
        r["missed"] = len(r["missed"])
        r.pop("rows")
        out["real_modified_pairs"] = r
    printable = {k: ({kk: vv for kk, vv in v.items() if kk != "rows"} if isinstance(v, dict) else v) for k, v in out.items()}
    print(json.dumps(printable, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
