"""Linked-pair checks (lblkit.gaps natural-logic labels): conflict and direction.

Cases are self-pairs: a paragraph of a published regulation linked to a copy of itself. The
copy is then rewritten in known ways, so the truth is exact:

  conflict   a planted prohibition (negation) or changed quantity in the copy must be flagged;
             an unchanged copy must not be. Hard tiers say the same change in other words
             ("is prohibited from ...", 50 percent -> 50 basis points) and plant traps that
             keep the meaning ("10 days" -> "ten days", "shall" -> "must").
             Plus: share of real EU-CFTC links (all found comparable) that get a conflict flag.
  direction  copy left as is (equivalent), made to cover less (narrower: exception added,
             item dropped, must -> may) or more (broader: scope widened, condition dropped).
"""

from __future__ import annotations

import random

import numpy as np
import polars as pl

from lblkit.gaps import audit

from . import perturb as P
from . import stats
from .data import LinkData
from .methods import keyword_conflict, length_direction

REDLINE_CONFLICT_KINDS = {"deontic_shift", "negation_change", "threshold_changed", "number_changed", "obligation_removed"}


def balanced_ci(pred, y, seed: int = 0):
    pred, y = np.asarray(pred, bool), np.asarray(y, bool)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    if not pos.size or not neg.size:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)

    def ba(p, n):
        return 0.5 * (pred[p].mean() + (1 - pred[n].mean()))

    boots = [ba(rng.choice(pos, pos.size), rng.choice(neg, neg.size)) for _ in range(stats.N_BOOT)]
    return float(ba(pos, neg)), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def _rewrite(text: str, tier: str, rng: random.Random, domain: str) -> str:
    if tier == "T1":
        return P.wrap_lines(P.ocr_noise(text, rng))
    if tier in ("T2", "T4", "T5"):
        return P.paraphrase(text, rng, p=0.9)
    return text


def _redline_flags(src: list[str], tgt: list[str]) -> list[set[str]]:
    from lblkit.redline import compare

    out = []
    for a, b in zip(src, tgt):
        res = compare(a + "\n", b + "\n", old_id="a", new_id="b")
        out.append({f.kind for f in res.findings} | {c for f in res.findings for c in f.evidence.get("categories", [])})
    return out


# ============================================================================= conflict


def conflict_cases(d: LinkData, tier: str, seed: int, share: float = 0.4):
    rng = random.Random(seed * 13 + 5)
    style = "hidden" if tier in ("T4",) else "explicit"
    src = d.src["text"].to_list()
    tgt, y, kinds = [], [], []
    for a in src:
        b, kind = a, "none"
        if rng.random() < share:
            order = ["threshold", "negation"] if rng.random() < 0.5 else ["negation", "threshold"]
            for k in order:
                nb = P.MEANING_EDITS[k](a, style)
                if nb and nb != a:
                    b, kind = nb, k
                    break
        elif tier == "T4":  # meaning-preserving traps on unflipped copies
            b = P.numbers_to_words(a) or a
            kind = "trap:number_words" if b != a else "none"
        tgt.append(_rewrite(b, tier, rng, d.domain))
        y.append(not kind.startswith(("none", "trap")))
        kinds.append(kind)
    return src, tgt, np.array(y), kinds


def conflict(board, base: LinkData, heldout: LinkData | None, seeds: int, cross: LinkData | None = None):
    plan = [(base, t) for t in ("T0", "T1", "T2", "T4")] + ([(heldout, "T5")] if heldout else [])
    for d, tier in plan:
        preds: dict[str, list] = {}
        Y = []
        for seed in range(seeds):
            src, tgt, y, _ = conflict_cases(d, "T4" if tier == "T5" else tier, seed)
            Y.extend(y.tolist())
            s_df = pl.DataFrame({"clause_id": d.src["clause_id"], "text": src})
            t_df = pl.DataFrame({"clause_id": d.tgt["clause_id"], "text": tgt})
            res = audit(s_df, t_df, d.gold, checks=("conflict",), seed=seed)
            lt = res.link_table.join(d.gold, on=["source_id", "target_id"], how="right")
            preds.setdefault("lblkit_natlog", []).extend((lt["conflicts"].fill_null("") != "").to_list())
            rf = _redline_flags(src, tgt)
            preds.setdefault("lblkit_redline", []).extend([bool(k & REDLINE_CONFLICT_KINDS) for k in rf])
            preds.setdefault("keyword_regex", []).extend([keyword_conflict(a, b) for a, b in zip(src, tgt)])
        y = np.array(Y, bool)
        variant = {"T0": "explicit flips, copy otherwise identical", "T1": "explicit flips, OCR-noised copy",
                   "T2": "explicit flips, paraphrased copy", "T4": "flips in other words + traps that keep meaning",
                   "T5": f"T4 cases on a regulation never used in development ({d.name})"}[tier]
        for m, p in preds.items():
            p = np.array(p, bool)
            board.add("conflict", "flag planted contradictions", d.name, tier, m, "balanced_acc", balanced_ci(p, y),
                      chance=0.5, n=len(y), variant=variant)
            board.add("conflict", "flag planted contradictions", d.name, tier, m, "recall",
                      stats.mean_ci(p[y].astype(float)), n=int(y.sum()), variant=variant)
            board.add("conflict", "flag planted contradictions", d.name, tier, m, "false_alarm",
                      stats.mean_ci(p[~y].astype(float)), n=int((~y).sum()), variant=variant)
    if cross is not None:
        res = audit(cross.src, cross.tgt, cross.gold.select("source_id", "target_id"), checks=("conflict",))
        lt = res.link_table
        p = (lt["conflicts"].fill_null("") != "").to_numpy()
        kw = np.array([keyword_conflict(a, b) for a, b in zip(
            lt.join(cross.src.rename({"clause_id": "source_id", "text": "s"}), on="source_id")["s"],
            lt.join(cross.tgt.rename({"clause_id": "target_id", "text": "t"}), on="target_id")["t"])])
        for m, pp in (("lblkit_natlog", p), ("keyword_regex", kw)):
            board.add("conflict", "false conflicts on real cross-rulebook links", cross.name, "T0", m, "false_alarm",
                      stats.mean_ci(pp.astype(float)), n=len(pp),
                      variant="EU-CFTC links the CFTC found comparable; any conflict flag is a false alarm")


# ============================================================================= direction

_NARROW = [lambda t, s: P.narrow(t, s), lambda t, s: P.modal_flip(t, s)]
_BROAD = [lambda t, s: P.broaden(t, s), lambda t, s: P.broaden(t, "explicit" if s == "hidden" else "hidden")]


def direction_cases(d: LinkData, tier: str, seed: int):
    rng = random.Random(seed * 7 + 11)
    style = "hidden" if tier == "T4" else "explicit"
    src = d.src["text"].to_list()
    labels = ["equivalent", "narrower", "broader"] * (len(src) // 3 + 1)
    rng.shuffle(labels)
    tgt, y, keep = [], [], []
    for i, a in enumerate(src):
        want = labels[i]
        b = a
        if want != "equivalent":
            fns = _NARROW[:] if want == "narrower" else _BROAD[:]
            rng.shuffle(fns)
            for f in fns:
                nb = f(a, style)
                if nb and nb != a:
                    b = nb
                    break
            if b == a:
                continue
        tgt.append(_rewrite(b, tier, rng, d.domain))
        y.append(want)
        keep.append(i)
    return [src[i] for i in keep], tgt, y, keep


def direction(board, base: LinkData, heldout: LinkData | None, seeds: int):
    plan = [(base, t) for t in ("T0", "T2", "T4")] + ([(heldout, "T5")] if heldout else [])
    for d, tier in plan:
        preds: dict[str, list] = {}
        Y = []
        for seed in range(seeds):
            src, tgt, y, keep = direction_cases(d, "T4" if tier == "T5" else tier, seed)
            Y.extend(y)
            sid = [d.src["clause_id"][i] for i in keep]
            tid = [d.tgt["clause_id"][i] for i in keep]
            res = audit(pl.DataFrame({"clause_id": sid, "text": src}), pl.DataFrame({"clause_id": tid, "text": tgt}),
                        pl.DataFrame({"source_id": sid, "target_id": tid}), checks=("direction",), direction="all", seed=seed)
            lab = dict(zip(res.link_table["source_id"], res.link_table["direction"]))
            preds.setdefault("lblkit_natlog", []).extend([lab.get(s, "none") for s in sid])
            preds.setdefault("length_ratio", []).extend([length_direction(a, b) for a, b in zip(src, tgt)])
        y = np.array(Y)
        variant = {"T0": "explicit edits, copy otherwise identical", "T2": "explicit edits, paraphrased copy",
                   "T4": "edits in other words (item dropped, condition dropped, 'permitted but not required')",
                   "T5": f"T4 cases on a regulation never used in development ({d.name})"}[tier]
        for m, p in preds.items():
            p = np.array(p)
            board.add("direction", "label narrower / broader / equivalent", d.name, tier, m, "accuracy",
                      stats.mean_ci((p == y).astype(float)), chance=1 / 3, n=len(y), variant=variant)
            for cls in ("equivalent", "narrower", "broader"):
                board.add("direction", "label narrower / broader / equivalent", d.name, tier, m, f"recall:{cls}",
                          stats.mean_ci((p[y == cls] == cls).astype(float)), n=int((y == cls).sum()), variant=variant)
