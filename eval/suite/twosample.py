"""Eval for the kernel two-sample method (lblkit.twosample): writes eval/scores/kernel_two_sample.json
and results/twosample.csv.

    python -m eval.suite.twosample --seeds 3          # about 40 minutes
    python -m eval.suite.twosample --quick            # 1 seed, fewer repeats

The method is corpus level (kind "other"), so it gets its own harness instead of score.py.

Design: exact truth by construction ("half-split")
  Split one rulebook's clauses into two random halves A and B. They cover the same ground, so
  the only true differences are the ones we plant:
      null      nothing planted. Every rejection is a false alarm.
      gone      concept F1 deleted from B, concept F2 deleted from A (a gap on each side)
      thinned   75% of F1 deleted from B and 75% of F2 from A (thinner, not gone)
      part      half of F1 (the half nearest one of its clauses: a sub-theme) deleted from B, and
                likewise for F2 from A. Truth is the sub-theme's clauses on the other side (fix 3)
  Concepts are the rulebook's own tags (NIST 800-53 family; CFTC determination element).
  Tiers change side B only, so the halves no longer look alike even where they mean the same:
      T0 as is; T1 OCR noise and hard line wraps; T2 paraphrase + another rulebook's vocabulary;
      T3 clauses split and merged; T4 each deleted clause comes back as a look-alike that says
      something else (a meaning flip), so the gap is still real but the words are still there;
      T4b the same, with look-alikes worded with cues the polarity kernel's word list does NOT
      contain ("is barred from", "it is unnecessary to", "avoid ..."), so fix 4 is not graded on
      its own list;
      T5 the held-out corpus (CFTC/EU clause level, never used to choose a setting).

Design: style alignment ("thirds", fix 2)
  Three disjoint parts of one rulebook: part 1 as mapped pairs (clause, reworded clause) to fit a
  style map on; A = part 2 as is; B = part 3 reworded; gaps as above. A and B share no clause, so
  the permutation null stays valid and the pairs can teach only drafting style.

Design: real rulebook pairs ("cross")
  Source vs target of a real mapping with one concept's target clauses removed. Drafting style
  differs between the sides here, which is where the method is expected to struggle.

Checks (component "coverage"):
  size            reject rate on nulls (gate: at most 0.10 at alpha 0.05)       [card kill test 1]
  power           reject rate when a concept is gone or thinned
  witness auc     planted gap clauses vs the rest, by witness, vs nearest-match and chance
                  (kill: lower CI at or below 0.5 = no closer than random)          [card kill test 2]
  peaks           precision / recall of reported peaks: base (top 10, one side) vs two-sided
  concepts        recall of planted concepts (right side) and FDP of concept flags:
                  stratified MMD + BH (tags; clusters), vs a share-count test + BH
  ledger          plain BH vs witness-weighted vs concept-weighted BH on gaps.audit's conformal
                  p-values (recall, FDP)                                       [kill: no gain or FDP > q]
  fixes           concept test counted by text and step-down (fix 1); style map (fix 2); peaks
                  inside flagged concepts (fix 3); text x polarity kernel (fix 4); concept-weighted
                  ledger (fix 5)
  remainder       unmapped-vs-mapped test: rejects for a skipped theme, not for scattered missing links
  speed           seconds for 10,000 permutations, full vs blocked
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import zlib
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from eval.suite import board as B  # noqa: E402
from eval.suite import data as D  # noqa: E402
from eval.suite import perturb as P  # noqa: E402
from eval.suite import stats  # noqa: E402
from eval.suite.links import _FLIPS, strip_title  # noqa: E402
from lblkit import __version__  # noqa: E402
from lblkit.gaps.calibrate import auc as _auc  # noqa: E402
from lblkit.twosample import core as C  # noqa: E402

COMP = "coverage"
ALPHA = 0.05
Q = 0.10
# size: the share of no-difference runs that still reject; 18 runs per cell cannot pin a band around 0.05,
# so the gate is the point value at most 0.10 (two false alarms in 18). Other gates use the 95% interval.
GATES = {"size": ("max_value", 0.10), "auc": ("min", 0.80), "power": ("min", 0.80), "recall": ("min", 0.80),
         "fdp": ("max", 0.10), "precision": ("min", 0.80)}
METHOD = "kernel_two_sample"
CONCEPT_DEFAULT = "stratified[tags]"  # the concept test compare() uses by default (shares by clause count)
# fix 1 variants of the per-concept test (name -> switches of lblkit.twosample.core.concept_test)
CONCEPT_VARIANTS = {
    "stratified[tags]": {"kernel": True, "text": False, "step_down": False},
    "stratified[tags,text]": {"kernel": True, "text": True, "step_down": False},
    "stratified[tags,step-down]": {"kernel": True, "text": False, "step_down": True},
    "stratified[tags,text,step-down]": {"kernel": True, "text": True, "step_down": True},
    "share[tags,text,step-down]": {"kernel": False, "text": True, "step_down": True},
}


# ============================================================================= corpora


@dataclass
class Corpus:
    name: str
    ids: list[str]
    texts: list[str]
    tags: list[str]
    domain: str
    held_out: bool = False


def nist53() -> Corpus | None:
    p = ROOT / "benchmarks" / "nist_171_53" / "data" / "target.csv"
    if not p.exists():
        return None
    t = pl.read_csv(p)
    return Corpus("nist53", t["clause_id"].to_list(), t["text"].to_list(), t["heading"].to_list(), "nist")


def cftc_eu_clauses() -> Corpus | None:
    d = D.cftc_clause()
    if d is None:
        return None
    first = d.gold.group_by("source_id", maintain_order=True).agg(pl.col("element").first())
    tag = dict(zip(first["source_id"], first["element"]))
    ids = d.src["clause_id"].to_list()
    return Corpus("cftc_clause_eu", ids, d.src["text"].to_list(), [tag.get(c, "untagged") for c in ids], "cftc",
                  held_out=True)


# ============================================================================= cases


@dataclass
class Case:
    ida: list[str]
    ta: list[str]
    ga: list[str]
    idb: list[str]
    tb: list[str]
    gb: list[str]
    gap_a: set  # clauses in A whose concept is gone/thinned in B
    gap_b: set
    planted: dict  # concept -> side where it is thinner ("a" or "b")
    null: bool


def _perturb_b(tier: str, ids, texts, tags, rng, domain):
    if tier == "T1":
        return ids, [P.wrap_lines(P.ocr_noise(t, rng)) for t in texts], tags
    if tier == "T2":
        return ids, [P.vocab_shift(P.paraphrase(strip_title(t), rng), rng, domain) for t in texts], tags
    if tier == "T3":
        oi, ot, og = [], [], []
        i = 0
        while i < len(texts):
            if rng.random() < 0.4 and (parts := P.split_clause(texts[i])):
                for k, part in enumerate(parts):
                    oi.append(f"{ids[i]}#s{k}"), ot.append(part), og.append(tags[i])
                i += 1
                continue
            if i + 1 < len(texts) and tags[i] == tags[i + 1] and rng.random() < 0.3:
                oi.append(f"{ids[i]}+"), ot.append(texts[i] + " " + texts[i + 1]), og.append(tags[i])
                i += 2
                continue
            oi.append(ids[i]), ot.append(texts[i]), og.append(tags[i])
            i += 1
        return oi, ot, og
    return ids, texts, tags


def _decoy(text: str, rng) -> str | None:
    for f in rng.sample(_FLIPS, len(_FLIPS)):
        nt = f(text)
        if nt and nt != text:
            return nt
    return None


# A second decoy set for fix 4, worded with cues that lblkit.twosample.core's polarity word list does
# NOT contain (no not/no/prohibit/may/shall...), so the polarity kernel is not graded on its own list.
def _decoy_free(text: str, rng) -> str | None:
    import re as _re

    forms = [
        (P._MODAL, lambda m: f"is exempt from having{m.group(2)}to {m.group(3)}"),
        (P._MODAL, lambda m: f"is barred from {P.gerund(m.group(3))}"),
        (P._IMP, lambda m: f"{m.group(1)}It is unnecessary to {m.group(2).lower()}"),
        (P._IMP, lambda m: f"{m.group(1)}Avoid {P.gerund(m.group(2))}"),
        (P._IMP, lambda m: f"{m.group(1)}Abstain from {P.gerund(m.group(2))}"),
    ]
    for rx, fn in rng.sample(forms, len(forms)):
        flags = 0 if rx is P._IMP else _re.I
        m = _re.search(rx, text, flags)
        if m:
            return text[: m.start()] + fn(m) + text[m.end():]
    return None


def half_split_case(c: Corpus, tier: str, variant: str, seed: int) -> Case:
    # zlib.crc32, not hash(): Python salts str hashes per process, which made cases differ run to run
    rng = random.Random(seed * 7919 + zlib.crc32(f"{c.name}|{tier}|{variant}".encode()) % 997)
    n = len(c.ids)
    order = list(range(n))
    rng.shuffle(order)
    half = set(order[: n // 2])
    A = [i for i in range(n) if i in half]
    Bi = [i for i in range(n) if i not in half]
    counts = {}
    for t in c.tags:
        counts[t] = counts.get(t, 0) + 1
    cands = sorted(t for t, k in counts.items() if k >= 8 and t != "untagged")
    f1, f2 = rng.sample(cands, 2)
    keep = 0.0 if variant == "gone" else (0.25 if variant == "thinned" else 1.0)
    region: dict = {}
    if variant == "part":
        # a sub-theme of the concept goes: the half of its clauses nearest one of them
        for f in (f1, f2):
            members = [i for i in range(n) if c.tags[i] == f]
            Zf = C.embed_texts([c.texts[i] for i in members], "tfidf")
            sim = Zf @ Zf[rng.randrange(len(members))]
            cut = np.median(sim)
            region[f] = {members[k] for k in range(len(members)) if sim[k] >= cut}

    def drop(idx, f):
        out, gone = [], []
        for i in idx:
            hit = (i in region[f]) if variant == "part" else (c.tags[i] == f and rng.random() >= keep)
            if hit:
                gone.append(i)
            else:
                out.append(i)
        return out, gone

    planted, gap_a, gap_b = {}, set(), set()
    if variant != "null":
        Bi, gone_b = drop(Bi, f1)
        A, gone_a = drop(A, f2)
        planted = {f1: "b", f2: "a"}
        if variant == "part":
            gap_a = {c.ids[i] for i in A if i in region[f1]}
            gap_b = {c.ids[i] for i in Bi if i in region[f2]}
        else:
            gap_a = {c.ids[i] for i in A if c.tags[i] == f1}
            gap_b = {c.ids[i] for i in Bi if c.tags[i] == f2}
    ida, ta, ga = [c.ids[i] for i in A], [c.texts[i] for i in A], [c.tags[i] for i in A]
    idb, tb, gb = [c.ids[i] for i in Bi], [c.texts[i] for i in Bi], [c.tags[i] for i in Bi]
    if tier in ("T4", "T4b") and variant != "null":
        # deleted clauses come back as look-alikes that say something else
        mk = _decoy if tier == "T4" else _decoy_free
        for i in gone_b:
            if (d := mk(c.texts[i], rng)):
                idb.append(c.ids[i] + "#decoy"), tb.append(d), gb.append(f1)
        for i in gone_a:
            if (d := mk(c.texts[i], rng)):
                ida.append(c.ids[i] + "#decoy"), ta.append(d), ga.append(f2)
    idb, tb, gb = _perturb_b(tier, idb, tb, gb, rng, c.domain)
    if tier == "T3":
        gap_b = {i for i in idb if i.split("#")[0].rstrip("+") in gap_b}
    return Case(ida, ta, ga, idb, tb, gb, gap_a, gap_b, planted, variant == "null")


# ============================================================================= scoring one case


def share_test(ga, gb, P_: int, rng) -> dict:
    """Baseline: per concept, is its share of A different from its share of B? Permutation of
    side labels, two-sided, on the share difference. Counts only, no text."""
    tags = np.array(list(ga) + list(gb), dtype=object)
    is_b = np.r_[np.zeros(len(ga), bool), np.ones(len(gb), bool)]
    labs = sorted(set(tags))
    n, m = (~is_b).sum(), is_b.sum()
    obs = {g: ((tags == g) & ~is_b).sum() / n - ((tags == g) & is_b).sum() / m for g in labs}
    L = C._kernel_perm_labels(is_b, P_, rng)
    out = {}
    for g in labs:
        T = (tags == g)[None, :]
        d = (T & ~L).sum(1) / n - (T & L).sum(1) / m
        out[g] = (float((1 + (np.abs(d) >= abs(obs[g]) - 1e-12).sum()) / (1 + P_)), "b" if obs[g] > 0 else "a")
    return out


def concept_flags(results: dict, alpha_q: float):
    """results: concept -> (p, thinner_side). Returns concept -> side for BH-rejected concepts."""
    labs = list(results)
    p = np.array([results[g][0] for g in labs])
    rej = C.bh(p, alpha_q)
    return {g: results[g][1] for g, r in zip(labs, rej) if r}


def stratified(K, is_b, strata, P_, seed):
    pr = C.permutation_test(K, is_b, P_, seed, strata=strata)
    n, m = (~is_b).sum(), is_b.sum()
    out = {}
    for g, (obs, nul) in pr.block_stats.items():
        idx = strata == g
        sa, sb = (idx & ~is_b).sum() / n, (idx & is_b).sum() / m
        out[g] = (float((1 + (nul >= obs - 1e-12).sum()) / (1 + nul.size)), "b" if sa > sb else "a")
    return out, pr


def score_case(cs: Case, P_: int, seed: int, bw_scale: float = 1.0, J: int = 5, with_me=True, with_blocked=True):
    texts = cs.ta + cs.tb
    Z = C.embed_texts(texts, "tfidf", seed=seed)
    na = len(cs.ta)
    Za, Zb = Z[:na], Z[na:]
    is_b = np.r_[np.zeros(na, bool), np.ones(len(cs.tb), bool)]
    ids = cs.ida + cs.idb
    sigma = C.median_bandwidth(Z, seed=seed) * bw_scale
    K = C._kernel_gauss(Z, Z, sigma)
    tags = np.array(cs.ga + cs.gb, dtype=object)
    auto = C.auto_strata(Z, None, seed).astype(object)

    out = {}
    st_tags, pr = stratified(K, is_b, tags, P_, seed)
    st_auto, _ = stratified(K, is_b, auto, P_, seed + 3)
    out["mmd_p"] = pr.p
    # two-sided peaks: per-side max-statistic adjusted p
    gs = np.where(is_b, pr.witness, -pr.witness)
    sa, sb = np.sort(pr.peak_null_a), np.sort(pr.peak_null_b)
    Pn = sa.size
    adj = np.array([(1 + (Pn - np.searchsorted(sb if is_b[i] else sa, gs[i] - 1e-12))) / (1 + Pn) for i in range(len(ids))])
    out["peaks_two"] = adj <= ALPHA
    order = np.argsort(-pr.witness)
    base = np.zeros(len(ids), bool)
    base[[i for i in order[:10] if pr.witness[i] > 0]] = True
    out["peaks_base"] = base
    out["wit_base"] = pr.witness.copy()  # one-sided: B denser (+)
    out["wit_two"] = gs
    # nearest-match baseline: how unlike the other side's closest clause is
    S = Za @ Zb.T
    out["nn"] = np.r_[-S.max(1), -S.max(0)]
    y = np.array([(i in cs.gap_a) or (i in cs.gap_b) for i in ids])
    out["y"] = y
    out["ids"] = ids
    if with_blocked:
        br = C.permutation_test(K, is_b, P_, seed + 1, blocks=tags)
        out["blocked_p"] = br.p
    if with_me:
        out["me_p"] = C.me_test(Za, Zb, J, seed, permutations=P_).p
    rng = np.random.default_rng(seed + 11)
    out["concepts"] = {
        "stratified[tags]": concept_flags(st_tags, Q),
        "share_test[tags]": concept_flags(share_test(cs.ga, cs.gb, P_, rng), Q),
    }
    # fix 1: count by text (characters, not clauses) and step-down testing
    mass = C.text_mass(texts)
    for name, kw in CONCEPT_VARIANTS.items():
        ct = C.concept_test(is_b, tags, P_, seed + 17, K=K if kw["kernel"] else None,
                            mass=mass if kw["text"] else None, step_down=kw["step_down"], q=Q)
        out["concepts"][name] = {g: ("b" if ct.share_a[g] > ct.share_b[g] else "a") for g in ct.flagged}
    # fix 4: text kernel times a polarity-and-modality kernel
    Kpol = K * C.polarity_kernel(C.polarity_features(texts))
    prp = C.permutation_test(Kpol, is_b, P_, seed + 29)
    out["mmd_pol_p"] = prp.p
    out["wit_pol"] = np.where(is_b, prp.witness, -prp.witness)
    kw = CONCEPT_VARIANTS[CONCEPT_DEFAULT]
    ct = C.concept_test(is_b, tags, P_, seed + 17, K=Kpol, mass=mass if kw["text"] else None,
                        step_down=kw["step_down"], q=Q)
    out["concepts"][CONCEPT_DEFAULT[:-1] + ",polarity]"] = {
        g: ("b" if ct.share_a[g] > ct.share_b[g] else "a") for g in ct.flagged}
    # fix 3: peaks only inside flagged concepts (the default concept test's flags)
    cp = C.concept_peaks(K, is_b, tags, out["concepts"][CONCEPT_DEFAULT], P_, seed + 23, ALPHA)
    f3 = np.zeros(len(ids), bool)
    for v in cp.values():
        f3[v["clauses"]] = True
    out["peaks_concept"] = f3
    # clusters: a flagged cluster counts as right if most of its members on the thick side are planted gap clauses
    fl = concept_flags(st_auto, Q)
    right = 0
    for g, side in fl.items():
        idx = np.flatnonzero(auto == g)
        thick = idx[is_b[idx]] if side == "a" else idx[~is_b[idx]]
        if thick.size and y[thick].mean() >= 0.5:
            right += 1
    out["auto_flags"] = (len(fl), right)
    return out


# ============================================================================= aggregation


def _rate_ci(x):
    x = np.asarray(x, float)
    return stats.mean_ci(x) if x.size else (float("nan"),) * 3


def _gate(metric, lo, hi, value):
    g = GATES.get(metric)
    if g is None or lo != lo:
        return None, None
    if g[0] == "max_value":
        return f"<= {g[1]:g}", bool(value <= g[1] + 1e-9)
    if g[0] == "min":
        return f">= {g[1]:g}", bool(lo >= g[1])
    return f"<= {g[1]:g}", bool(hi <= g[1])


class Board(B.Board):
    def add(self, component, check, dataset, tier, method, metric, vci, *, chance=None, n=0, variant="", note=""):
        v, lo, hi = vci
        g, ok = _gate(metric, lo, hi, v)
        self.rows.append({"component": component, "check": check, "dataset": dataset, "tier": tier,
                          "variant": variant, "method": method, "metric": metric, "value": v, "lo": lo, "hi": hi,
                          "chance": None if chance is None else float(chance), "n": int(n), "gate": g, "passed": ok,
                          "note": note})


def half_split(b: Board, c: Corpus, tiers, seeds: int, reps: int, P_: int, log):
    for tier in tiers:
        for variant in ("null", "gone", "thinned", "part"):
            if tier in ("T4", "T4b") and variant in ("null", "part"):
                continue
            if variant == "part" and tier not in ("T0", "T2"):
                continue
            rej = {"mmd": [], "me": [], "blocked": [], "mmd_pol": []}
            ys, sc = [], {"wit_base": [], "wit_two": [], "nn": [], "wit_pol": []}
            pk = {"peaks_base": [0, 0, 0], "peaks_two": [0, 0, 0], "peaks_concept": [0, 0, 0]}  # true flags, flags, positives
            con = {k: [0, 0, 0] for k in ("stratified[tags]", "share_test[tags]", *CONCEPT_VARIANTS,
                                          CONCEPT_DEFAULT[:-1] + ",polarity]")}  # right, flags, planted
            auto = [0, 0, 0]
            t0 = time.perf_counter()
            for s in range(seeds):
                for r in range(reps):
                    sd = s * 100 + r
                    cs = half_split_case(c, tier, variant, sd)
                    o = score_case(cs, P_, sd)
                    rej["mmd"].append(o["mmd_p"] <= ALPHA)
                    rej["me"].append(o["me_p"] <= ALPHA)
                    rej["blocked"].append(o["blocked_p"] <= ALPHA)
                    rej["mmd_pol"].append(o["mmd_pol_p"] <= ALPHA)
                    if not cs.null:
                        ys.append(o["y"])
                        for k in sc:
                            sc[k].append(o[k])
                        for k in pk:
                            f = o[k]
                            pk[k][0] += int((f & o["y"]).sum())
                            pk[k][1] += int(f.sum())
                            pk[k][2] += int(o["y"].sum())
                    for k in con:
                        fl = o["concepts"][k]
                        con[k][0] += sum(1 for g, sd_ in fl.items() if cs.planted.get(g) == sd_)
                        con[k][1] += len(fl)
                        con[k][2] += len(cs.planted)
                    auto[0] += o["auto_flags"][1]
                    auto[1] += o["auto_flags"][0]
                    auto[2] += len(cs.planted)
            nrun = seeds * reps
            log(f"  {c.name} {tier} {variant}: {nrun} cases in {time.perf_counter() - t0:.0f}s")
            T = "T5" if c.held_out else tier
            vt = f"half-split, {variant}" + (f", {tier} on B" if c.held_out and tier != "T0" else "")
            metric = "size" if variant == "null" else "power"
            for k, name in (("mmd", "MMD permutation test (base)"), ("me", "ME test (base)"),
                            ("blocked", "blocked within-concept test"), ("mmd_pol", "MMD, text x polarity kernel")):
                b.add(COMP, "global test", c.name, T, name, metric, _rate_ci(rej[k]), chance=ALPHA, n=nrun, variant=vt)
            if variant == "null":
                for k in con:
                    b.add(COMP, "concept flags", c.name, T, k, "false_flags_per_case",
                          _rate_ci([con[k][1] / nrun]), n=nrun, variant=vt)
                b.add(COMP, "concept flags", c.name, T, "stratified[clusters]", "false_flags_per_case",
                      _rate_ci([auto[1] / nrun]), n=nrun, variant=vt)
                continue
            y = np.concatenate(ys)
            for k, name in (("wit_base", "witness, one-sided (base)"), ("wit_two", "witness, two-sided"),
                            ("wit_pol", "witness, two-sided, text x polarity"), ("nn", "1 - best match (baseline)")):
                b.add(COMP, "find the gap clauses", c.name, T, name, "auc", stats.auc_ci(np.concatenate(sc[k]), y),
                      chance=0.5, n=len(y), variant=vt)
            for k, name in (("peaks_base", "top-10 peaks, one-sided (base)"), ("peaks_two", "two-sided peaks, FWER 0.05 per side"),
                            ("peaks_concept", "peaks inside flagged concepts")):
                tp, fl, pos = pk[k]
                b.add(COMP, "reported peaks", c.name, T, name, "precision", (tp / fl if fl else float("nan"),) * 3,
                      n=fl, variant=vt, note="no peaks reported" if not fl else "")
                b.add(COMP, "reported peaks", c.name, T, name, "recall", (tp / pos if pos else float("nan"),) * 3,
                      n=pos, variant=vt)
            for k in con:
                right, fl, pl_ = con[k]
                b.add(COMP, "concept flags", c.name, T, k, "recall", stats.ratio_ci([right], [pl_]) if pl_ else (float("nan"),) * 3,
                      n=pl_, variant=vt)
                b.add(COMP, "concept flags", c.name, T, k, "fdp", ((fl - right) / fl if fl else 0.0,) * 3, n=fl, variant=vt)
            b.add(COMP, "concept flags", c.name, T, "stratified[clusters]", "fdp",
                  ((auto[1] - auto[0]) / auto[1] if auto[1] else 0.0,) * 3, n=auto[1], variant=vt,
                  note="right = most of the cluster's thick-side clauses are planted")
            b.add(COMP, "concept flags", c.name, T, "stratified[clusters]", "recall",
                  (min(1.0, auto[0] / auto[2]),) * 3, n=auto[2], variant=vt)


# ============================================================================= style alignment (fix 2)


def thirds_case(c: Corpus, tier: str, variant: str, seed: int):
    """Three disjoint parts of one rulebook: part 1 gives mapped pairs (clause, reworded clause) to
    fit the style map on; A = part 2 as is; B = part 3 reworded (the tier). Gaps as in the half
    split. A and B share no clause, so the permutation test stays valid; the pairs teach only style."""
    rng = random.Random(seed * 31 + zlib.crc32(f"{c.name}|thirds|{tier}|{variant}".encode()) % 997)
    idx = list(range(len(c.ids)))
    rng.shuffle(idx)
    k = len(idx) // 3
    tr, A, Bi = idx[:k], idx[k:2 * k], idx[2 * k:]
    counts: dict = {}
    for i in A + Bi:
        counts[c.tags[i]] = counts.get(c.tags[i], 0) + 1
    f1, f2 = rng.sample(sorted(t for t, n in counts.items() if n >= 8 and t != "untagged"), 2)
    if variant != "null":
        Bi = [i for i in Bi if c.tags[i] != f1]
        A = [i for i in A if c.tags[i] != f2]
    tt = [c.texts[i] for i in tr]
    _, tt2, _ = _perturb_b(tier, [c.ids[i] for i in tr], tt, [c.tags[i] for i in tr], rng, c.domain)
    _, tb, _ = _perturb_b(tier, [c.ids[i] for i in Bi], [c.texts[i] for i in Bi], [c.tags[i] for i in Bi], rng, c.domain)
    ta = [c.texts[i] for i in A]
    y = np.array([c.tags[i] == f1 for i in A] + [c.tags[i] == f2 for i in Bi])
    return ta, tb, tt, tt2, y


STYLE_METHODS = {"no alignment (TF-IDF)": None, "Procrustes rotation (LSA)": "procrustes", "CCA (LSA)": "cca"}


def style(b: "Board", c: Corpus, seeds: int, reps: int, P_: int, log):
    for tier in ("T0", "T2"):
        for variant in ("null", "gone"):
            rej = {k: [] for k in STYLE_METHODS}
            auc = {k: ([], []) for k in STYLE_METHODS}
            t0 = time.perf_counter()
            for sd_ in range(seeds * reps):
                ta, tb, tt, tt2, y = thirds_case(c, tier, variant, sd_)
                na, nb, nt = len(ta), len(tb), len(tt)
                texts = ta + tb + tt + tt2
                is_b = np.r_[np.zeros(na, bool), np.ones(nb, bool)]
                pairs = [(na + nb + j, na + nb + nt + j) for j in range(nt)]  # rows of tt and tt2 in the pooled texts
                Zt = C.embed_texts(texts, "tfidf", seed=sd_)
                Zl = C.embed_texts(texts, "lsa", 128, seed=sd_)
                for name, kind in STYLE_METHODS.items():
                    if kind is None:
                        Z = Zt[: na + nb]
                    else:
                        sm = C.fit_style_map(Zl, Zl, pairs, kind, 32, 0.1)
                        Za, _ = sm.transform(Zl[:na], Zl[:1])
                        _, Zb = sm.transform(Zl[:1], Zl[na:na + nb])
                        Z = np.vstack([Za, Zb])
                    K = C._kernel_gauss(Z, Z, C.median_bandwidth(Z, seed=sd_))
                    pr = C.permutation_test(K, is_b, P_, sd_)
                    rej[name].append(pr.p <= ALPHA)
                    if variant != "null":
                        auc[name][0].append(np.where(is_b, pr.witness, -pr.witness))
                        auc[name][1].append(y)
            n = seeds * reps
            log(f"  {c.name} style {tier} {variant}: {n} cases in {time.perf_counter() - t0:.0f}s")
            T = "T5" if c.held_out else tier
            vt = f"thirds, {variant}" + (f", {tier} on B" if c.held_out and tier != "T0" else "")
            for name in STYLE_METHODS:
                b.add(COMP, "style alignment", c.name, T, name, "size" if variant == "null" else "power",
                      _rate_ci(rej[name]), chance=ALPHA, n=n, variant=vt,
                      note="style map fitted on separate mapped pairs (part 1)" if STYLE_METHODS[name] else "")
                if variant != "null":
                    b.add(COMP, "style alignment", c.name, T, name, "auc",
                          stats.auc_ci(np.concatenate(auc[name][0]), np.concatenate(auc[name][1])),
                          chance=0.5, n=int(sum(len(v) for v in auc[name][1])), variant=vt)


# ============================================================================= real pairs


def _themes(d):
    """(name, target clauses to remove, source clauses that become gaps)."""
    g = d.gold
    if "element" in g.columns:
        out = []
        for e in sorted(set(g["element"])):
            rm = set(g.filter(pl.col("element") == e)["target_id"])
            gone = g.group_by("source_id").agg(pl.col("target_id").is_in(list(rm)).all().alias("x")).filter("x")
            if gone.height >= 2:
                out.append((e, rm, set(gone["source_id"])))
        return out
    th = pl.read_csv(ROOT / "benchmarks" / "nist_171_53" / "data" / "target.csv")
    sh = pl.read_csv(ROOT / "benchmarks" / "nist_171_53" / "data" / "source.csv")
    out = []
    for f in sorted(set(sh["heading"])):
        rm = set(th.filter(pl.col("heading") == f)["clause_id"])
        gone = g.group_by("source_id").agg(pl.col("target_id").is_in(list(rm)).all().alias("x")).filter("x")
        if gone.height >= 3:
            out.append((f, rm, set(gone["source_id"])))
    return out


def _source_tags(d):
    """A concept tag per source clause, where the benchmark has one (in source order), else None."""
    if "element" in d.gold.columns:
        first = d.gold.group_by("source_id", maintain_order=True).agg(pl.col("element").first())
        tag = dict(zip(first["source_id"], first["element"]))
        return np.array([tag.get(c, "untagged") for c in d.src["clause_id"]], dtype=object)
    p = ROOT / "benchmarks" / "nist_171_53" / "data" / "source.csv"
    if d.name == "nist" and p.exists():
        sh = pl.read_csv(p)
        tag = dict(zip(sh["clause_id"], sh["heading"]))
        return np.array([tag.get(c, "untagged") for c in d.src["clause_id"]], dtype=object)
    return None


def cross(b: Board, d, seeds: int, reps: int, P_: int, log, tier="T0"):
    themes = _themes(d)
    linked = set(d.gold["source_id"])
    ys, wit, nn, rem_theme, rem_scat, wit_cca = [], [], [], [], [], []
    led = {"plain": [0, 0, 0], "weighted": [0, 0, 0], "concept[clusters]": [0, 0, 0], "concept[tags]": [0, 0, 0]}  # tp, flags, gaps
    stags = _source_tags(d)
    t0 = time.perf_counter()
    for s in range(seeds):
        for r in range(reps):
            sd = s * 100 + r
            rng = random.Random(sd)
            name, rm, gap = themes[sd % len(themes)]
            tgt = d.tgt.filter(~pl.col("clause_id").is_in(list(rm)))
            ts, tt = d.src["text"].to_list(), tgt["text"].to_list()
            Z = C.embed_texts(ts + tt, "tfidf", seed=sd)
            na = len(ts)
            is_b = np.r_[np.zeros(na, bool), np.ones(len(tt), bool)]
            K = C._kernel_gauss(Z, Z, C.median_bandwidth(Z, seed=sd))
            pr = C.permutation_test(K, is_b, P_, sd)
            mask = np.array([c in linked for c in d.src["clause_id"]])
            y = np.array([c in gap for c in d.src["clause_id"]])[mask]
            ys.append(y)
            wit.append((-pr.witness[:na])[mask])
            nn.append((-(Z[:na] @ Z[na:].T).max(1))[mask])
            # fix 2 on a real pair: CCA fitted on the mapping's own pairs (those left after the removal)
            Zl = C.embed_texts(ts + tt, "lsa", 128, seed=sd)
            ps_, pt_ = {c: i for i, c in enumerate(d.src["clause_id"])}, {c: j for j, c in enumerate(tgt["clause_id"])}
            prs = [(ps_[a], na + pt_[t_]) for a, t_ in zip(d.gold["source_id"], d.gold["target_id"]) if a in ps_ and t_ in pt_]
            sm = C.fit_style_map(Zl, Zl, prs, "cca", 32, 0.1)
            Za_, _ = sm.transform(Zl[:na], Zl[:1])
            _, Zb_ = sm.transform(Zl[:1], Zl[na:])
            Zc = np.vstack([Za_, Zb_])
            prc = C.permutation_test(C._kernel_gauss(Zc, Zc, C.median_bandwidth(Zc, seed=sd)), is_b, P_, sd)
            wit_cca.append((-prc.witness[:na])[mask])
            # remainder: theme skipped (links of the theme's gap sources dropped) vs as many random sources dropped
            src_linked = sorted(linked)
            for kind, drop in (("theme", gap), ("scattered", set(rng.sample(src_linked, len(gap))))):
                keep = [c for c in src_linked if c not in drop]
                un = [c for c in d.src["clause_id"] if c in drop]
                if len(un) < 2:
                    continue
                pos = {c: i for i, c in enumerate(d.src["clause_id"])}
                Zs = C.embed_texts(ts, "tfidf", seed=sd)
                Zm, Zu = Zs[[pos[c] for c in keep]], Zs[[pos[c] for c in un]]
                Zp = np.vstack([Zm, Zu])
                ib = np.r_[np.zeros(len(Zm), bool), np.ones(len(Zu), bool)]
                p = C.permutation_test(C._kernel_gauss(Zp, Zp, C.median_bandwidth(Zp)), ib, P_, sd).p
                (rem_theme if kind == "theme" else rem_scat).append(p <= ALPHA)
            # ledger: theme removed from the target + as many links hidden (missing links, target kept)
            hide = set(rng.sample(sorted(linked - gap), min(len(gap), len(linked - gap))))
            mp = d.gold.select("source_id", "target_id").filter(
                ~pl.col("source_id").is_in(list(gap | hide)) & ~pl.col("target_id").is_in(list(rm)))
            from lblkit.gaps import audit

            res = audit(d.src, tgt, mp, checks=("uncovered",), alpha=Q, seed=sd)
            unc = [f for f in res.findings if f.kind == "uncovered"]
            uid = [f.source[0] for f in unc]
            pv = np.array([f.evidence["p"] for f in unc])
            truth = np.array([u in gap for u in uid])
            pos = {c: i for i, c in enumerate(d.src["clause_id"])}
            w = np.array([-pr.witness[pos[u]] for u in uid])
            unc_mask = np.array([c in set(uid) for c in d.src["clause_id"]])
            order = {c: k for k, c in enumerate(c for c, u in zip(d.src["clause_id"], unc_mask) if u)}
            cl = C.auto_strata(C.embed_texts(ts, "tfidf", seed=sd), None, sd)
            w_cl = C.concentration_weights(cl, unc_mask)
            w_tg = C.concentration_weights(stags, unc_mask) if stags is not None else None
            tests = [("plain", C.bh(pv, Q)), ("weighted", C.weighted_bh(pv, C.witness_weights(w), Q)),
                     ("concept[clusters]", C.weighted_bh(pv, np.array([w_cl[order[u]] for u in uid]), Q))]
            if w_tg is not None:
                tests.append(("concept[tags]", C.weighted_bh(pv, np.array([w_tg[order[u]] for u in uid]), Q)))
            for k, rej in tests:
                led[k][0] += int((rej & truth).sum())
                led[k][1] += int(rej.sum())
                led[k][2] += int(truth.sum())
    log(f"  {d.name} cross: {seeds * reps} cases in {time.perf_counter() - t0:.0f}s")
    T = "T5" if d.name == "cftc_clause" else tier
    vt = "real pair, one concept removed from the target"
    y = np.concatenate(ys)
    b.add(COMP, "find the gap clauses", d.name, T, "witness, two-sided", "auc", stats.auc_ci(np.concatenate(wit), y),
          chance=0.5, n=len(y), variant=vt)
    b.add(COMP, "find the gap clauses", d.name, T, "1 - best match (baseline)", "auc",
          stats.auc_ci(np.concatenate(nn), y), chance=0.5, n=len(y), variant=vt)
    b.add(COMP, "find the gap clauses", d.name, T, "witness, two-sided, CCA on mapped pairs", "auc",
          stats.auc_ci(np.concatenate(wit_cca), y), chance=0.5, n=len(y), variant=vt,
          note="style map fitted on the mapping's pairs, the gap's own links excluded")
    b.add(COMP, "remainder: theme or scattered", d.name, T, "MMD on unmapped vs mapped", "power", _rate_ci(rem_theme),
          chance=ALPHA, n=len(rem_theme), variant="the mapping skipped one concept's clauses")
    b.add(COMP, "remainder: theme or scattered", d.name, T, "MMD on unmapped vs mapped", "size", _rate_ci(rem_scat),
          chance=ALPHA, n=len(rem_scat), variant="as many links missing at random")
    for k, name in (("plain", "conformal p + BH (gaps.audit today)"), ("weighted", "conformal p + witness-weighted BH"),
                    ("concept[clusters]", "conformal p + concept-weighted BH (clusters)"),
                    ("concept[tags]", "conformal p + concept-weighted BH (tags)")):
        tp, fl, gp = led[k]
        if k == "concept[tags]" and stags is None:
            continue
        b.add(COMP, "gap ledger", d.name, T, name, "recall", stats.ratio_ci([tp], [gp]) if gp else (float("nan"),) * 3,
              n=gp, variant="concept removed from target + as many links hidden; q = 0.1")
        b.add(COMP, "gap ledger", d.name, T, name, "fdp", ((fl - tp) / fl if fl else 0.0,) * 3, n=fl,
              variant="concept removed from target + as many links hidden; q = 0.1")


def speed(b: Board, log):
    rng = np.random.default_rng(0)
    for N in (1000, 3000):
        Z = rng.standard_normal((N, 50))
        Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        K = C._kernel_gauss(Z, Z, 1.0)
        is_b = rng.random(N) < 0.5
        blocks = rng.integers(0, 20, N)
        for name, kw in (("full Gram", {}), ("blocked by 20 concepts", {"blocks": blocks})):
            t = time.perf_counter()
            C.permutation_test(K, is_b, 10000, 0, **kw)
            sec = time.perf_counter() - t
            b.add(COMP, "speed", f"synthetic N={N}", "T0", name, "seconds_10k_permutations", (sec, sec, sec),
                  n=N, variant="NumPy, one machine, includes witness extremes for the full Gram")
            log(f"  speed N={N} {name}: {sec:.1f}s")


# ============================================================================= main


def run(seeds=3, reps=6, P_=300, quick=False, log=print):
    b = Board()
    tiers = ("T0", "T1", "T2", "T3", "T4", "T4b")
    for c in (nist53(), cftc_eu_clauses()):
        if c is None:
            continue
        half_split(b, c, ("T0", "T2", "T3", "T4", "T4b") if c.held_out else tiers, seeds, reps, P_, log)
        style(b, c, seeds, reps, P_, log)
    for d in D.link_datasets(("nist", "cftc_units", "cftc_clause")):
        cross(b, d, seeds, reps, P_, log)
    if not quick:
        speed(b, log)
    return b.frame()


def regate(df: pl.DataFrame) -> pl.DataFrame:
    """Recompute gate and passed from GATES (lets a gate change without rerunning the eval)."""
    rows = []
    for r in df.to_dicts():
        r["gate"], r["passed"] = _gate(r["metric"], r["lo"] if r["lo"] is not None else float("nan"), r["hi"], r["value"])
        rows.append(r)
    return pl.DataFrame(rows, schema=df.schema)


def write(df: pl.DataFrame, seeds: int, reps: int, perms: int):
    res = ROOT / "eval" / "suite" / "results"
    res.mkdir(parents=True, exist_ok=True)
    df.write_csv(res / "twosample.csv")
    card = {
        "schema": "lblkit.method-score/v1", "method": METHOD, "kind": "other", "status": "experimental",
        "summary": "Kernel two-sample tests (MMD witness, ME test) with lblkit's enhancements; eval: eval/suite/twosample.py.",
        "reference": "Gretton et al. 2012; Jitkrittum et al. 2016", "lblkit_version": __version__,
        "seeds": seeds, "reps_per_seed": reps, "permutations": perms,
        "datasets": sorted(set(df["dataset"])), "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": [{k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()} | {"is_method": True}
                 for r in df.to_dicts()],
    }
    (ROOT / "eval" / "scores").mkdir(exist_ok=True)
    (ROOT / "eval" / "scores" / f"{METHOD}.json").write_text(json.dumps(card, indent=1))
    print(f"{df.height} rows -> eval/suite/results/twosample.csv, eval/scores/{METHOD}.json")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--reps", type=int, default=6, help="cases per seed and cell")
    ap.add_argument("--perms", type=int, default=300)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--regate", action="store_true", help="only recompute gates on the last results")
    a = ap.parse_args(argv)
    if a.regate:
        old = json.loads((ROOT / "eval" / "scores" / f"{METHOD}.json").read_text())
        df = pl.read_csv(ROOT / "eval" / "suite" / "results" / "twosample.csv", infer_schema_length=10000)
        write(regate(df), old["seeds"], old["reps_per_seed"], old["permutations"])
        return
    seeds, reps = (1, 2) if a.quick else (a.seeds, a.reps)
    df = run(seeds, reps, a.perms, a.quick)
    write(df, seeds, reps, a.perms)


if __name__ == "__main__":
    main()
