"""Mapping checks (lblkit.gaps): retrieve, verify, uncovered.

  retrieve   for each source clause, rank every target clause. Is a right one near the top?
             (hit@1, hit@3, recall@10 of all right targets; chance from the hypergeometric)
  verify     10% of the gold links rewired to a wrong target. Does the method's score put the
             wrong links first? (AUC; chance 0.5). T5: Venn-Abers fitted on NIST, applied to
             EU-CFTC (expected calibration error). T4s: the same look-alike swap in a mapping
             thinned to half its links. T4b: the look-alike is drawn from targets the mapping
             already links near the source (built to beat the mapping-context check).
  uncovered  hide the links of some sources (a link is missing) and delete the targets of others
             (a real gap). Can the method tell the two apart (AUC), and do its "likely gap"
             calls keep the false discovery rate under alpha = 0.1 (FDP)?
"""

from __future__ import annotations

import random
import re

import numpy as np
import polars as pl

from lblkit.gaps import audit
from lblkit.gaps.calibrate import VennAbers, expected_calibration_error
from lblkit.gaps.text import modality, numbers

from . import perturb as P
from . import stats
from .data import LinkData
from .methods import similarity

COMPONENT_R, COMPONENT_V, COMPONENT_U = "retrieve", "verify", "uncovered"
_TITLE = re.compile(r"^\s*[A-Z][A-Za-z/,\- ]{2,70}?\.\s+(?=[A-Z\[])")


def strip_title(text: str) -> str:
    """'Account Management. Define ...' -> 'Define ...' (NIST titles repeat across 171 and 53)."""
    return _TITLE.sub("", text, count=1)


def with_text(df: pl.DataFrame, fn) -> pl.DataFrame:
    return df.with_columns(pl.Series("text", [fn(t) for t in df["text"].to_list()]))


def surface(d: LinkData, tier: str, seed: int):
    """Meaning-preserving variants shared by every mapping check."""
    rng = random.Random(seed * 101 + 7)
    src, tgt = d.src, d.tgt
    if tier == "T1":
        src = with_text(src, lambda t: P.wrap_lines(P.ocr_noise(t, rng)))
        tgt = with_text(tgt, lambda t: P.wrap_lines(P.ocr_noise(t, rng)))
    elif tier == "T2":
        tgt = with_text(tgt, lambda t: P.vocab_shift(P.paraphrase(strip_title(t), rng), rng, d.domain))
    return src, tgt


def _gold_sets(gold: pl.DataFrame) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for s, t in zip(gold["source_id"], gold["target_id"]):
        out.setdefault(s, set()).add(t)
    return out


# ============================================================================= retrieve


def _restructure(tgt: pl.DataFrame, gold: pl.DataFrame, rng: random.Random):
    """T3: split half of the linked targets in two (both halves count as right), merge a third
    of the unlinked neighbours pairwise (the merged clause is right if either part was)."""
    gs = set(gold["target_id"])
    rows = tgt.to_dicts()
    out, newgold = [], []
    old_to_new: dict[str, list[str]] = {}
    i = 0
    while i < len(rows):
        r = rows[i]
        cid = r["clause_id"]
        if cid in gs and rng.random() < 0.5 and (parts := P.split_clause(r["text"])):
            for k, part in enumerate(parts):
                out.append({"clause_id": f"{cid}#s{k}", "text": part})
                old_to_new.setdefault(cid, []).append(f"{cid}#s{k}")
            i += 1
            continue
        if i + 1 < len(rows) and cid not in gs and rows[i + 1]["clause_id"] not in gs and rng.random() < 0.33:
            nid = f"{cid}+{rows[i + 1]['clause_id']}"
            out.append({"clause_id": nid, "text": r["text"] + " " + rows[i + 1]["text"]})
            i += 2
            continue
        out.append(r)
        old_to_new[cid] = [cid]
        i += 1
    for s, t in zip(gold["source_id"], gold["target_id"]):
        for nt in old_to_new.get(t, []):
            newgold.append({"source_id": s, "target_id": nt})
    return pl.DataFrame(out).select("clause_id", "text"), pl.DataFrame(newgold).unique()


_FLIPS = [lambda t: P.negate(t, "hidden"), lambda t: P.threshold_change(t, "hidden"),
          lambda t: P.modal_flip(t, "hidden"), lambda t: P.negate(t, "explicit")]


def _decoys(tgt: pl.DataFrame, gold: pl.DataFrame, rng: random.Random):
    """T4: next to every linked target, a near-duplicate that says something else (a meaning
    flip in other words). The decoy is wrong; a lexical ranker sees two near-identical clauses."""
    gs = set(gold["target_id"])
    extra = []
    for r in tgt.iter_rows(named=True):
        if r["clause_id"] not in gs:
            continue
        for f in rng.sample(_FLIPS, len(_FLIPS)):
            nt = f(r["text"])
            if nt and nt != r["text"]:
                extra.append({"clause_id": r["clause_id"] + "#decoy", "text": nt})
                break
    return pl.concat([tgt, pl.DataFrame(extra, schema=tgt.schema)]) if extra else tgt, len(extra)


def conflict_filter(S: np.ndarray, src: list[str], tgt: list[str], top: int = 10) -> np.ndarray:
    """Re-rank: among each source's top candidates, push down targets whose modality is the
    opposite (must vs must not) or whose quantities differ from a same-unit quantity in the source."""
    S = S.copy()
    tm = [modality(t) for t in tgt]
    tn = [dict(numbers(t)) for t in tgt]
    for i, s in enumerate(src):
        sm, sn = modality(s), dict(numbers(s))
        for j in np.argsort(-S[i])[:top]:
            bad = {sm, tm[j]} == {"must", "must_not"} or (sm == "must" and tm[j] == "may")
            bad |= any(u in tn[j] and abs(tn[j][u] - v) > 1e-9 for u, v in sn.items())
            if bad:
                S[i, j] -= 0.5
    return S


RETRIEVE_METHODS = ("tfidf_word", "tfidf_char", "bm25", "ncd", "tfidf_word+conflict_filter", "random")


def retrieve(board, datasets: list[LinkData], seeds: int):
    for d in datasets:
        for tier in ("T0", "T1", "T2", "T3", "T4"):
            nseeds = 1 if tier == "T0" else seeds
            cases: dict[str, dict[str, list]] = {}
            chance = {"hit@1": [], "hit@3": [], "recall@10": []}
            ndec = 0
            for seed in range(nseeds):
                rng = random.Random(seed * 31 + 3)
                src, tgt = surface(d, tier, seed)
                gold = d.gold
                if "tier" in gold.columns:  # retrieval is scored on the determination's tier-A citations
                    gold = gold.filter(pl.col("tier") == "A")
                gold = gold.select("source_id", "target_id")
                if tier == "T3":
                    tgt, gold = _restructure(tgt, gold, rng)
                if tier == "T4":
                    tgt, nd = _decoys(tgt, gold, rng)
                    ndec += nd
                good = _gold_sets(gold)
                sids, tids = src["clause_id"].to_list(), tgt["clause_id"].to_list()
                a, b = src["text"].to_list(), tgt["text"].to_list()
                rows = [i for i, s in enumerate(sids) if s in good]
                for i in rows:
                    g = len(good[sids[i]] & set(tids))
                    chance["hit@1"].append(stats.chance_hit_at_k(len(tids), g, 1))
                    chance["hit@3"].append(stats.chance_hit_at_k(len(tids), g, 3))
                    chance["recall@10"].append(stats.chance_recall_at_k(len(tids), g, 10))
                for m in RETRIEVE_METHODS:
                    base = m.split("+")[0]
                    S = similarity(base if base != "random" else "random", a, b) if base != "random" else \
                        np.random.default_rng(seed).random((len(a), len(b)))
                    if S is None:
                        continue
                    if m.endswith("+conflict_filter"):
                        S = conflict_filter(S, a, b)
                    c = cases.setdefault(m, {"hit@1": [], "hit@3": [], "recall@10": []})
                    for i in rows:
                        order = np.argsort(-S[i], kind="stable")
                        gset = good[sids[i]]
                        top = [tids[j] for j in order[:10]]
                        c["hit@1"].append(top[0] in gset)
                        c["hit@3"].append(bool(set(top[:3]) & gset))
                        c["recall@10"].append(len(set(top) & gset) / max(1, len(gset & set(tids))))
            for m, c in cases.items():
                for metric, xs in c.items():
                    board.add(COMPONENT_R, "rank targets", d.name, tier, m, metric, stats.mean_ci(xs),
                              chance=float(np.mean(chance[metric])), n=len(xs),
                              note=f"{ndec} decoys" if tier == "T4" else "")


# ============================================================================= verify


def thin(gold: pl.DataFrame, rng: random.Random, keep: float = 0.5) -> pl.DataFrame:
    """A sparser, analyst-style mapping: keep about `keep` of each source's links (at least one)."""
    by: dict[str, list[dict]] = {}
    for r in gold.select("source_id", "target_id").to_dicts():
        by.setdefault(r["source_id"], []).append(r)
    out = []
    for s in sorted(by):
        rs = by[s]
        rng.shuffle(rs)
        out += rs[: max(1, int(round(len(rs) * keep)))]
    return pl.DataFrame(out)


def _block_pool(s: str, t: str, good: dict[str, set[str]], linked_by: dict[str, set[str]]) -> list[str]:
    """Targets of sources that share one of s's other targets: where a context check looks."""
    nb = set().union(*[linked_by[x] - {s} for x in good[s] - {t}]) if good[s] - {t} else set()
    return sorted({u for x in nb for u in good[x]} - good[s])


def _rewire(gold: pl.DataFrame, tgt: pl.DataFrame, fam, rng, mode: str, S=None, sidx=None, frac=0.1):
    tids = tgt["clause_id"].to_list()
    good = _gold_sets(gold)
    rows = gold.select("source_id", "target_id").to_dicts()
    bad = set(rng.sample(range(len(rows)), max(2, int(round(frac * len(rows))))))
    by_fam: dict[str, list[str]] = {}
    for t in tids:
        by_fam.setdefault(fam(t), []).append(t)
    tindex = {t: j for j, t in enumerate(tids)}
    linked_by: dict[str, set[str]] = {}
    for r in rows:
        linked_by.setdefault(r["target_id"], set()).add(r["source_id"])
    out = []
    for k, r in enumerate(rows):
        r = dict(r, correct=True)
        if k in bad:
            if mode == "random":
                pool = tids
            elif mode == "family":
                pool = by_fam.get(fam(r["target_id"]), tids)
            else:
                pool = tids
            pool = [t for t in pool if t not in good[r["source_id"]]] or [t for t in tids if t not in good[r["source_id"]]]
            if mode == "block":
                pool = _block_pool(r["source_id"], r["target_id"], good, linked_by) or pool
            if mode in ("lookalike", "block"):
                i = sidx[r["source_id"]]
                r["target_id"] = max(pool, key=lambda t: S[i, tindex[t]])
            else:
                r["target_id"] = rng.choice(pool)
            r["correct"] = False
        out.append(r)
    return pl.DataFrame(out).unique(["source_id", "target_id"], keep="first", maintain_order=True)


VERIFY_TIERS = {"T0": ("T0", "random"), "T1": ("T1", "random"), "T2": ("T2", "random"),
                "T3": ("T0", "family"), "T4": ("T0", "lookalike"), "T4p": ("T2", "lookalike"),
                "T0s": ("T0", "random"), "T4s": ("T0", "lookalike"), "T4b": ("T0", "block")}
VERIFY_TIER_LABEL = {"T4p": "T4", "T0s": "T3", "T4s": "T4", "T4b": "T4"}  # board tier of each extra variant
VARIANT = {"random": "random wrong target", "family": "wrong target from the same family/section",
           "lookalike": "most similar wrong target", "block": "most similar wrong target among the mapping's neighbours"}


def score_links(src, tgt, mc: pl.DataFrame, Ss: dict, seed: int) -> dict[str, np.ndarray]:
    """Every verify method's wrong-link score for the links in mc (higher = more likely wrong).
    Shared by verify() and the look-alike study (eval/suite/lookalike.py)."""
    sidx = {c: i for i, c in enumerate(src["clause_id"].to_list())}
    tidx = {c: j for j, c in enumerate(tgt["clause_id"].to_list())}
    pairs = list(zip(mc["source_id"], mc["target_id"]))
    out: dict[str, np.ndarray] = {}
    for name, sim in (("lblkit_weak", "tfidf"), ("lblkit_weak[char]", Ss["tfidf_char"])):
        res = audit(src, tgt, mc.select("source_id", "target_id"), checks=("weak",), similarity=sim, seed=seed)
        lt = mc.select("source_id", "target_id").join(res.link_table, on=["source_id", "target_id"], how="left")
        out[name] = lt["weak_raw"].to_numpy()
        out[name + "+context"] = lt["weak_ctx"].to_numpy()
        if name == "lblkit_weak":
            out["context:colink"] = -np.nan_to_num(lt["colink"].to_numpy(), nan=0.0)
            out["context:ppr"] = -lt["ppr"].to_numpy()
            # tried and kept for the record: round-trip rank (two-corpus cycle check) and
            # natural-logic scope mismatch
            out["round_trip_rank"] = lt["rank_source"].to_numpy().astype(float)
            out["natlog_mismatch"] = (lt["missing_weight"] + lt["extra_weight"]).to_numpy()
    for s, S in Ss.items():
        out[f"1-sim:{s}"] = np.array([-S[sidx[p], tidx[q]] for p, q in pairs])
    out["random"] = np.random.default_rng(seed).random(len(pairs))
    return out


def verify(board, datasets: list[LinkData], seeds: int, sims=("tfidf_word", "tfidf_char", "bm25"), seed0: int = 0):
    for d in datasets:
        for tier_key, (surf, mode) in VERIFY_TIERS.items():
            tier = tier_key[:2]
            sparse = tier_key.endswith("s")
            variant = VARIANT[mode] + (" + paraphrased target" if tier_key == "T4p" else "") + \
                (" in a mapping thinned to half its links" if sparse else "")
            cases: dict[str, tuple[list, list]] = {}
            for seed in range(seed0, seed0 + seeds):
                rng = random.Random(seed * 17 + 1)
                src, tgt = surface(d, surf, seed)
                a, b = src["text"].to_list(), tgt["text"].to_list()
                Ss = {s: similarity(s, a, b) for s in sims}
                sidx = {c: i for i, c in enumerate(src["clause_id"].to_list())}
                gold = thin(d.gold, random.Random(seed + 99)) if sparse else d.gold
                mc = _rewire(gold, tgt, d.family, rng, mode, Ss["tfidf_word"], sidx)
                y = (~mc["correct"]).to_numpy()
                for m, sc in score_links(src, tgt, mc, Ss, seed).items():
                    c = cases.setdefault(m, ([], []))
                    c[0].extend(sc.tolist())
                    c[1].extend(y.tolist())
            for m, (sc, yy) in cases.items():
                board.add(COMPONENT_V, "flag wrong links", d.name, VERIFY_TIER_LABEL.get(tier_key, tier),
                          m, "auc", stats.auc_ci(sc, yy), chance=0.5, n=len(yy), variant=variant)


def verify_heldout_calibration(board, train: LinkData, test: LinkData, seeds: int):
    """T5: fit Venn-Abers on one corpus pair's labelled links, apply to another's."""
    for col, tag in (("weak_raw", ""), ("weak_ctx", " +context")):
        _heldout_calibration(board, train, test, seeds, col, tag)


def _heldout_calibration(board, train: LinkData, test: LinkData, seeds: int, col: str, tag: str):
    def scored(d, seed, mode="random"):
        rng = random.Random(seed * 17 + 1)
        mc = _rewire(d.gold, d.tgt, d.family, rng, mode)
        res = audit(d.src, d.tgt, mc.select("source_id", "target_id"), checks=("weak",), seed=seed)
        lt = res.link_table.join(mc, on=["source_id", "target_id"])
        return lt[col].to_numpy(), (~lt["correct"]).cast(pl.Int8).to_numpy()

    xt, yt = zip(*[scored(test, s + 1000) for s in range(seeds)])
    xt, yt = np.concatenate(xt), np.concatenate(yt)
    rows = []
    xs, ys = zip(*[scored(train, s) for s in range(seeds)])
    va = VennAbers().fit(np.concatenate(xs), np.concatenate(ys))
    rows.append((f"venn_abers(fit on {train.name})", va.predict(xt)[0], f"calibrated on {train.name}, scored on {test.name}"))
    xi, yi = zip(*[scored(test, s + 2000) for s in range(seeds)])
    va_in = VennAbers().fit(np.concatenate(xi), np.concatenate(yi))
    rows.append((f"venn_abers(fit on {test.name})", va_in.predict(xt)[0], f"calibrated on other draws of {test.name} (in-domain contrast)"))
    rows.append(("raw weak score", xt, "no calibration"))
    rng = np.random.default_rng(0)
    for name, prob, variant in rows:
        e = expected_calibration_error(prob, yt)
        boots = []
        for _ in range(stats.N_BOOT):
            i = rng.integers(0, len(yt), len(yt))
            boots.append(expected_calibration_error(prob[i], yt[i]))
        board.add(COMPONENT_V, "calibrated wrong-link probability", test.name, "T5", name + tag, "ece",
                  (e, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))), n=len(yt), variant=variant)


# ============================================================================= uncovered


def _uncovered_case(d: LinkData, tier: str, seed: int, n_hidden: int, n_gap: int, alpha=0.1):
    src, tgt_e, m_e, truth = uncovered_setup(d, tier, seed, n_hidden, n_gap)
    res = audit(src, tgt_e, m_e, checks=("uncovered",), alpha=alpha, seed=seed)
    unc = [f for f in res.findings if f.kind == "uncovered"]
    S = similarity("tfidf_word", src["text"].to_list(), tgt_e["text"].to_list())
    sidx = {c: i for i, c in enumerate(src["clause_id"].to_list())}
    y, s_conf, flag, s_max = [], [], [], []
    for f in unc:
        sid = f.source[0]
        y.append(len(truth.get(sid, set())) == 0)
        s_conf.append(1 - f.evidence["p"])
        flag.append(f.label == "likely_gap")
        s_max.append(-float(S[sidx[sid]].max()))
    return np.array(y, bool), np.array(s_conf), np.array(flag, bool), np.array(s_max)


def uncovered_setup(d: LinkData, tier: str, seed: int, n_hidden: int, n_gap: int):
    """One uncovered-source case: n_hidden sources lose their links (missing links: their targets
    are still there) and n_gap sources lose their targets too (real gaps). Returns the source corpus,
    the edited target corpus, the edited mapping and each source's surviving right targets.
    Shared with the optimal-transport eval (eval/suite/ot.py)."""
    rng = random.Random(seed)
    src, tgt = surface(d, "T2" if tier == "T2" else ("T1" if tier == "T1" else "T0"), seed)
    m = d.gold.select("source_id", "target_id")
    reqs = sorted(set(m["source_id"]))
    pick = rng.sample(reqs, n_hidden + n_gap)
    hidden, gaps = set(pick[:n_hidden]), set(pick[n_hidden:])
    removed = set(m.filter(pl.col("source_id").is_in(list(gaps)))["target_id"])
    tgt_e = tgt.filter(~pl.col("clause_id").is_in(list(removed)))
    if tier == "T4":
        # each deleted target comes back as a decoy that says something else: still a real gap,
        # but the source now has a near-identical neighbour in the target corpus
        dec = []
        for r in tgt.filter(pl.col("clause_id").is_in(list(removed))).iter_rows(named=True):
            for f in _FLIPS:
                nt = f(r["text"])
                if nt and nt != r["text"]:
                    dec.append({"clause_id": r["clause_id"] + "#decoy", "text": nt})
                    break
        if dec:
            tgt_e = pl.concat([tgt_e, pl.DataFrame(dec, schema=tgt_e.schema)])
    m_e = m.filter(~pl.col("source_id").is_in(list(hidden | gaps)) & ~pl.col("target_id").is_in(list(removed)))
    truth = {s: set(g["target_id"]) - removed for (s,), g in m.group_by("source_id")}
    return src, tgt_e, m_e, truth


def uncovered(board, datasets: list[LinkData], seeds: int):
    for d in datasets:
        nsrc = d.gold["source_id"].n_unique()
        n_h = max(3, min(15, nsrc // 6))
        for tier in ("T0", "T1", "T2", "T4"):
            Y, C, F, M = [], [], [], []
            for seed in range(seeds):
                y, c, f, mx = _uncovered_case(d, tier, seed, n_h, n_h)
                Y.append(y), C.append(c), F.append(f), M.append(mx)
            y, c, f, mx = map(np.concatenate, (Y, C, F, M))
            variant = "deleted targets replaced by meaning-flipped decoys" if tier == "T4" else ""
            board.add(COMPONENT_U, "gap vs missing link", d.name, tier, "lblkit_conformal", "auc", stats.auc_ci(c, y),
                      chance=0.5, n=len(y), variant=variant)
            board.add(COMPONENT_U, "gap vs missing link", d.name, tier, "1-max_sim:tfidf_word", "auc", stats.auc_ci(mx, y),
                      chance=0.5, n=len(y), variant=variant)
            # FDP of the 'likely gap' calls (alpha = 0.1), recall of real gaps
            board.add(COMPONENT_U, "likely-gap calls", d.name, tier, "lblkit_conformal", "fdp",
                      stats.ratio_ci((f & ~y).astype(float), f.astype(float)), n=int(f.sum()), variant=variant,
                      note="no likely-gap calls" if not f.any() else "")
            board.add(COMPONENT_U, "likely-gap calls", d.name, tier, "lblkit_conformal", "recall",
                      stats.ratio_ci((f & y).astype(float), y.astype(float)), chance=float(f.mean()) if len(f) else None,
                      n=int(y.sum()), variant=variant)
