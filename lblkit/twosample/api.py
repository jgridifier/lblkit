"""compare(): do two corpora cover the same ground, and where do they not?

    from lblkit.twosample import compare
    res = compare("eu.md", "us.md")
    res.summary["mmd"]          # one test with a stated level for "these cover the same ground"
    [f for f in res.findings if f.kind == "thin_region"]    # themes one side has and the other lacks

Also: remainder() (are the clauses a mapping left unmapped one coherent theme or scattered
noise?) and gap_ledger() (lblkit's conformal gap p-values, BH weighted by how concentrated each concept's misses are).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace

import numpy as np
import polars as pl

from ..schema import Finding, Result
from . import core as C

TOOL = "twosample"
KINDS = {
    "thin_region": "a group of clauses on one side whose neighbourhood the other side lacks (witness peak)",
    "thin_concept": "a shared concept (tag or cluster) that is thinner on one side, after BH across concepts",
    "test_location": "an ME-test location: a clause where the two sides differ most (informational)",
}


@dataclass(frozen=True)
class Options:
    """Every switch of the method. BASE is the textbook method; DEFAULT adds what the eval kept.

    two_sided   report witness peaks on both sides, each against its own permutation threshold
                (max-statistic over that side, so the family-wise error per side is alpha).
                Off: the textbook witness, top `max_peaks` points where side B is denser, no peak test.
    stratified  one test per shared concept (given tags, or clusters of the pooled clauses),
                using that concept's block of the Gram matrix, BH across concepts.
    blocked     permute labels only within concepts and test the sum of within-concept terms:
                "within the same concepts, do the two sides say different things?". Cheaper
                (touches only within-concept Gram blocks) but blind to a concept being thinner.
    me          also run the ME test (held-out half, J interpretable test locations).
    share_by    "clauses": a concept's share is its number of clauses over the side's total;
                "text": its characters over the side's characters (each clause's length clipped
                to the 10th-90th percentile), so splitting or merging clauses barely moves it (fix 1).
    step_down   flag concepts one at a time: flag the strongest, drop it from both sides,
                renormalise, retest the rest (fix 1). Stops one missing concept from making its
                neighbours look thinner.
    concept_stat
                "kernel": a concept's own block of the MMD (wording and amount); "share": the
                squared difference of its share on the two sides (amount only).
    embed       "tfidf", "lsa", "sentence-transformers[:model]" (needs `pip install "lblkit[embeddings]"`),
                or any callable texts -> array (n, d): see lblkit.twosample.encoders.
    peaks       "global": witness peaks tested against the whole corpus (per-side max statistic);
                "concepts": only inside flagged concepts, against that concept's own clauses, so a
                real hole can clear the bar; a concept gone outright is reported whole (fix 3).
    polarity    multiply the text kernel by a kernel on negation / prohibition / permission /
                obligation cues, so "shall" and "shall not" stop counting as the same clause (fix 4).
    align       None, "cca", "procrustes" or "shift": fit a style map on the mapped pairs passed
                to compare(mapping=...) and test in the aligned space (fix 2). Uses dense
                embeddings (LSA with `align_embed_dim` dimensions unless `embed` is a callable).
    """

    two_sided: bool = True
    stratified: bool = True
    blocked: bool = False
    me: bool = True
    J: int = 5
    permutations: int = 1000
    alpha: float = 0.05
    embed: str = "tfidf"
    dim: int = 64
    bandwidth: float | None = None  # None: median heuristic
    bandwidth_scale: float = 1.0
    n_concepts: int | None = None  # auto clusters when no tags are given; None: sqrt(N/2) in [4, 30]
    max_peaks: int = 10
    me_null: str = "perm"
    share_by: str = "clauses"
    step_down: bool = False
    concept_stat: str = "kernel"
    align: str | None = None
    align_dim: int = 32
    align_reg: float = 0.1
    align_embed_dim: int = 128
    peaks: str = "concepts"
    near_q: float | None = None  # e.g. 0.25: also report unflagged concepts with q at or below this, as info findings
    polarity: bool = False
    polarity_tau: float = 0.5


BASE = Options(two_sided=False, stratified=False, blocked=False, share_by="clauses", peaks="global")
DEFAULT = Options()


# ----------------------------------------------------------------------------- inputs


def _as_corpus(x, doc_id: str) -> pl.DataFrame:
    if isinstance(x, (list, tuple)) and (not x or isinstance(x[0], str)):
        return pl.DataFrame({"clause_id": [f"{doc_id}:{i}" for i in range(len(x))], "text": list(x)})
    if isinstance(x, pl.DataFrame) and {"clause_id", "text"} <= set(x.columns):
        return x
    from ..io import load_corpus

    # a path keeps the ids every other tool gives it (file-name prefix), so findings can be looked
    # up with lblkit split / gaps / the agent tools; compare() re-prefixes only if the two collide
    return load_corpus(x)


# ----------------------------------------------------------------------------- analysis


@dataclass
class Analysis:
    """Everything compare() computes, as arrays (the eval reads this; compare() wraps it)."""

    ids: list[str]  # pooled clause ids, A first
    is_b: np.ndarray
    Z: np.ndarray
    sigma: float
    mmd2: float
    p: float
    witness: np.ndarray  # leave-one-out witness at every clause, > 0: B denser there
    gap_score: np.ndarray  # per clause: how much its own side is denser there (-w on A, w on B)
    peak_p: np.ndarray  # per clause: max-statistic adjusted p within its side (nan if not two_sided)
    peaks: np.ndarray  # bool: reported as a peak
    strata: np.ndarray | None = None
    concepts: list[dict] = field(default_factory=list)
    blocked: dict | None = None
    me: C.METest | None = None
    seconds: dict = field(default_factory=dict)
    options: Options = DEFAULT


def embed(texts: list[str], o: Options = DEFAULT, seed: int = 0, dense: bool = False) -> np.ndarray:
    """Embed texts as the options say: a built-in kind, or the caller's encoder (any callable
    texts -> (n, d) array). dense=True swaps TF-IDF for LSA (style maps need dense vectors)."""
    enc = o.embed
    if isinstance(enc, str) and enc.split(":", 1)[0] in ("sentence-transformers", "sbert"):
        from lblkit.twosample.encoders import by_name

        enc = by_name(enc)
    if callable(enc):
        Z = np.asarray(enc(list(texts)), dtype=np.float64)
        if Z.ndim != 2 or Z.shape[0] != len(texts):
            raise ValueError(f"encoder returned shape {Z.shape}, expected ({len(texts)}, d)")
        return C._kernel_l2_normalize(Z)
    kind = "lsa" if dense and o.embed == "tfidf" else o.embed
    return C.embed_texts(texts, kind, o.align_embed_dim if dense else o.dim, seed)


def analyse(Za: np.ndarray, Zb: np.ndarray, ids_a: list[str], ids_b: list[str], options: Options = DEFAULT,
            strata_a=None, strata_b=None, seed: int = 0, texts: list[str] | None = None) -> Analysis:
    import time

    o = options
    Z = np.vstack([Za, Zb]).astype(np.float64)
    is_b = np.r_[np.zeros(len(Za), bool), np.ones(len(Zb), bool)]
    ids = list(ids_a) + list(ids_b)
    secs = {}
    t = time.perf_counter()
    sigma = (o.bandwidth or C.median_bandwidth(Z, seed=seed)) * o.bandwidth_scale
    K = C._kernel_gauss(Z, Z, sigma)
    if o.polarity:
        if texts is None:
            raise ValueError("polarity needs the clause texts (compare() passes them)")
        K = K * C.polarity_kernel(C.polarity_features(texts), o.polarity_tau)
    secs["gram"] = time.perf_counter() - t

    strata = None
    if strata_a is not None and strata_b is not None:
        strata = np.array([str(s) for s in list(strata_a) + list(strata_b)], dtype=object)
    elif o.stratified or o.blocked:
        strata = C.auto_strata(Z, o.n_concepts, seed).astype(object)

    pr = C.permutation_test(K, is_b, o.permutations, seed, strata=strata if o.stratified else None)
    secs["mmd"] = pr.seconds
    gap_score = np.where(is_b, pr.witness, -pr.witness)

    peak_p = np.full(len(ids), np.nan)
    if o.two_sided:
        na, nb = pr.peak_null_a, pr.peak_null_b
        sa = np.sort(na)
        sb = np.sort(nb)
        P = len(na)
        for i in range(len(ids)):
            null = sb if is_b[i] else sa
            peak_p[i] = (1 + (P - np.searchsorted(null, gap_score[i] - 1e-12, side="left"))) / (1 + P)
        peaks = peak_p <= o.alpha
    else:
        order = np.argsort(-pr.witness)
        peaks = np.zeros(len(ids), bool)
        top = [i for i in order[: o.max_peaks] if pr.witness[i] > 0]
        peaks[top] = True

    concepts = []
    if o.stratified and strata is not None:
        t = time.perf_counter()
        # share_by="text" needs the texts; without them (arrays only) shares fall back to clause counts
        ms = C.text_mass(texts) if (o.share_by == "text" and texts is not None) else None
        ct = C.concept_test(is_b, strata, o.permutations, seed + 5, K=K if o.concept_stat == "kernel" else None,
                            mass=ms, step_down=o.step_down, q=o.alpha)
        secs["concepts"] = time.perf_counter() - t
        from ..gaps.calibrate import benjamini_hochberg

        labs = [g for g in ct.labels if g in ct.p]
        qv = benjamini_hochberg(np.array([ct.p[g] for g in labs])) if labs else []
        order = {g: k for k, g in enumerate(ct.flagged)}
        for k, g in enumerate(labs):
            idx = np.flatnonzero(strata == g)
            na_, nb_ = int((~is_b[idx]).sum()), int(is_b[idx].sum())
            sa_, sb_ = ct.share_a[g], ct.share_b[g]
            concepts.append({"concept": str(g), "n_a": na_, "n_b": nb_, "share_a": sa_, "share_b": sb_,
                             "share_by": o.share_by, "thinner_on": "b" if sa_ > sb_ else "a", "p": ct.p[g],
                             "q": float(qv[k]), "flagged": g in order, "flag_order": order.get(g),
                             "stat": ct.stat[g]})

    if o.peaks == "concepts" and o.two_sided and concepts:
        fl = {c["concept"]: c["thinner_on"] for c in concepts if c["flagged"]}
        sk = np.array([str(x) for x in strata], dtype=object)
        cp = C.concept_peaks(K, is_b, sk, fl, o.permutations, seed + 23, o.alpha)
        peaks = np.zeros(len(ids), bool)
        peak_p = np.full(len(ids), np.nan)
        for v in cp.values():
            peaks[v["clauses"]] = True
            for j, pj in zip(v["clauses"], v["p"]):
                peak_p[j] = pj if pj is not None else np.nan

    blocked = None
    if o.blocked and strata is not None:
        br = C.permutation_test(K, is_b, o.permutations, seed + 1, blocks=strata)
        blocked = {"stat": br.stat, "p": br.p, "seconds": br.seconds}
        secs["blocked"] = br.seconds

    me = None
    if o.me:
        t = time.perf_counter()
        me = C.me_test(Za, Zb, o.J, seed, null=o.me_null)
        secs["me"] = time.perf_counter() - t
    return Analysis(ids, is_b, Z, sigma, pr.stat, pr.p, pr.witness, gap_score, peak_p, peaks, strata, concepts,
                    blocked, me, secs, o)


# ----------------------------------------------------------------------------- findings


def _side_vocabulary(texts: list[str], is_b: np.ndarray) -> dict:
    """Per word: the share of each side's clauses that use it. A word one side uses across the
    board and the other side almost never ("swap" vs "derivative") is drafting vocabulary; a
    concept made of such words may differ in style rather than in content."""
    from collections import Counter

    from ..gaps.text import terms, unigram_idf

    sets = [set(terms(t)) for t in texts]
    na, nb = max(1, int((~is_b).sum())), max(1, int(is_b.sum()))
    da, db = Counter(), Counter()
    for st, b in zip(sets, is_b):
        (db if b else da).update(st)
    return {"sets": sets, "share_a": {w: c / na for w, c in da.items()}, "share_b": {w: c / nb for w, c in db.items()},
            "idf": unigram_idf(texts)}


def _one_sided(w: str, vocab: dict, side: str, floor: float = 0.03, ratio: float = 8.0) -> bool:
    """`side` uses w in at least `floor` of its clauses, `ratio` times as often as the other side."""
    mine = vocab["share_" + side].get(w, 0.0)
    other = vocab["share_" + ("a" if side == "b" else "b")].get(w, 0.0)
    return mine >= floor and mine >= ratio * max(other, 1e-3)


def _shared_word_coverage(in_c: np.ndarray, thick_side: np.ndarray, vocab: dict) -> float:
    """Share of the concept's thicker-side clauses that have a match on the thinner side at least as
    close as a typical thicker-side clause does, comparing only words both sides use."""
    sets = vocab["sets"]
    shared = [w for w in set(vocab["share_a"]) & set(vocab["share_b"])
              if not _one_sided(w, vocab, "a") and not _one_sided(w, vocab, "b") and not w.isdigit()]
    if not shared:
        return 0.0
    col = {w: j for j, w in enumerate(shared)}
    idf = vocab["idf"]
    X = np.zeros((len(sets), len(shared)))
    for i, st in enumerate(sets):
        for w in st:
            j = col.get(w)
            if j is not None:
                X[i, j] = idf.get(w, 1.0)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    thick_idx, thin_idx = np.flatnonzero(thick_side), np.flatnonzero(~thick_side)
    if not thin_idx.size or not thick_idx.size:
        return 0.0
    best = (X[thick_idx] @ X[thin_idx].T).max(1)
    typical = float(np.median(best))
    mem = in_c[thick_idx]
    if not mem.any():
        return 0.0
    return float((best[mem] >= typical).mean())


def _describe_concept(in_c: np.ndarray, an: Analysis, texts: list[str], vocab: dict, thick: str) -> dict:
    """Words that set a concept apart (in it more than outside it, lift x idf), the ones only the
    thicker side uses inside it, how many of those are side-wide drafting words, and the clauses
    nearest the concept's centre on each side, so a reader can check the claim."""
    from collections import Counter

    from ..gaps.text import EXTRA_STOP, surface

    idf, sets = vocab["idf"], vocab["sets"]
    n_in, n_out = max(1, int(in_c.sum())), max(1, int((~in_c).sum()))
    cin, cout = Counter(), Counter()
    for st, inside in zip(sets, in_c):
        (cin if inside else cout).update(w for w in st if not w.isdigit() and w not in EXTRA_STOP)
    scored = []
    for w, k in cin.items():
        if k < 2 and n_in > 3:
            continue
        lift = (k / n_in) / ((cout.get(w, 0) + 1) / (n_out + 1))
        scored.append((lift * idf.get(w, 1.0) * (k / n_in), w))
    scored.sort(key=lambda x: (-x[0], x[1]))
    top = [w for _, w in scored[:8]]
    thick_side = an.is_b if thick == "b" else ~an.is_b
    thin_side = ~thick_side
    k_thick, k_thin = Counter(), Counter()
    for st, inside, tk in zip(sets, in_c, thick_side):
        if inside:
            (k_thick if tk else k_thin).update(st)
    n_thick, n_thin = max(1, int((in_c & thick_side).sum())), max(1, int((in_c & thin_side).sum()))
    thick_only = [w for w in top if k_thick[w] / n_thick >= 0.25 and k_thin[w] / n_thin <= 0.05]
    # drafting vocabulary: words one side uses and the other does not. Whether the concept is style
    # or content is then decided on the shared words alone: if the thinner side has clauses as close
    # to the concept's clauses as it has to the rest of the thicker side, the topic is there in other
    # words (style); if not, it is missing (content).
    style = [w for w in top[:5] if _one_sided(w, vocab, thick)]
    covered = _shared_word_coverage(in_c, thick_side, vocab)
    central: dict[str, list[str]] = {}
    for key, side_mask in (("a", ~an.is_b), ("b", an.is_b)):
        idx = np.flatnonzero(in_c & side_mask)
        if idx.size:
            centre = an.Z[np.flatnonzero(in_c)].mean(0)
            order = idx[np.argsort(-(an.Z[idx] @ centre))]
            central[key] = [an.ids[i] for i in order[:5]]
        else:
            central[key] = []
    return {"terms": [surface(w) for w in top[:6]], "thick_only_terms": [surface(w) for w in thick_only[:6]],
            "style_words": [surface(w) for w in style], "style_share": covered,
            "central": central["a"] + central["b"], "central_a": central["a"], "central_b": central["b"]}


def _themes(an: Analysis, texts: list[str]) -> list[dict]:
    """Group reported peaks into themes: same side, same concept (tag or cluster), or close in
    the kernel (k >= 0.5)."""
    from ..gaps.text import key_terms, unigram_idf

    idf = unigram_idf(texts)
    idx = np.flatnonzero(an.peaks)
    if idx.size == 0:
        return []
    Kp = C._kernel_gauss(an.Z[idx], an.Z[idx], an.sigma)
    parent = list(range(idx.size))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u in range(idx.size):
        for v in range(u + 1, idx.size):
            if an.is_b[idx[u]] != an.is_b[idx[v]]:
                continue
            same = an.strata is not None and an.strata[idx[u]] == an.strata[idx[v]]
            if same or Kp[u, v] >= 0.5:
                parent[find(u)] = find(v)
    groups: dict[int, list[int]] = {}
    for u in range(idx.size):
        groups.setdefault(find(u), []).append(int(idx[u]))
    out = []
    for members in groups.values():
        members.sort(key=lambda i: -an.gap_score[i])
        from collections import Counter

        cnt = Counter()
        for i in members:
            cnt.update(key_terms(texts[i], idf, k=6))
        out.append({"members": members, "side": "b" if an.is_b[members[0]] else "a",
                    "terms": [t for t, _ in cnt.most_common(5)],
                    "best": float(an.gap_score[members[0]]),
                    "p": float(np.nanmin(an.peak_p[members])) if np.isfinite(an.peak_p[members]).any() else None})
    out.sort(key=lambda g: (g["p"] if g["p"] is not None else 1.0, -g["best"]))
    return out


def _pairs(mapping, ids_a: list[str], ids_b: list[str]) -> list[tuple[int, int]]:
    from ..io import load_mapping, reconcile_ids

    mp = mapping if isinstance(mapping, pl.DataFrame) else load_mapping(mapping)
    mp = reconcile_ids(mp, ids_a, ids_b, strict=False)  # 'eu:Article 5' finds 'eu_paraphrase:Article 5'
    pa = {c: i for i, c in enumerate(ids_a)}
    pb = {c: j for j, c in enumerate(ids_b)}
    return [(pa[s_], pb[t_]) for s_, t_ in zip(mp["source_id"].to_list(), mp["target_id"].to_list())
            if s_ in pa and t_ in pb]


def compare(a, b, *, a_name: str = "A", b_name: str = "B", options: Options | None = None,
            strata_a=None, strata_b=None, embeddings=None, mapping=None, seed: int = 0, **overrides) -> Result:
    """Kernel two-sample comparison of two corpora (two rulebooks, the two sides of a mapping,
    mapped vs unmapped clauses, two versions of a document).

    a, b         paths, clause tables (clause_id, text) or lists of strings
    strata_a/_b  optional concept tags per clause (same vocabulary on both sides); without them,
                 shared concepts are clusters of the pooled clauses
    embeddings   optional (Za, Zb) arrays from any encoder; default is TF-IDF (word n-grams).
                 Or set embed=<callable> to have compare() call your encoder.
    mapping      optional mapping (source_id in a, target_id in b); with align="cca" (or
                 "procrustes", "shift") its pairs fit a style map and the test runs in the
                 aligned space, so drafting style stops reading as content
    options      Options(...) or keyword overrides, e.g. compare(a, b, two_sided=False)
    """
    o = replace(options or DEFAULT, **overrides)
    A, B = _as_corpus(a, "a"), _as_corpus(b, "b")
    if set(A["clause_id"].to_list()) & set(B["clause_id"].to_list()):  # e.g. two versions with one file name
        A = A.with_columns(("a:" + pl.col("clause_id").str.replace(r"^[^:]*:", "")).alias("clause_id"))
        B = B.with_columns(("b:" + pl.col("clause_id").str.replace(r"^[^:]*:", "")).alias("clause_id"))
    ta, tb = A["text"].to_list(), B["text"].to_list()
    ids_a, ids_b = A["clause_id"].to_list(), B["clause_id"].to_list()
    if embeddings is None:
        Zall = embed(ta + tb, o, seed, dense=bool(o.align))
        Za, Zb = Zall[: len(ta)], Zall[len(ta):]
    else:
        Za, Zb = (np.asarray(e, float) for e in embeddings)
    style = None
    if o.align:
        if mapping is None:
            raise ValueError("align needs mapping=... (the pairs the style map is fitted on)")
        style = C.fit_style_map(Za, Zb, _pairs(mapping, ids_a, ids_b), o.align, o.align_dim, o.align_reg)
        Za, Zb = style.transform(Za, Zb)
    an = analyse(Za, Zb, ids_a, ids_b, o, strata_a, strata_b, seed, texts=ta + tb)
    texts = ta + tb
    names = {"a": a_name, "b": b_name}
    other = {"a": b_name, "b": a_name}
    findings: list[Finding] = []
    for g in _themes(an, texts):
        side = g["side"]
        mem = [an.ids[i] for i in g["members"]]
        # nearest clauses on the other side, so a reviewer can check the claim
        oth = np.flatnonzero(an.is_b != (side == "b"))
        sims = an.Z[g["members"]] @ an.Z[oth].T
        near = [an.ids[oth[j]] for j in np.argsort(-sims.max(0))[:3]]
        p = g["p"]
        score = (1 - p) if p is not None else min(1.0, 0.5 + g["best"])
        why = (f"{len(mem)} clause(s) in {names[side]} about {', '.join(g['terms'][:4]) or 'this theme'} have few "
               f"close counterparts in {other[side]}; the nearest there are {', '.join(near[:2])}. Read a few on both "
               "sides before calling it a gap"
               + (f" (witness {g['best']:.3f}, adjusted p={p:.3f}, family-wise level {o.alpha} per side)."
                  if p is not None else " (no peak-level test in base mode; witness in evidence)."))
        findings.append(Finding(
            kind="thin_region", score=score, reason=why, method="mmd_witness",
            source=mem if side == "a" else [], target=mem if side == "b" else [],
            label=f"only_in_{side}", calibrated=False,
            evidence={"side": names[side], "terms": g["terms"], "witness": g["best"], "adjusted_p": p,
                      "nearest_on_other_side": near, "clauses": mem}))
    flagged = [c for c in an.concepts if c["flagged"]]
    # near misses: not significant after BH, but thin enough to read. An agent otherwise sees
    # "concepts_flagged: 0" and nothing to follow, even when one side has 0 of a 70-clause topic
    near = [c for c in an.concepts if not c["flagged"] and c["q"] <= o.near_q] if o.near_q else []
    near = sorted(near, key=lambda c: c["q"])[:5]
    vocab = _side_vocabulary(texts, an.is_b) if flagged or near else None
    linked_a: set[str] | None = None
    linked_b: set[str] | None = None
    if mapping is not None and flagged:
        pp = _pairs(mapping, ids_a, ids_b)
        linked_a, linked_b = {ids_a[i] for i, _ in pp}, {ids_b[j] for _, j in pp}
    for c in flagged + near:
        side = c["thinner_on"]
        thick = "a" if side == "b" else "b"
        # strata hold the concept labels as given (tags) or as cluster numbers; compare as text
        in_c = np.array([str(x) == str(c["concept"]) for x in an.strata], bool)
        desc = _describe_concept(in_c, an, texts, vocab, thick)
        topic = ", ".join(desc["terms"][:4]) or f"concept {c['concept']}"
        style_like = desc["style_share"] >= 0.5  # most of the topic has close matches in shared words
        reason = (f"The topic '{topic}' is {c['share_a']:.1%} of {a_name} and {c['share_b']:.1%} of {b_name} "
                  f"({c['n_a']} vs {c['n_b']} clauses): thinner in {names[side]} than in {names[thick]} "
                  f"(q={c['q']:.3f} after BH across {len(an.concepts)} concepts).")
        if not c["flagged"]:
            reason = ("Not significant, so not a finding on its own: " + reason[0].lower() + reason[1:-2]
                      + f", above the {o.alpha} level). "
                      + (f"With {min(len(ids_a), len(ids_b))} clauses on the smaller side the test has little power, "
                         "so read these clauses before ruling the topic in or out."
                         if min(len(ids_a), len(ids_b)) < 0.25 * max(len(ids_a), len(ids_b))
                         else "Read these clauses before ruling the topic in or out."))
        if desc["thick_only_terms"]:
            reason += f" Words here that {names[side]} hardly uses: {', '.join(desc['thick_only_terms'][:4])}."
        if style_like:
            reason += (f" Compared on the words both sides use, most of it has close matches in {names[side]}, "
                       "so this may be drafting style rather than missing content: read the clauses first.")
        linked_share = None
        if linked_a is not None and linked_b is not None:
            thick_ids = [an.ids[i] for i in np.flatnonzero(in_c & (an.is_b if thick == "b" else ~an.is_b))]
            hit = linked_b if thick == "b" else linked_a
            if thick_ids:
                linked_share = sum(x in hit for x in thick_ids) / len(thick_ids)
                reason += (f" The mapping links {sum(x in hit for x in thick_ids)} of its {len(thick_ids)} clauses "
                           f"in {names[thick]} to {names[side]}"
                           + (", so the content may be there in fewer or broader clauses." if linked_share >= 0.5
                              else "."))
        ev = {**c, "terms": desc["terms"], "thick_only_terms": desc["thick_only_terms"],
              "linked_in_mapping": None if linked_share is None else round(linked_share, 3),
              "style_words": desc["style_words"], "matched_in_shared_words": round(desc["style_share"], 3),
              "thinner_in": names[side], "thicker_in": names[thick], "central_clauses": desc["central"]}
        findings.append(Finding(
            kind="thin_concept", score=(1 - c["q"]) * (1.0 if c["flagged"] else 0.5), method="stratified_mmd+bh",
            label=f"thinner_in_{side}" if c["flagged"] else f"not_significant_thinner_in_{side}",
            severity=("medium" if style_like and c["q"] <= 0.2 else None) if c["flagged"] else "info",
            reason=reason,
            source=desc["central_a"] or [an.ids[i] for i in np.flatnonzero(in_c & ~an.is_b)][:20],
            target=desc["central_b"] or [an.ids[i] for i in np.flatnonzero(in_c & an.is_b)][:20],
            evidence=ev))
    if an.me is not None:
        for loc, d in zip(an.me.locations, an.me.diff):
            side = "b" if d > 0 else "a"
            findings.append(Finding(
                kind="test_location", score=min(1.0, abs(d) * 10), severity="info", method="me_test",
                reason=(f"{an.ids[loc]} is one of the spots where the two sides differ most: {names[side]} has "
                        f"more clauses like it. A place to start reading, not a finding by itself "
                        f"(ME-test location, feature difference {d:+.3f})."),
                source=[an.ids[loc]] if loc < len(ids_a) else [], target=[an.ids[loc]] if loc >= len(ids_a) else [],
                evidence={"denser_in": names[side], "diff": d}))
    warnings = []
    if style is not None and style.corr is not None and style.corr.size and style.corr[0] < 0.5:
        warnings.append(f"The mapped pairs barely line up (top canonical correlation {style.corr[0]:.2f}): the "
                        "two sides differ by more than word choice, and the style map removes little of it.")
    if style is not None:
        warnings.append(f"Aligned on {style.pairs} mapped pairs ({style.kind}). Mapped pairs that are also tested "
                        "pull the two sides together, so the global p-value is conservative; the concept test "
                        "and the witness on unmapped clauses are the outputs to read.")
    if an.p <= o.alpha and style is None:
        warnings.append("The two sides differ, but the test cannot tell content from drafting style: on the eval, "
                        "paraphrasing one half of a rulebook made it reject every time. Read the concepts and the "
                        "witness before concluding anything is missing.")
    if min(len(ids_a), len(ids_b)) < 20:
        warnings.append("Fewer than 20 clauses on one side: the test has little power; read the witness, not the p-value.")
    if an.concepts:
        small = [str(c["concept"]) for c in an.concepts if c["n_a"] + c["n_b"] < 10]
        if small:
            names = ", ".join(repr(x) for x in small[:5]) + (f" and {len(small) - 5} more" if len(small) > 5 else "")
            warnings.append(f"{len(small)} concept(s) have fewer than 10 clauses ({names}); their tests have little "
                            "power, so a topic missing from one side can go unflagged there. Read those concepts' "
                            "clauses, or search the other side's text for the topic.")
    res = Result(
        tool=TOOL, findings=findings,
        inputs={"a": {"name": a_name, "clauses": len(ids_a)}, "b": {"name": b_name, "clauses": len(ids_b)}},
        params={k: (v if not callable(v) else getattr(v, "__name__", "encoder")) for k, v in ((f.name, getattr(o, f.name)) for f in fields(o))}
        | {"seed": seed, "embeddings": "given" if embeddings is not None else
           (o.embed if not callable(o.embed) else "encoder")},
        summary={
            "mmd": {"mmd2": an.mmd2, "p": an.p, "reject": an.p <= o.alpha, "bandwidth": an.sigma,
                    "permutations": o.permutations},
            "me": None if an.me is None else {"stat": an.me.stat, "p": an.me.p, "J": an.me.J,
                                              "locations": [an.ids[i] for i in an.me.locations]},
            "blocked": an.blocked,
            "concepts_flagged": sum(c["flagged"] for c in an.concepts),
            "style_map": None if style is None else {"kind": style.kind, "pairs": style.pairs,
                                                     "canonical_corr": None if style.corr is None else
                                                     [round(float(x), 3) for x in style.corr[:5]]},
            "seconds": an.seconds,
        },
        warnings=warnings,
    )
    return res.finalize()


# ----------------------------------------------------------------------------- applications


def remainder(source, mapping, *, options: Options | None = None, seed: int = 0, **overrides) -> Result:
    """Are the clauses a mapping leaves unmapped a coherent theme, or scattered noise?

    Two-sample test of unmapped vs mapped source clauses. A rejection with a peak on the
    unmapped side says the leftovers share a theme the mapping skipped; no rejection says they
    look like a random sample of the mapped ones (missing links, not a missing topic)."""
    from ..io import load_mapping

    src = _as_corpus(source, "src")
    mp = mapping if isinstance(mapping, pl.DataFrame) else load_mapping(mapping)
    mapped = set(mp["source_id"].to_list())
    un = src.filter(~pl.col("clause_id").is_in(list(mapped)))
    ma = src.filter(pl.col("clause_id").is_in(list(mapped)))
    o = replace(options or DEFAULT, **overrides)
    res = compare(ma, un, a_name="mapped", b_name="unmapped", options=o, seed=seed)
    res.summary["question"] = "Do the unmapped clauses form a theme of their own?"
    return res


def gap_ledger(source, target, mapping, *, q: float = 0.1, weighted: bool | str = "concept", scale: float = 1.0,
               strata=None, options: Options | None = None, seed: int = 0) -> Result:
    """lblkit's uncovered-clause p-values (conformal, from gaps.audit) with weighted BH.

    weighted="concept"  (fix 5) weight each uncovered clause by how many of its concept's clauses
                        are uncovered: a block of misses in one concept reads as a gap, a lone miss
                        as a missing link. Concepts are `strata` (a tag per source clause, in source
                        order) or, without them, clusters of the source clauses.
    weighted="witness"  the scout card's idea: weight by the MMD witness of source vs target.
                        It failed its kill test on the eval (fewer real gaps than plain BH).
    weighted=False      plain BH, the same as audit().
    The eval page has the numbers for all three."""
    from ..gaps import audit

    o = replace(options or DEFAULT, two_sided=True, stratified=False, me=False)
    src, tgt = _as_corpus(source, "src"), _as_corpus(target, "tgt")
    res = audit(src, tgt, mapping, checks=("uncovered",), alpha=q, seed=seed)
    unc = [f for f in res.findings if f.kind == "uncovered"]
    ids = [f.source[0] for f in unc]
    p = np.array([f.evidence["p"] for f in unc])
    if weighted is True:
        weighted = "witness"
    if weighted == "witness" and ids:
        wts = C.witness_weights(witness_for(src, tgt, ids, o, seed), scale)
    elif weighted == "concept" and ids:
        sid = src["clause_id"].to_list()
        if strata is None:
            Zs = embed(src["text"].to_list(), o, seed)
            strata = C.auto_strata(Zs, o.n_concepts, seed)
        pos = {c: i for i, c in enumerate(sid)}
        unc_mask = np.zeros(len(sid), bool)
        unc_mask[[pos[c] for c in ids]] = True
        w_all = C.concentration_weights(np.asarray(list(strata), dtype=object), unc_mask, scale)
        order = {c: k for k, c in enumerate(c for c, u in zip(sid, unc_mask) if u)}
        wts = np.array([w_all[order[c]] for c in ids])
    else:
        wts = np.ones(len(ids))
    rej = C.weighted_bh(p, wts, q)
    out = []
    for f, pi, wi, r in zip(unc, p, wts, rej):
        out.append(Finding(kind="uncovered", score=0.9 if r else max(0.2, 1 - pi) * 0.6,
                           label="likely_gap" if r else "missing_link", source=f.source, target=f.target,
                           method=f"conformal+{weighted}_weighted_bh" if weighted else "conformal+bh",
                           reason=(f"{'Likely real gap' if r else 'Probably a missing link'}: conformal p={pi:.3f}, "
                                   f"witness weight {wi:.2f} (q={q})."),
                           evidence={"p": float(pi), "weight": float(wi)}))
    return Result(tool=TOOL, findings=out, params={"q": q, "weighted": weighted, "scale": scale},
                  summary={"likely_gaps": int(rej.sum()), "uncovered": len(ids)},
                  warnings=(["Witness-weighted BH lost recall against plain BH on the eval; compare with "
                             "weighted=False before relying on it."] if weighted == "witness" else [])).finalize()


def witness_for(src: pl.DataFrame, tgt: pl.DataFrame, ids: list[str], o: Options = DEFAULT, seed: int = 0) -> np.ndarray:
    """Source-side gap score (minus the leave-one-out witness) at the given source clauses."""
    ta, tb = src["text"].to_list(), tgt["text"].to_list()
    Z = embed(ta + tb, o, seed)
    an = analyse(Z[: len(ta)], Z[len(ta):], src["clause_id"].to_list(), tgt["clause_id"].to_list(),
                 replace(o, me=False, stratified=False, two_sided=False, permutations=1), seed=seed)
    pos = {c: i for i, c in enumerate(an.ids[: len(ta)])}
    return np.array([an.gap_score[pos[c]] for c in ids])
