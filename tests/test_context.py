"""Mapping-context support (lblkit.gaps.context) and its use in the weak-link check."""

import random

import numpy as np
import polars as pl

from lblkit.gaps import audit
from lblkit.gaps.calibrate import auc
from lblkit.gaps.context import colink_support, context_weak, ppr_support, redundancy

# two element blocks: sources a1-a3 all link targets x1-x3, sources b1-b3 all link y1-y3
BLOCKS = [(s, t) for s in ("a1", "a2", "a3") for t in ("x1", "x2", "x3")] + \
         [(s, t) for s in ("b1", "b2", "b3") for t in ("y1", "y2", "y3")]


def _swap(pairs, old, new):
    return [new if p == old else p for p in pairs]


def test_colink_marks_the_out_of_block_link():
    pairs = _swap(BLOCKS, ("a1", "x3"), ("a1", "y1"))  # a1's x3 swapped for a target in the other block
    sup, why = colink_support(pairs, explain=True)
    k = pairs.index(("a1", "y1"))
    assert sup[k] == 0.0
    assert all(sup[i] > 0.4 for i in range(len(pairs)) if i != k)
    assert why[k]["siblings"] == 2 and why[k]["shared_with"] == []


def test_ppr_ranks_the_out_of_block_link_last():
    # three 4 x 4 blocks; a random walk needs blocks big enough to tell a block from noise
    blocks = [(f"{b}s{i}", f"{b}t{j}") for b in "abc" for i in range(4) for j in range(4)]
    pairs = _swap(blocks, ("as0", "at3"), ("as0", "bt0"))
    sup = ppr_support(pairs)
    k = pairs.index(("as0", "bt0"))
    assert sup[k] == sup.min() and sup[k] < 0.5
    assert all(sup[i] > 0.9 for i, p in enumerate(pairs) if p[0] == "as0" and i != k)


def test_one_to_one_mapping_is_left_to_the_text_score():
    pairs = [(f"s{i}", f"t{i}") for i in range(10)]
    assert redundancy(pairs) == 0.0
    w = np.linspace(0, 1, 10)
    sup, _ = colink_support(pairs)
    assert np.isnan(sup).all()
    assert np.allclose(context_weak(w, sup, redundancy(pairs)), w)


def test_context_beats_an_inverted_text_score():
    # the swapped link reads best (lowest weak score) but has no mapping support
    pairs = _swap(BLOCKS, ("a1", "x3"), ("a1", "y1"))
    k = pairs.index(("a1", "y1"))
    w = np.full(len(pairs), 0.5)
    w[k] = 0.05
    y = np.zeros(len(pairs), bool)
    y[k] = True
    assert auc(w, y) == 0.0
    sup, _ = colink_support(pairs)
    assert auc(context_weak(w, sup, redundancy(pairs)), y) == 1.0


def _toy_corpora():
    """Element-level mapping on made-up text: each block shares a topic; the swapped target
    repeats the wording of a source from the other block (a look-alike)."""
    topics = {"a": "initial margin collateral haircut", "b": "variation margin daily exchange settlement"}
    src, tgt, pairs = [], [], []
    for blk, words in topics.items():
        for i in range(1, 5):
            src.append({"clause_id": f"{blk}{i}", "text": f"Counterparties shall apply {words} rule {blk}{i} for uncleared contracts."})
            tgt.append({"clause_id": f"{blk.upper()}{i}", "text": f"A covered swap entity must apply {words} provision {i}."})
    for blk in topics:
        for i in range(1, 5):
            for j in range(1, 5):
                pairs.append((f"{blk}{i}", f"{blk.upper()}{j}"))
    # look-alike: target B4 now repeats source a1's own wording, and a1 is linked to it
    tgt[-1]["text"] = "Counterparties shall apply initial margin collateral haircut rule a1 for uncleared contracts."
    pairs = [p for p in pairs if p != ("a1", "A4")] + [("a1", "B4")]
    m = pl.DataFrame({"source_id": [p[0] for p in pairs], "target_id": [p[1] for p in pairs]})
    return pl.DataFrame(src), pl.DataFrame(tgt), m


def test_audit_link_table_and_reason():
    src, tgt, m = _toy_corpora()
    res = audit(src, tgt, m, checks=("weak",))
    lt = res.link_table
    for c in ("weak_raw", "weak_ctx", "weak_score", "colink", "ppr", "context_lambda"):
        assert c in lt.columns
    row = lt.filter((pl.col("source_id") == "a1") & (pl.col("target_id") == "B4")).row(0, named=True)
    assert row["weak_raw"] == lt["weak_raw"].min()  # text alone: the swap looks like the best link
    assert row["weak_ctx"] == lt["weak_ctx"].max()  # with context: the most suspicious one
    f = [f for f in res.findings if f.kind == "weak_link" and f.source == ["a1"] and f.target == ["B4"]]
    assert f and "also links here" in f[0].reason
    off = audit(src, tgt, m, checks=("weak",), context=False).link_table
    assert off["weak_score"].to_list() == off["weak_raw"].to_list()


def test_eval_thin_and_block_pool():
    from eval.suite import links as L

    gold = pl.DataFrame({"source_id": [p[0] for p in BLOCKS], "target_id": [p[1] for p in BLOCKS]})
    th = L.thin(gold, random.Random(0))
    assert set(th["source_id"]) == set(gold["source_id"]) and th.height < gold.height
    good = L._gold_sets(gold)
    by = {}
    for s, t in BLOCKS:
        by.setdefault(t, set()).add(s)
    assert L._block_pool("a1", "x1", good, by) == []  # its neighbours link nothing it lacks
    good["a2"].add("y1")
    by["y1"].add("a2")
    assert L._block_pool("a1", "x1", good, by) == ["y1"]


def test_lookalike_dev_split_is_fixed():
    from eval.suite import data as D
    from eval.suite.lookalike import dev_articles

    d = D.cftc_units()
    if d is None:
        return
    assert dev_articles(d) == dev_articles(d) and len(dev_articles(d)) == len(set(d.gold["source_id"])) // 2


def _ppr_one_walk_per_link(pairs, alpha=0.5, iters=30):
    """The original ppr_support: one walk per link on a copy of the graph without that link."""
    pairs = list(pairs)
    uniq = list(dict.fromkeys(pairs))
    sids = sorted({s for s, _ in uniq})
    tids = sorted({t for _, t in uniq})
    si = {c: i for i, c in enumerate(sids)}
    ti = {c: j for j, c in enumerate(tids)}
    A = np.zeros((len(sids), len(tids)))
    for s, t in uniq:
        A[si[s], ti[t]] = 1.0
    out = []
    for s, t in pairs:
        i, j = si[s], ti[t]
        B = A.copy()
        B[i, j] = 0.0
        ds, dt = B.sum(1, keepdims=True), B.sum(0, keepdims=True)
        Ps = np.divide(B, ds, out=np.zeros_like(B), where=ds > 0)
        Pt = np.divide(B, dt, out=np.zeros_like(B), where=dt > 0).T
        e = np.zeros(len(sids))
        e[i] = 1.0
        xs, acc = e.copy(), np.zeros(len(tids))
        for _ in range(iters):
            xt = xs @ Ps
            acc += xt
            xs = (1 - alpha) * (xt @ Pt) + alpha * e
        others = np.flatnonzero(B[i] == 0)
        others = others[others != j]
        if others.size == 0 or acc.sum() == 0:
            out.append(0.5)
            continue
        o = acc[others]
        out.append(float(np.mean(acc[j] - o > 1e-12) + 0.5 * np.mean(np.abs(acc[j] - o) <= 1e-12)))
    return np.array(out)


def test_batched_ppr_matches_one_walk_per_link():
    rng = np.random.default_rng(11)
    for _ in range(4):
        S, T, L = int(rng.integers(5, 80)), int(rng.integers(5, 80)), int(rng.integers(10, 400))
        pairs = [(f"s{rng.integers(S)}", f"t{rng.integers(T)}") for _ in range(L)]
        ref = _ppr_one_walk_per_link(pairs)
        assert np.max(np.abs(ppr_support(pairs, batch=33) - ref)) < 1e-12
        w = list(range(0, L, 5))
        assert np.max(np.abs(ppr_support(pairs, which=w) - ref[w])) < 1e-12


def test_source_cohort_flags_a_clause_filed_under_the_wrong_category():
    from lblkit.gaps.context import source_cohort

    # sources 0-3 read alike (cohort A), 4-7 read alike (cohort B); source 3 is filed under B
    SS = np.full((8, 8), 0.05)
    SS[:4, :4] = SS[4:, 4:] = 0.8
    np.fill_diagonal(SS, 1.0)
    pairs = [(f"s{i}", "A") for i in range(3)] + [("s3", "B")] + [(f"s{i}", "B") for i in range(4, 8)] + [("s0", "C")]
    pos = {f"s{i}": i for i in range(8)}
    v = dict(zip(pairs, source_cohort(pairs, SS, pos)))
    assert v[("s3", "B")] > v[("s4", "B")]
    assert v[("s0", "C")] == 0.5  # C has no other source: no information
    only = source_cohort(pairs, SS, pos, which=[3])
    assert only[3] == v[("s3", "B")] and only[0] == 0.5
