"""lblkit.gaps.suggest: a word bridge learned from the mapping finds targets text similarity misses."""

import numpy as np
import polars as pl

from lblkit.gaps import suggest


def _two_vocabularies(rng, n=80):
    """Source and target describe the same n topics in disjoint vocabularies: topic k's source
    words are a{k}_*, its target words b{k}_*, plus shared filler. Tf-idf cannot match them."""
    filler = [f"f{i}" for i in range(30)]
    src, tgt = [], []
    for k in range(n):
        g = k % 20  # 20 themes; each theme has its own source and target words
        src.append({"clause_id": f"s{k:02d}", "text": " ".join([f"a{g}x", f"a{g}y", f"a{g}z"] + list(rng.choice(filler, 4)))})
        tgt.append({"clause_id": f"t{k:02d}", "text": " ".join([f"b{g}x", f"b{g}y", f"b{g}q"] + list(rng.choice(filler, 4)))})
    return pl.DataFrame(src), pl.DataFrame(tgt)


def test_bridge_finds_targets_across_vocabularies_and_explains_them():
    rng = np.random.default_rng(0)
    src, tgt = _two_vocabularies(rng)
    hidden = [f"s{k:02d}" for k in range(60, 80)]
    mp = pl.DataFrame({"source_id": [f"s{k:02d}" for k in range(60)], "target_id": [f"t{k:02d}" for k in range(60)]})
    sg = suggest(src, tgt, mp, k=10)
    assert sg.weight > 0 and sg.cv[sg.weight] > sg.cv[0.0]
    top = sg.candidates.filter(pl.col("rank") <= 10)
    # every hidden source's suggestions are targets of its own theme
    for s in hidden:
        g = int(s[1:]) % 20
        got = top.filter(pl.col("source_id") == s)["target_id"].to_list()
        assert any(int(t[1:]) % 20 == g for t in got[:3])
    why = sg.why(hidden[0], top.filter(pl.col("source_id") == hidden[0])["target_id"][0])
    assert why and all(w["links"] >= 2 and w["source_word"].startswith("a") and w["target_word"].startswith("b") for w in why)
    tf = suggest(src, tgt, mp, k=10, weight=0.0)
    hit = lambda c: np.mean([any(int(t[1:]) % 20 == int(s[1:]) % 20 for t in c.filter((pl.col("source_id") == s) & (pl.col("rank") <= 3))["target_id"]) for s in hidden])  # noqa: E731
    assert hit(sg.candidates) > hit(tf.candidates) + 0.3


def test_bridge_stays_out_when_words_already_match():
    rng = np.random.default_rng(1)
    words = [f"w{i}" for i in range(400)]
    src, tgt = [], []
    for k in range(60):
        core = list(rng.choice(words, 10, replace=False))
        src.append({"clause_id": f"s{k:02d}", "text": " ".join(core)})
        tgt.append({"clause_id": f"t{k:02d}", "text": " ".join(core[:8] + list(rng.choice(words, 3)))})
    mp = pl.DataFrame({"source_id": [f"s{k:02d}" for k in range(45)], "target_id": [f"t{k:02d}" for k in range(45)]})
    sg = suggest(pl.DataFrame(src), pl.DataFrame(tgt), mp, k=3)
    assert sg.weight == 0.0
    c = sg.candidates.filter(pl.col("rank") == 1)
    assert all(s[1:] == t[1:] for s, t in zip(c["source_id"], c["target_id"]))


def test_audit_suggests_bridged_targets_for_unlinked_clauses():
    from lblkit.gaps import audit

    rng = np.random.default_rng(2)
    src, tgt = _two_vocabularies(rng)
    mp = pl.DataFrame({"source_id": [f"s{k:02d}" for k in range(60)], "target_id": [f"t{k:02d}" for k in range(60)]})
    res = audit(src, tgt, mp, checks=("weak", "uncovered"))
    unc = [f for f in res.findings if f.kind == "uncovered"]
    assert unc and all(f.evidence["suggested"] for f in unc)
    f = unc[0]
    g = int(f.source[0][1:]) % 20
    assert int(f.evidence["suggested"][0]["target_id"][1:]) % 20 == g
    off = audit(src, tgt, mp, checks=("weak", "uncovered"), bridge=False)
    assert all(not x.evidence["suggested"] for x in off.findings if x.kind == "uncovered")


def test_neighbours_vote_for_their_targets_and_switch_off_without_families():
    from lblkit.gaps import suggest

    rng = np.random.default_rng(5)
    # families of 6 source clauses that share words and all link the family's target; the target
    # text shares no words with its sources, so without the bridge only the neighbours can find it
    src, tgt, links = [], [], []
    for g in range(12):
        fam = [f"fam{g}_{k}" for k in range(10)]
        tgt.append((f"t{g}", " ".join(f"ctl{g}_{k}" for k in range(8))))
        for i in range(6):
            src.append((f"s{g}_{i}", " ".join(rng.choice(fam, 8))))
            links.append((f"s{g}_{i}", f"t{g}"))
    S = pl.DataFrame(src, schema=["clause_id", "text"], orient="row")
    T = pl.DataFrame(tgt, schema=["clause_id", "text"], orient="row")
    hide = [f"s{g}_0" for g in range(12)]
    M = pl.DataFrame([lk for lk in links if lk[0] not in hide], schema=["source_id", "target_id"], orient="row")
    sg = suggest(S, T, M, sources=hide, k=3, weight=0.0)  # no bridge: only the neighbours can find it
    assert sg.neighbour_weight > 0
    top1 = sg.candidates.filter(pl.col("rank") == 1)
    assert (top1["target_id"] == top1["source_id"].str.replace(r"^s(\d+)_0$", "t$1")).mean() > 0.9
    assert sg.neighbours("s0_0", "t0")
    off = suggest(S, T, M, sources=hide, k=3, weight=0.0, neighbour_weight=0.0)
    assert off.neighbour_weight == 0.0 and "neighbours" in off.candidates.columns


def _reference_fit(s_terms, t_terms, links, topk=20, min_links=2):
    """The word-by-word loop Bridge.fit replaced; the NumPy version must match it exactly."""
    import math
    from collections import Counter, defaultdict

    n, cs, ct, cst = 0, Counter(), Counter(), Counter()
    for s, t in links:
        a, b = s_terms[s], t_terms[t]
        n += 1
        cs.update(a)
        ct.update(b)
        for x in a:
            for y in b:
                cst[(x, y)] += 1
    M = defaultdict(dict)
    for (x, y), c in cst.items():
        if c >= min_links:
            pmi = math.log((c * n) / (cs[x] * ct[y]))
            if pmi > 0:
                M[x][y] = (pmi * (1 - 1 / (1 + c)), c)
    return {x: dict(sorted(d.items(), key=lambda kv: -kv[1][0])[:topk]) for x, d in M.items()}


def test_bridge_fit_matches_the_word_by_word_loop():
    from lblkit.gaps.bridge import Bridge

    rng = np.random.default_rng(3)
    words = [f"w{k}" for k in range(40)]
    s_terms = {f"s{k}": set(rng.choice(words, rng.integers(0, 9), replace=False)) for k in range(120)}
    t_terms = {f"t{k}": set(rng.choice(words, rng.integers(1, 9), replace=False)) for k in range(30)}
    links = [(f"s{k}", f"t{rng.integers(30)}") for k in range(120)] + [(f"s{k}", f"t{k % 30}") for k in range(60)]
    for topk in (3, 20):
        ref = _reference_fit(s_terms, t_terms, links, topk=topk)
        got = Bridge(topk).fit(s_terms, t_terms, links).pairs
        assert set(got) == set(ref)
        for x in ref:
            assert list(got[x]) == list(ref[x])  # same pairs, same order (ties in first-met order)
            for y in ref[x]:
                assert got[x][y][1] == ref[x][y][1] and abs(got[x][y][0] - ref[x][y][0]) < 1e-12
    assert Bridge().fit(s_terms, t_terms, []).pairs == {}
