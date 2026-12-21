"""lblkit.gaps.suggest: a word bridge learned from the mapping finds targets text similarity misses."""

import numpy as np
import polars as pl

from lblkit.gaps import suggest

# The toy pairs here link clause k to target k, a perfect reading order, so tests of the other
# channels switch reading order off (order_weight=0.0); it has its own tests below.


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
    sg = suggest(src, tgt, mp, k=10, order_weight=0.0)
    assert sg.weight > 0 and sg.cv[sg.weight] > sg.cv[0.0]
    top = sg.candidates.filter(pl.col("rank") <= 10)
    # every hidden source's suggestions are targets of its own theme
    for s in hidden:
        g = int(s[1:]) % 20
        got = top.filter(pl.col("source_id") == s)["target_id"].to_list()
        assert any(int(t[1:]) % 20 == g for t in got[:3])
    why = sg.why(hidden[0], top.filter(pl.col("source_id") == hidden[0])["target_id"][0])
    assert why and all(w["links"] >= 2 and w["source_word"].startswith("a") and w["target_word"].startswith("b") for w in why)
    tf = suggest(src, tgt, mp, k=10, weight=0.0, order_weight=0.0)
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
    sg = suggest(S, T, M, sources=hide, k=3, weight=0.0, order_weight=0.0)  # no bridge: only the neighbours can find it
    assert sg.neighbour_weight > 0
    top1 = sg.candidates.filter(pl.col("rank") == 1)
    assert (top1["target_id"] == top1["source_id"].str.replace(r"^s(\d+)_0$", "t$1")).mean() > 0.9
    assert sg.neighbours("s0_0", "t0")
    off = suggest(S, T, M, sources=hide, k=3, weight=0.0, neighbour_weight=0.0, order_weight=0.0)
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
def test_conformal_candidate_sets_cover_and_shrink():
    rng = np.random.default_rng(0)
    src, tgt = _two_vocabularies(rng, n=200)
    # targets of a theme are interchangeable here, so 'right' = any target of the source's theme
    mp = pl.DataFrame({"source_id": [f"s{k:02d}" for k in range(160)], "target_id": [f"t{k:02d}" for k in range(160)]})
    hidden = [f"s{k:02d}" for k in range(160, 200)]
    sg = suggest(src, tgt, mp, sources=hidden, set_alpha=0.1, seed=1)
    assert sg.set_calibration == 160 and sg.set_margin == sg.set_margin and set(sg.sets) == set(hidden)
    cov = [any(int(t[1:]) % 20 == int(s[1:]) % 20 for t in sg.sets[s]) for s in hidden]
    assert np.mean(cov) >= 0.85
    loose = suggest(src, tgt, mp, sources=hidden, set_alpha=0.3, seed=1)
    assert np.mean([len(v) for v in loose.sets.values()]) <= np.mean([len(v) for v in sg.sets.values()])
    # too few linked clauses: no sets, no margin
    few = suggest(src, tgt, mp.head(5), sources=hidden[:3])
    assert few.sets == {} and few.set_margin != few.set_margin


def test_set_rules_each_keep_the_promise_and_auto_picks_one():
    import pytest
    from lblkit.gaps.bridge import SET_RULES, _set_members

    rng = np.random.default_rng(0)
    src, tgt = _two_vocabularies(rng, n=200)
    mp = pl.DataFrame({"source_id": [f"s{k:02d}" for k in range(160)], "target_id": [f"t{k:02d}" for k in range(160)]})
    hidden = [f"s{k:02d}" for k in range(160, 200)]
    auto = suggest(src, tgt, mp, sources=hidden, seed=1)
    assert auto.set_rule in SET_RULES and set(auto.set_rule_sizes) == set(SET_RULES)
    assert auto.set_rule_sizes[auto.set_rule] == min(auto.set_rule_sizes.values())
    for rule in SET_RULES:
        sg = suggest(src, tgt, mp, sources=hidden, seed=1, set_rule=rule)
        assert sg.set_rule == rule and sg.set_rule_sizes == {}
        cov = [any(int(t[1:]) % 20 == int(s[1:]) % 20 for t in sg.sets[s]) for s in hidden]
        assert np.mean(cov) >= 0.85
        if rule == "rank":
            assert len({len(v) for v in sg.sets.values()}) == 1
    row = np.array([0.9, 0.5, 0.88, 0.1])
    assert list(_set_members("margin", row, 0.05)) == [0, 2]
    assert list(_set_members("rank", row, 1.0)) == [0, 2]
    with pytest.raises(ValueError):
        suggest(src, tgt, mp, sources=hidden, set_rule="widest")


def test_set_exact_holds_out_its_own_calibration_clauses():
    import pytest

    rng = np.random.default_rng(0)
    src, tgt = _two_vocabularies(rng, n=200)
    mp = pl.DataFrame({"source_id": [f"s{k:02d}" for k in range(160)], "target_id": [f"t{k:02d}" for k in range(160)]})
    hidden = [f"s{k:02d}" for k in range(160, 200)]
    sg = suggest(src, tgt, mp, sources=hidden, seed=1, set_exact=True)
    assert sg.weight > 0 and sg.set_exact and sg.set_calibration == 32  # a fifth of 160
    cov = [any(int(t[1:]) % 20 == int(s[1:]) % 20 for t in sg.sets[s]) for s in hidden]
    assert np.mean(cov) >= 0.85
    plain = suggest(src, tgt, mp, sources=hidden, seed=1, weight=0.0, neighbour_weight=0.0, set_rule="margin", order_weight=0.0)
    assert plain.set_exact and plain.set_calibration == 160  # nothing learned, rule fixed: exact already
    picked = suggest(src, tgt, mp, sources=hidden, seed=1, weight=0.0, neighbour_weight=0.0, order_weight=0.0)
    assert not picked.set_exact  # the rule was picked on the calibration clauses themselves
    small = suggest(src, tgt, mp.head(15), sources=hidden[:3], set_exact=True)
    assert not small.set_exact and small.set_rule == "margin"  # too few links to set any aside
    with pytest.raises(ValueError):
        suggest(src, tgt, mp, sources=hidden, set_alpha=1.0)


def test_explain_gap_names_the_candidate_set():
    from lblkit.explain import explain
    from lblkit.gaps import audit

    rng = np.random.default_rng(0)
    src, tgt = _two_vocabularies(rng, n=200)
    mp = pl.DataFrame({"source_id": [f"s{k:02d}" for k in range(160)], "target_id": [f"t{k:02d}" for k in range(160)]})
    res = audit(src, tgt, mp, checks=("uncovered",))
    with_set = [f for f in res.findings if f.kind == "uncovered" and "candidate_set" in f.evidence
                and f.label != "likely_gap"]
    assert with_set
    f = with_set[0]
    g = explain(res).gap(f.source[0])
    assert g["candidate_set"] == f.evidence["candidate_set"] and "If a link was forgotten" in g["verdict"]


def test_reading_order_finds_targets_between_linked_neighbours_but_not_inside_new_sections():
    from lblkit.gaps.bridge import _order_scores

    rng = np.random.default_rng(5)
    words = [f"w{i}" for i in range(300)]
    # 120 clauses mapped in order (clause k -> target k), wording only loosely shared
    src = pl.DataFrame({"clause_id": [f"s{k:03d}" for k in range(120)],
                        "text": [" ".join(rng.choice(words, 6)) for _ in range(120)]})
    tgt = pl.DataFrame({"clause_id": [f"t{k:03d}" for k in range(120)],
                        "text": [" ".join(rng.choice(words, 6)) for _ in range(120)]})
    scattered = [f"s{k:03d}" for k in range(3, 120, 7)]
    mp = pl.DataFrame({"source_id": [f"s{k:03d}" for k in range(120)], "target_id": [f"t{k:03d}" for k in range(120)]})
    sg = suggest(src, tgt, mp.filter(~pl.col("source_id").is_in(scattered)), sources=scattered, k=3, seed=0)
    assert sg.order_weight > 0
    top3 = sg.candidates.group_by("source_id").agg(pl.col("target_id"))
    hit = np.mean([("t" + s[1:]) in ts for s, ts in zip(top3["source_id"], top3["target_id"])])
    assert hit >= 0.9
    # inside a long unlinked stretch, reading order has almost no say
    Y = np.zeros((120, 120))
    for k in list(range(0, 40)) + list(range(80, 120)):
        Y[k, k] = 1
    _, trust = _order_scores([40, 60], Y)
    assert trust[0] == 1.0 and trust[1] < 0.06


def test_rehearsal_hides_stretches_like_the_clauses_asked_about():
    from lblkit.gaps.bridge import _run_folds, _runs

    assert _runs([3, 4, 5, 9, 11, 12]) == [3, 1, 2]
    ids = [f"s{k:03d}" for k in range(100)]
    pos = {x: k for k, x in enumerate(ids)}
    folds = _run_folds(ids, pos, [10], 5, np.random.default_rng(0))
    assert sorted(x for f in folds for x in f) == ids
    for f in folds:  # whole stretches of ten
        ks = sorted(pos[x] for x in f)
        assert len(ks) % 10 == 0 and all(k // 10 == ks[i - i % 10] // 10 for i, k in enumerate(ks))


def test_order_voters_and_folds_edge_cases():
    from lblkit.gaps.bridge import _order_scores, _run_folds, _runs

    Y = np.zeros((20, 20))
    for k in (2, 4, 6, 8, 12, 14, 16):
        Y[k, k] = 1
    O, trust = _order_scores([10], Y)
    # two voters each side (6, 8 and 12, 14), each predicting column 10
    assert int(np.argmax(O[0])) == 10 and trust[0] == 0.5
    assert _runs([3, 3, 4]) == [2]
    ids = [f"s{k:02d}" for k in range(25)]
    folds = _run_folds(ids, {x: k for k, x in enumerate(ids)}, [30], 5, np.random.default_rng(0))
    assert all(folds) and sorted(x for f in folds for x in f) == ids


def test_both_weights_zero_still_means_plain_tfidf():
    rng = np.random.default_rng(0)
    src, tgt = _two_vocabularies(rng, n=80)
    mp = pl.DataFrame({"source_id": [f"s{k:02d}" for k in range(60)], "target_id": [f"t{k:02d}" for k in range(60)]})
    sg = suggest(src, tgt, mp, k=3, weight=0.0, neighbour_weight=0.0)
    assert sg.order_weight == 0.0 and sg.cv_grid == {}
