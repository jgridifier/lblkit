import json
from pathlib import Path

import numpy as np
import polars as pl

from lblkit import validate
from lblkit.cli import main
from lblkit.gaps import audit
from lblkit.gaps.calibrate import VennAbers, auc, benjamini_hochberg, conformal_pvalues
from lblkit.gaps.cycles import round_trip, spectral_sync, triangle
from lblkit.gaps.lattice import combination_gap, jsm_hypotheses
from lblkit.gaps.natlog import PairView, compare

TOY = Path(__file__).parent.parent / "examples" / "toy"


def _kinds(res):
    return {f.kind for f in res.findings}


def test_toy_audit_finds_planted_issues():
    res = audit(TOY / "eu.md", TOY / "us.md", TOY / "mapping.csv")
    assert validate(json.loads(res.to_json())) == []
    by = {(f.kind, tuple(f.source)) for f in res.findings}
    assert ("conflict", ("eu:Article 11(7)",)) in by  # must not reuse vs may reuse
    assert ("weak_link", ("eu:Article 11(8)",)) in by  # reconciliation linked to reporting
    unc = {f.source[0] for f in res.findings if f.kind == "uncovered"}
    assert {"eu:Article 11(6)", "eu:Article 11(9)"} <= unc
    weak = next(f for f in res.findings if f.kind == "weak_link" and f.source == ["eu:Article 11(8)"])
    assert weak.evidence["better_candidate"]["target_id"] == "us:§ 23.502(a)"


def test_checks_switch_off():
    res = audit(TOY / "eu.md", TOY / "us.md", TOY / "mapping.csv", checks=["uncovered"])
    assert _kinds(res) <= {"uncovered"}


def test_custom_similarity_and_bad_ids():
    src = pl.DataFrame({"clause_id": ["a", "b"], "text": ["shall report trades", "shall post margin"]})
    tgt = pl.DataFrame({"clause_id": ["x", "y"], "text": ["must report swaps", "must collect margin"]})
    m = pl.DataFrame({"source": ["a", "zz"], "target": ["x", "y"]})
    res = audit(src, tgt, m, similarity=np.array([[0.9, 0.1], [0.1, 0.8]]))
    assert res.warnings and res.summary["links"] == 1
    unc = [f for f in res.findings if f.kind == "uncovered"]
    assert unc and unc[0].evidence["candidates"][0]["target_id"] == "y"


def test_cli_gaps(tmp_path):
    out = tmp_path / "r.json"
    links = tmp_path / "links.csv"
    rc = main(["gaps", str(TOY / "eu.md"), str(TOY / "us.md"), str(TOY / "mapping.csv"), "-o", str(out), "--links-out", str(links)])
    assert rc == 0 and validate(json.loads(out.read_text())) == []
    assert pl.read_csv(links).height == 7


def test_conformal_and_bh():
    p = conformal_pvalues([0.0, 0.5, 1.0], [0.1, 0.2, 0.3, 0.4], higher_is_stranger=False)
    assert p[0] == 1 / 5 and p[2] == 1.0
    q = benjamini_hochberg([0.01, 0.04, 0.03, 0.5])
    assert np.all(q >= [0.01, 0.04, 0.03, 0.5]) and q[0] <= q[1]


def test_venn_abers_calibrates():
    rng = np.random.default_rng(0)
    s = rng.uniform(size=600)
    y = (rng.uniform(size=600) < s).astype(int)  # true P(y=1|s) = s
    p, p0, p1 = VennAbers().fit(s[:400], y[:400]).predict(s[400:])
    assert np.all(p0 <= p1 + 1e-12)
    assert abs(p.mean() - y[400:].mean()) < 0.08
    assert auc(p, y[400:]) > 0.7


def test_fca_combination_gap():
    ctx = [frozenset({"margin", "daily"}), frozenset({"affiliate", "threshold"}), frozenset({"margin", "affiliate"})]
    cg = combination_gap(["margin", "affiliate", "daily"], ctx)
    assert cg is not None and cg["covered_fraction"] == 2 / 3
    assert combination_gap(["margin", "daily"], ctx) is None  # covered together
    assert combination_gap(["margin", "crypto"], ctx) is None  # crypto missing entirely: plain gap, not combination


def test_jsm_pattern_and_dead_end():
    pos = [frozenset({"crypto", "custody", "x"}), frozenset({"crypto", "custody", "y"}), frozenset({"crypto", "z"})]
    neg = [frozenset({"custody", "margin"}), frozenset({"crypto", "report"})]
    hyps = jsm_hypotheses(pos, neg)
    assert hyps[0]["attributes"] == ["crypto", "custody"] and len(hyps[0]["support"]) == 2
    assert ["crypto", "custody"] in hyps[0]["tests"]


def test_cycles():
    assert round_trip([("a", "x"), ("b", "y")], [("x", "a"), ("y", "c")]) == [{"source": "b", "target": "y", "reverse_targets": ["c"]}]
    tri = triangle([("a", "m1"), ("b", "m2")], [("m1", "c1"), ("m2", "c2")], [("a", "c1"), ("b", "c9")])
    assert [d["target"] for d in tri["unsupported"]] == []  # c9 has no incoming middle link: not informative
    assert {(d["source"], d["target"]) for d in tri["missing"]} == {("b", "c2")}


def test_spectral_sync_fixes_one_bad_map():
    rng = np.random.default_rng(1)
    n, m = 6, 4
    sig = [rng.permutation(n) for _ in range(m)]
    perms = {}
    for i in range(m):
        for j in range(i + 1, m):
            T = np.zeros((n, n))
            for a in range(n):
                T[np.where(sig[j] == sig[i][a])[0][0], a] = 1
            perms[(i, j)] = T
    good = perms[(0, 1)].copy()
    bad = good[:, [1, 0, 2, 3, 4, 5]]
    perms[(0, 1)] = bad
    synced, flags = spectral_sync(perms, m, n)
    assert np.array_equal(synced[(0, 1)], good)
    assert flags[(0, 1)].sum() == 2


def test_natlog_labels():
    idf = {}
    a = PairView.of("Counterparties shall exchange initial margin daily.", ["exchange", "initial", "margin", "daily"])
    b = PairView.of("Counterparties may exchange initial margin daily.", ["exchange", "initial", "margin", "daily"])
    assert compare(a, b, idf)["label"] == "narrower"  # must -> may
    c = PairView.of("Counterparties shall not exchange initial margin daily.", ["exchange", "initial", "margin", "daily"])
    assert compare(a, c, idf)["label"] == "conflict"
    d = PairView.of("Counterparties shall exchange initial margin daily if they exceed EUR 8 billion.", ["exchange", "initial", "margin", "daily"])
    assert compare(a, d, idf)["label"] == "narrower"  # extra condition
    e = PairView.of("Threshold of EUR 50 million.", ["threshold"])
    f = PairView.of("Threshold of EUR 25 million.", ["threshold"])
    assert compare(e, f, idf)["label"] == "conflict"


def test_storey_adaptive_bh_on_conformal_pvalues():
    import numpy as np
    from lblkit.gaps.calibrate import adaptive_bh, benjamini_hochberg, conformal_pvalues, storey_pi0

    rng = np.random.default_rng(0)
    n_cal = 99
    pi0, lam = storey_pi0(np.array([0.9, 0.95]), n_cal)
    assert lam * (n_cal + 1) == round(lam * (n_cal + 1)) and 0 < lam < 1 and pi0 == 1.0  # lam on the K/(n+1) grid
    # FDR stays under alpha over many draws, half the tests real outliers, and it calls more than BH
    fdp_a, n_a, n_b = [], 0, 0
    for _ in range(300):
        cal = rng.normal(size=n_cal)
        test = np.r_[rng.normal(size=20), rng.normal(-3.0, 1.0, size=20)]  # low = strange
        p = conformal_pvalues(test, cal, higher_is_stranger=False)
        q, pi0 = adaptive_bh(p, n_cal)
        call = q <= 0.1
        fdp_a.append(call[:20].sum() / max(1, call.sum()))
        n_a += call.sum()
        n_b += (benjamini_hochberg(p) <= 0.1).sum()
    assert np.mean(fdp_a) <= 0.1 + 0.02 and n_a > n_b
    assert np.all(adaptive_bh(np.array([]), 10)[0].shape == (0,))


def test_audit_gap_fdr_switch():
    import pytest
    src, tgt, m = TOY / "eu.md", TOY / "us.md", TOY / "mapping.csv"
    a = audit(src, tgt, m, checks=("uncovered",), gap_fdr="bh")
    b = audit(src, tgt, m, checks=("uncovered",))
    assert a.metrics.get("gap_null_share", 1.0) == 1.0 and b.params["gap_fdr"] == "adaptive"
    with pytest.raises(ValueError):
        audit(src, tgt, m, checks=("uncovered",), gap_fdr="storey")


def test_stub_targets_are_never_candidates_or_rivals():
    from lblkit.gaps.core import stub_targets

    ids = ["§1", "§1(a)", "§1(a)(1)", "§1(a)(2)", "§1(b)", "§1(b)(1)", "§1(b)(2)", "§2", "§2(e)"]
    texts = ["Margin requirements for uncleared swaps and the collection of collateral by dealers.",
             "(a) Initial margin.",
             "(1) A covered swap entity shall collect initial margin from each covered counterparty.",
             "(2) Initial margin shall be collected within one business day.",
             "(b) The covered swap entity has:",
             "(1) a written policy for collateral haircuts;",
             "(2) independent validation of the margin model.",
             "Eligible collateral includes cash, sovereign debt and gold held at a custodian.",
             "(e) other."]
    from lblkit.gaps.text import key_terms, unigram_idf
    idf = unigram_idf(texts)
    stub = stub_targets(ids, texts, [key_terms(t, idf, 6) for t in texts])
    assert stub.tolist() == [False, True, False, False, True, False, False, False, True]
    # a checklist of short titles with no sub-clauses has no stubs
    titles = ["Governing Law.", "Exclusivity.", "Expiration Date."]
    assert not stub_targets(["c1", "c2", "c3"], titles, [key_terms(t, unigram_idf(titles), 6) for t in titles]).any()
    src = pl.DataFrame({"clause_id": ["e1", "e2"],
                        "text": ["The covered swap entity has initial margin policies.",
                                 "Initial margin is collected from counterparties within one business day."]})
    tgt = pl.DataFrame({"clause_id": ids, "text": texts})
    res = audit(src, tgt, pl.DataFrame({"source_id": ["e2"], "target_id": ["§1(a)(2)"]}), checks=("uncovered",))
    for f in res.findings:
        assert all(c["target_id"] not in ("§1(a)", "§1(b)", "§2(e)") for c in f.evidence.get("candidates", []))


def test_short_clause_with_its_own_sentence_is_not_a_heading():
    from lblkit.gaps.core import stub_targets

    ids = ["IR-5", "IR-5.1", "Art 4", "Art 4(1)", "Art 5", "Art 5(1)"]
    texts = ["Incident Monitoring. Track and document incidents.", "Automated tracking of incidents.",
             "Margin requirements", "Collect initial margin daily.",
             "(b) Contents of the documentation. The margin documentation shall:", "(1) state the method."]
    keys = [["incident", "track"], ["automat", "incident"], ["margin"], ["margin", "daily"], ["document"], ["method"]]
    assert stub_targets(ids, texts, keys).tolist() == [False, False, True, False, True, False]


def test_stubs_never_named_even_when_few_real_targets_are_left():
    import json

    tgt = pl.DataFrame({"clause_id": ["§ 1", "§ 1(a)", "§ 2", "§ 2(a)"],
                        "text": ["Initial margin", "Collect initial margin from each counterparty daily.",
                                 "The covered entity must post initial margin:", "(a) in cash or eligible securities held at a segregated custodian."]})
    src = pl.DataFrame({"clause_id": ["e1", "e2", "e3"],
                        "text": ["Collect and post initial margin daily with each counterparty.",
                                 "Initial margin is collected from each counterparty daily.",
                                 "Initial margin posting to each counterparty, daily."]})
    m = pl.DataFrame({"source_id": ["e1", "e1", "e2"], "target_id": ["§ 1(a)", "§ 2(a)", "§ 2(a)"]})
    from lblkit.gaps.core import _Context
    ctx = _Context(src, tgt, m, "tfidf", 6, 0)
    stubs = {ctx.tid[j] for j in np.flatnonzero(ctx.t_stub)}
    assert stubs == {"§ 1", "§ 2"}
    res = audit(src, tgt, m, weak_threshold=0.0)
    linked = set(m["target_id"])
    for f in res.findings:
        offered = {c["target_id"] for c in f.evidence.get("candidates", [])}
        offered |= {c["target_id"] for c in f.evidence.get("suggested", [])}
        offered |= {c["target_id"] for c in [f.evidence.get("better_candidate")] if isinstance(c, dict)}
        assert not offered & stubs, (f.kind, offered & stubs)
        assert not (set(f.target) - linked) & stubs, (f.kind, f.target)  # a stub is named only as a link's own target
        for s_ in stubs:
            assert f"{s_} looks closer" not in f.reason
def test_gap_statistic_rehearsal_picks_neighbours_when_words_do_not_help():
    import numpy as np
    from lblkit.gaps.gapstat import neighbour_votes, rehearse

    rng = np.random.default_rng(1)
    n_s, n_t = 80, 16
    groups = np.repeat(np.arange(n_t // 2), n_s // (n_t // 2))  # 8 groups of 10 sources, 2 targets each
    SS = np.where(groups[:, None] == groups[None, :], 0.8, 0.05) + rng.uniform(0, 0.05, (n_s, n_s))
    S = rng.uniform(0.1, 0.3, (n_s, n_t))  # similarity says nothing
    own = {i: [int(groups[i])] for i in range(60)}  # one target per group; targets 8-15 unused
    unlinked = list(range(60, 80))
    gs = rehearse(S, SS, own, unlinked, seed=0)
    assert gs["statistic"] == "neighbours" and gs["rehearsal_auc"]["neighbours"] > gs["rehearsal_auc"]["similarity"]
    assert len(gs["cal"]) == 60 and len(gs["best"]) == 20
    V = neighbour_votes(SS, [0], np.eye(n_s, n_t))
    assert V.shape == (1, n_t)
    # with words that do separate, similarity stays
    S2 = S.copy()
    for i, js in own.items():
        S2[i, js] = 0.9
    assert rehearse(S2, SS, own, unlinked, seed=0)["statistic"] == "similarity"


def test_audit_reports_gap_statistic():
    import pytest
    res = audit(TOY / "eu.md", TOY / "us.md", TOY / "mapping.csv", checks=("uncovered",))
    assert res.metrics["gap_statistic"]["used"] in ("similarity", "neighbours")
    assert res.params["gap_statistic"] == "auto"
    with pytest.raises(ValueError):
        audit(TOY / "eu.md", TOY / "us.md", TOY / "mapping.csv", checks=("uncovered",), gap_statistic="votes")


def test_vote_statistic_names_the_voted_target_everywhere():
    import numpy as np
    from lblkit.explain import explain

    rng = np.random.default_rng(3)
    groups = [f"g{k}" for k in range(8)]
    src, tgt, m = [], [], []
    for k, g in enumerate(groups):  # each group: 10 source clauses in their own words, one target in other words
        tgt.append({"clause_id": f"T{k}", "text": f"control {k} requires zq{k} and yq{k} measures"})
        for j in range(10):
            sid = f"{g}s{j}"
            src.append({"clause_id": sid, "text": f"threat {g} uses wx{k} vx{k} technique variant {j} {rng.integers(1000)}"})
            if j < 8:
                m.append({"source_id": sid, "target_id": f"T{k}"})
    res = audit(pl.DataFrame(src), pl.DataFrame(tgt), pl.DataFrame(m), checks=("uncovered",))
    if res.metrics["gap_statistic"]["used"] != "neighbours":
        import pytest
        pytest.skip("toy pair did not pick votes")
    ex = explain(res)
    for f in res.findings:
        if f.kind == "uncovered" and f.label == "missing_link":
            assert f.target == [f.evidence["voted_target"]]
            g = ex.gap(f.source[0])
            assert g["p"] == f.evidence["p"] and "what the clauses that read most like it link to" in g["verdict"]


def test_rehearse_names_no_target_when_nothing_votes():
    import numpy as np
    from lblkit.gaps.gapstat import rehearse

    rng = np.random.default_rng(1)
    n_s, n_t = 80, 16
    groups = np.repeat(np.arange(n_t // 2), n_s // (n_t // 2))
    SS = np.where(groups[:, None] == groups[None, :], 0.8, 0.05) + rng.uniform(0, 0.05, (n_s, n_s))
    SS[79, :] = SS[:, 79] = 0.0  # a clause like no linked clause at all
    S = rng.uniform(0.1, 0.3, (n_s, n_t))
    own = {i: [int(groups[i])] for i in range(60)}
    gs = rehearse(S, SS, own, list(range(60, 80)))
    assert gs["statistic"] == "neighbours"
    assert gs["top"][-1] == -1 and gs["best"][-1] == 0.0 and (gs["top"][:-1] >= 0).all()
