"""lblkit.explain: exact additive explanations, term attribution, counterfactuals; order evidence."""

import numpy as np
import polars as pl
import pytest

from lblkit.explain import FEATURES, explain, fragility
from lblkit.gaps import audit
from lblkit.gaps.context import order_coherence, order_gap, with_order


def _corpus(rng, n=40, extra=30, shift=None):
    words = [f"w{i}" for i in range(500)]
    src, tgt = [], []
    for i in range(n):
        core = list(rng.choice(words, 12, replace=False))
        src.append({"clause_id": f"s{i:02d}", "text": " ".join(core)})
        tgt.append({"clause_id": f"t{i:02d}", "text": " ".join(core[:9] + list(rng.choice(words, 3)))})
    for j in range(n, n + extra):
        tgt.append({"clause_id": f"t{j:02d}", "text": " ".join(rng.choice(words, 12))})
    return pl.DataFrame(src), pl.DataFrame(tgt)


def _mapping(n, wrong, rng, n_t):
    rows = []
    for i in range(n):
        t = int(rng.integers(n, n_t)) if i in wrong else i
        rows.append({"source_id": f"s{i:02d}", "target_id": f"t{t:02d}"})
    return pl.DataFrame(rows)


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(3)
    src, tgt = _corpus(rng)
    wrong = {4, 11, 27}
    mp = _mapping(40, wrong, rng, tgt.height)
    res = audit(src, tgt, mp, checks=("weak",))
    return src, tgt, mp, wrong, res, explain(res)


def test_contributions_add_up_exactly(setup):
    *_, res, ex = setup
    t = ex.table
    total = sum(t[f"c_{f}"].to_numpy() for f in FEATURES)
    assert np.allclose(total, res.link_table["weak_score"].to_numpy(), atol=1e-12)
    assert np.allclose(t["score"].to_numpy(), res.link_table["weak_score"].to_numpy(), atol=1e-12)
    # local: typical + pushes = score (Shapley values against the average link)
    lo = ex.local("s04", t.filter(pl.col("source_id") == "s04")["target_id"][0])
    assert abs(lo["typical"] + sum(s["push"] for s in lo["steps"]) - lo["score"]) < 1e-9
    assert lo["sentence"].startswith("Scores")


def test_global_importance_and_shapes(setup):
    *_, ex = setup
    gi = ex.global_importance()
    assert set(gi["feature"]) == set(FEATURES) and (gi["importance"] >= 0).all()
    assert gi["importance"].to_list() == sorted(gi["importance"].to_list(), reverse=True)
    sh = ex.shapes()
    assert {"curve", "link"} <= set(sh["kind"])
    # every shape curve is monotone: more evidence of a problem never lowers the score
    for f in set(sh["feature"]):
        c = sh.filter((pl.col("feature") == f) & (pl.col("kind") == "curve")).sort("x")["contribution"].to_numpy()
        d = np.diff(c)
        assert (d >= -1e-12).all() or (d <= 1e-12).all()


def test_terms_exact_for_tfidf_and_missing_pushes(setup):
    src, tgt, mp, wrong, res, ex = setup
    tm = ex.terms("s00", "t00")
    assert tm["exact"]
    total = sum(d["contribution"] for d in ex.terms("s00", "t00", top=10_000)["shared"])
    assert abs(total - tm["sim"]) < 1e-5
    assert 0 < tm["fragility"]["top1"] <= tm["fragility"]["top3"] <= 1
    # a wrong link misses most of the source's key terms; pushes are positive
    s = "s04"
    t = mp.filter(pl.col("source_id") == s)["target_id"][0]
    tw = ex.terms(s, t)
    assert tw["missing"] and all(d["push"] > 0 for d in tw["missing"])


def test_term_attribution_is_faithful(setup):
    """Deletion test (ERASER 'comprehensiveness'): removing the top-attributed words lowers the
    similarity more than removing the same number of other shared words."""
    src, tgt, mp, wrong, res, ex = setup
    from lblkit.gaps.text import Vectorizer, _kernel_cosine

    texts_s, texts_t = src["text"].to_list(), tgt["text"].to_list()
    vec = Vectorizer().fit(texts_s + texts_t)
    drops_top, drops_low = [], []
    for i in range(0, 40, 3):
        if i in wrong:
            continue
        tm = ex.terms(f"s{i:02d}", f"t{i:02d}", top=10_000)
        uni = [d["term"] for d in tm["shared"] if not d["bigram"]]
        if len(uni) < 6:
            continue
        def sim_without(words):
            a = " ".join(w for w in texts_s[i].split() if w not in words)
            b = " ".join(w for w in texts_t[i].split() if w not in words)
            return float(_kernel_cosine(vec.transform([a]), vec.transform([b]))[0, 0])
        base = tm["sim"]
        drops_top.append(base - sim_without(set(uni[:3])))
        drops_low.append(base - sim_without(set(uni[-3:])))
    assert drops_top and np.mean(drops_top) > np.mean(drops_low)


def test_counterfactual_options_cross_the_threshold(setup):
    src, tgt, mp, wrong, res, ex = setup
    flagged = sorted(ex.flagged)
    assert flagged
    for s, t in flagged:
        cf = ex.counterfactual(s, t)
        assert cf["flagged"] and (cf["options"] or "No single evidence" in cf["note"] or "outlier" in cf["note"])
    # a link just over the threshold has at least one single-evidence way back under it
    near = ex.table.filter(pl.col("score") >= ex.threshold).sort("score").row(0, named=True)
    s, t = near["source_id"], near["target_id"]
    cf = ex.counterfactual(s, t)
    r = near
    for o in cf["options"]:
        if o["feature"] == "chance":
            new_chance = float(ex.ctx.chance(np.array([np.nextafter(o["value_needed"], 2.0)]))[0])
            assert o["value_needed"] >= o["value_now"]
            new = r["score"] - r["c_chance"] + r["k_chance"] * new_chance
            assert new < ex.threshold + 1e-6
    passing = ex.table.filter(pl.col("score") < 0.2).row(0, named=True)
    cfp = ex.counterfactual(passing["source_id"], passing["target_id"])
    assert not cfp["flagged"] and cfp["note"].startswith("Passes")


def test_charts(setup):
    pytest.importorskip("altair")
    *_, ex = setup
    s, t = next(iter(ex.flagged))
    assert ex.chart().to_dict()["mark"]["type"] == "bar"
    assert "layer" in ex.chart(s, t).to_dict()
    from lblkit.explain.charts import shapes_chart
    assert shapes_chart(ex.shapes()).to_dict()


def test_fragility():
    f = fragility(np.array([1.0, 1.0, 1.0, 1.0]))
    assert abs(f["effective_terms"] - 4) < 1e-9 and abs(f["top1"] - 0.25) < 1e-9
    assert fragility(np.array([5.0, 0.0]))["effective_terms"] == 1.0


def test_explain_needs_an_audit_result():
    with pytest.raises(TypeError):
        explain(object())


# ----------------------------------------------------------------------------- order evidence


def test_order_gap_flags_a_jump_in_an_ordered_mapping():
    pairs = [(f"s{i}", f"t{i}") for i in range(50)]
    pairs[20] = ("s20", "t45")
    sp = {f"s{i}": i for i in range(50)}
    tp = {f"t{i}": i for i in range(60)}
    g = order_gap(pairs, sp, tp)
    assert g[20] == g.max() and g[20] > 0.6
    assert order_coherence(g) > 0.9


def test_order_switches_itself_off_when_the_mapping_is_shuffled():
    rng = np.random.default_rng(0)
    perm = rng.permutation(400)
    pairs = [(f"s{i}", f"t{perm[i]}") for i in range(400)]
    g = order_gap(pairs, {f"s{i}": i for i in range(400)}, {f"t{i}": i for i in range(400)})
    mu = order_coherence(g)
    assert mu < 0.15
    w = rng.random(400)
    assert np.max(np.abs(with_order(w, g, 0.0) - w)) == 0.0


def test_audit_uses_order_and_reports_it():
    rng = np.random.default_rng(9)
    src, tgt = _corpus(rng, n=60, extra=40)
    mp = pl.DataFrame({"source_id": [f"s{i:02d}" for i in range(60)], "target_id": [f"t{i:02d}" for i in range(60)]})
    res = audit(src, tgt, mp, checks=("weak",))
    lt = res.link_table
    assert {"order_gap", "order_mu"} <= set(lt.columns) and lt["order_mu"][0] > 0.9
    off = audit(src, tgt, mp, checks=("weak",), context=False).link_table
    assert np.allclose(off["weak_score"].to_numpy(), off["weak_raw"].to_numpy())


def test_learned_combiner_explains_exactly():
    rng = np.random.default_rng(4)
    src, tgt = _corpus(rng, n=60, extra=40)
    mp = _mapping(60, {3, 17, 29, 44, 51}, rng, tgt.height)
    res = audit(src, tgt, mp, checks=("weak",), combine="learned")
    assert res.params["combine_used"] == "learned" and set(res.summary["combiner"]["weights"]) >= {"chance", "context", "order"}
    assert all(v >= 0 for v in res.summary["combiner"]["weights"].values())
    ci = res.summary["combiner"]["weights_90ci"]
    assert set(ci) == set(res.summary["combiner"]["weights"]) and all(0 <= a <= c for a, c in ci.values())
    w = explain(res).weights()
    w = w.filter(pl.col("feature") != "given")  # the learned model does not use the mapping's own scores
    assert w["lo"].null_count() == 0 and (w["lo"] <= w["hi"]).all()
    ex = explain(res)
    p = 1 / (1 + np.exp(-ex.table["score"].to_numpy()))
    assert np.allclose(p, res.link_table["weak_score"].to_numpy(), atol=1e-9)
    lo = ex.local("s03", mp.filter(pl.col("source_id") == "s03")["target_id"][0])
    assert lo["scale"] == "log-odds" and 0 <= lo["probability"] <= 1
    assert abs(lo["typical"] + sum(s["push"] for s in lo["steps"]) - lo["score"]) < 1e-9


def test_auto_picks_by_decoy_separation():
    rng = np.random.default_rng(5)
    src, tgt = _corpus(rng, n=60, extra=40)
    mp = _mapping(60, {3, 17, 29}, rng, tgt.height)
    res = audit(src, tgt, mp, checks=("weak",), combine="auto")
    ca = res.summary["combine_auto"]
    assert ca["chose"] in ("fixed", "learned") and set(ca["decoy_auc"]) == {"learned", "fixed"}
    assert res.params["combine_used"] == ca["chose"]


def test_gap_explanation_matches_the_uncovered_check():
    rng = np.random.default_rng(8)
    src, tgt = _corpus(rng, n=60, extra=40)
    # sources 50-59 get no link: half have a real counterpart (t50-t59 exist), so they are missing links
    mp = pl.DataFrame({"source_id": [f"s{i:02d}" for i in range(50)], "target_id": [f"t{i:02d}" for i in range(50)]})
    extra = pl.DataFrame({"clause_id": ["s99"], "text": ["zzq yyq xxq wwq vvq uuq"]})
    res = audit(pl.concat([src, extra]), tgt, mp, checks=("weak", "uncovered"))
    ex = explain(res)
    found = {f.source[0]: f for f in res.findings if f.kind == "uncovered"}
    g = ex.gap("s99")
    assert g["p"] == pytest.approx(found["s99"].evidence["p"], abs=1e-9)
    assert g["verdict"].startswith("Reads as a real gap") and g["to_flip"] > g["best_sim"]
    m = ex.gap("s55")
    assert m["verdict"].startswith("Reads as a missing link") and m["candidates"][0]["target_id"] == "t55"
    assert m["candidates"][0]["shared"]
    # the audit's own call after the multiple-testing step rides along
    assert g["label"] == found["s99"].label and g["q"] == pytest.approx(found["s99"].evidence["q"])
    assert ("likely gap" in g["verdict"]) == (g["label"] == "likely_gap") and "unlinked clauses at once" in g["verdict"]
    assert m["label"] == found["s55"].label


def test_report_writes_one_page(setup, tmp_path):
    pytest.importorskip("altair")
    *_, ex = setup
    p = ex.report(tmp_path / "x.html", top=3)
    txt = p.read_text()
    assert txt.startswith("<!doctype html>") and "vegaEmbed" in txt and "It would pass if" in txt


def test_weak_findings_carry_their_pushes(setup):
    *_, res, ex = setup
    weak = [f for f in res.findings if f.kind == "weak_link"]
    assert weak
    for f in weak:
        e = f.evidence
        lo = ex.local(f.source[0], f.target[0])
        assert abs(e["typical"] + sum(e["pushes"].values()) - lo["score"]) < 0.005 * 7 + 1e-9


def test_monotone_shapes_bend_never_go_down_and_explain_exactly():
    rng = np.random.default_rng(4)
    src, tgt = _corpus(rng, n=80, extra=40)
    mp = _mapping(80, {3, 17, 29, 44, 51, 66}, rng, tgt.height)
    res = audit(src, tgt, mp, checks=("weak",), combine="learned", shapes="monotone")
    cb = res.summary["combiner"]
    assert res.params["shapes"] == "monotone" and cb["shapes"] == "monotone"
    for e, pts in cb["curves"].items():  # every curve starts at 0 and never goes down
        ys = [y for _, y in pts]
        assert abs(ys[0]) < 1e-9 and all(b >= a - 1e-9 for a, b in zip(ys, ys[1:])), e
    ex = explain(res)
    p = 1 / (1 + np.exp(-ex.table["score"].to_numpy()))
    assert np.allclose(p, res.link_table["weak_score"].to_numpy(), atol=1e-9)
    lo = ex.local("s03", mp.filter(pl.col("source_id") == "s03")["target_id"][0])
    assert abs(lo["typical"] + sum(s["push"] for s in lo["steps"]) - lo["score"]) < 1e-9
    sh = ex.shapes().filter(pl.col("kind") == "curve")
    assert sh.height > 0
    for f, g in sh.group_by("feature"):  # plotted in the clue's own units; these two run the same way as the evidence
        if f[0] in ("missing", "order"):
            assert (np.diff(g.sort("x")["contribution"].to_numpy()) >= -1e-9).all(), f
    small = audit(src.head(30), tgt, mp.head(30), checks=("weak",), combine="learned", shapes="monotone")
    assert any("needs at least 60 links" in w for w in small.warnings)
    with pytest.raises(ValueError):
        audit(src, tgt, mp, checks=("weak",), combine="learned", shapes="wiggly")
