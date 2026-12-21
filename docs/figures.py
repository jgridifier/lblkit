"""Pictures for the big-picture and technique pages.

SVG diagrams use the helpers in visuals.py (scout theme classes). Charts are Altair specs. Figures
marked "live" run lblkit on examples/toy when the site is built, so they show what the code does
today, not what it did when the page was written.
"""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl

from visuals import box, fig, legend, ln, steps, svg, tx

ROOT = Path(__file__).resolve().parent.parent
INK, AMBER, TEAL, GREEN, RED, BLUE, MUTED = "#1c150d", "#e8902e", "#1f9e8e", "#54b441", "#df5236", "#3a6ea5", "#9b8a6f"


def multiline(x, y, lines, cls="sm", anchor="start", dy=14):
    return "".join(tx(x, y + i * dy, s, cls, anchor) for i, s in enumerate(lines))


# ----------------------------------------------------------------------------- the whole workflow


def pipeline():
    W, BW, BH = 780, 232, 112
    cols = [14, 274, 534]
    stages = [
        (1, "Split", ["two documents become clauses", "with stable ids, e.g.", "eu:Article 11(3), us:§ 23.152(b)"], "lblkit split", "cb"),
        (2, "Link", ["propose links from A to B:", "your agent, analysts, a vendor", "crosswalk, or lblkit's ranking"], "you (or lblkit retrieve)", "ca"),
        (3, "Audit", ["is each link right? what has no", "link? only part covered? which", "way does it lean? any conflict?"], "lblkit gaps", "cb"),
        (4, "Score", ["a probability with an interval", "per link; gaps listed with a", "false discovery rate"], "lblkit gaps + calibrator", "cb"),
        (5, "Review", ["people or the agent decide,", "riskiest finding first, with the", "reason and evidence attached"], "you", "ca"),
        (6, "Keep current", ["new version of either side:", "redline it, re-audit only the", "clauses that changed"], "lblkit redline", "cb"),
    ]
    pos = {1: (cols[0], 30), 2: (cols[1], 30), 3: (cols[2], 30), 4: (cols[2], 190), 5: (cols[1], 190), 6: (cols[0], 190)}
    b = ""
    for n, title, lines, who, cls in stages:
        x, y = pos[n]
        b += box(x, y, BW, BH, cls) + tx(x + 12, y + 22, f"{n}  {title}", "tl")
        b += multiline(x + 12, y + 44, lines)
        tw = 7 * len(who) + 14
        b += box(x + 12, y + BH - 26, tw, 18, "hl" if who.startswith("lblkit") else "nb", 9) + tx(x + 12 + tw / 2, y + BH - 13, who, "sm", "middle")
    # arrows: 1->2->3, 3->4 down, 4->5->6 left, 6 -> 3 loop
    b += ln(cols[0] + BW, 86, cols[1], 86, "ln", True) + ln(cols[1] + BW, 86, cols[2], 86, "ln", True)
    b += ln(cols[2] + BW / 2, 30 + BH, cols[2] + BW / 2, 190, "ln", True)
    b += ln(cols[2], 246, cols[1] + BW, 246, "ln", True) + ln(cols[1], 246, cols[0] + BW, 246, "ln", True)
    b += f'<path d="M{cols[0] + BW / 2},{190 + BH} v18 h{cols[2] + BW * 0.8 - cols[0] - BW / 2} V{30 + BH + 2}" class="lb" marker-end="url(#ah)"/>'
    b += tx(W / 2, 190 + BH + 34, "a new version starts the loop again at Audit, on the changed clauses only", "sm mut", "middle")
    return fig(svg(W, 350, b, "the six steps of a line-by-line comparison and where lblkit sits"),
               "The whole job in six steps. Teal steps are lblkit; blue steps are yours, done by an agent, analysts or both. "
               "lblkit does not replace the agent that proposes links. It checks the links, scores them and says why.") + legend(
        [("#d8efeb", "lblkit does this"), ("#dfe8f2", "your agent or analysts do this")])


def agent_vs_kit():
    b = tx(10, 18, "An agent alone", "tl") + tx(400, 18, "The same agent, checked by lblkit", "tl")
    left = [("Art. 11(8) → § 45.3(a)", "“linked, confidence 0.5”"), ("Art. 11(7) → § 23.157(a)", "“linked, confidence 0.6”"),
            ("Art. 11(9)", "“no link”")]
    right = [("Art. 11(8) → § 45.3(a)", "wrong link: no more alike than random pairs;", "§ 23.502(a) reads closer", "gap"),
             ("Art. 11(7) → § 23.157(a)", "conflict: source must not reuse margin,", "target may reuse it", "part"),
             ("Art. 11(9)", "uncovered; with Art. 11(8) forms a topic", "(portfolio …) nothing in the US text covers", "gap")]
    for i, (a, c) in enumerate(left):
        y = 32 + i * 58
        b += box(10, y, 350, 48, "nb") + tx(22, y + 20, a, "") + tx(22, y + 38, c, "sm mut")
    for i, (a, c1, c2, cls) in enumerate(right):
        y = 32 + i * 58
        b += box(400, y, 380, 48, cls) + tx(412, y + 16, a, "") + tx(412, y + 31, c1, "sm") + tx(412, y + 44, c2, "sm")
        b += ln(360, y + 24, 400, y + 24, "ln", True)
    return fig(svg(790, 210, b, "agent output with and without lblkit"),
               "Same three items from the toy example. Without a check, a confident-looking mapping hides one wrong link, one "
               "contradiction and one uncovered topic. lblkit turns each into a finding with a score, a reason and the evidence.")


# ----------------------------------------------------------------------------- the toy example, live

TOY_GIST = {
    "eu:Article 11(1)": "exchange initial margin", "eu:Article 11(2)": "variation margin daily",
    "eu:Article 11(3)": "IM threshold ≤ EUR 50m", "eu:Article 11(4)": "segregate collateral",
    "eu:Article 11(5)": "report to trade repository", "eu:Article 11(6)": "intragroup exemption",
    "eu:Article 11(7)": "must not reuse IM", "eu:Article 11(8)": "portfolio reconciliation",
    "eu:Article 11(9)": "portfolio compression",
    "us:§ 23.152(a)": "collect initial margin", "us:§ 23.152(b)": "IM threshold ≤ $50m",
    "us:§ 23.152(c)": "custodian, segregated", "us:§ 23.153(a)": "variation margin daily",
    "us:§ 23.502(a)": "portfolio reconciliation", "us:§ 23.157(a)": "custodian may reuse IM",
    "us:§ 45.3(a)": "report swap data",
}


def toy_inputs():
    from lblkit import load_corpus, load_mapping
    d = ROOT / "examples" / "toy"
    return load_corpus(d / "eu.md"), load_corpus(d / "us.md"), load_mapping(d / "mapping.csv")


def toy_result():
    from lblkit.gaps import audit
    d = ROOT / "examples" / "toy"
    return json.loads(audit(d / "eu.md", d / "us.md", d / "mapping.csv").to_json())


def short(cid: str) -> str:
    return cid.split(":", 1)[-1].replace("Article ", "Art. ")


def toy_map():
    src, tgt, mp = toy_inputs()
    res = toy_result()
    bad_link, conflict_link, uncovered = set(), set(), set()
    for f in res["findings"]:
        if f["kind"] == "weak_link":
            bad_link |= {(f["source"][0], f["target"][0])}
        elif f["kind"] == "conflict":
            conflict_link |= {(f["source"][0], f["target"][0])}
        elif f["kind"] == "uncovered":
            uncovered |= set(f["source"])
    sy = {c: 34 + i * 30 for i, c in enumerate(src["clause_id"])}
    ty = {c: 64 + i * 34 for i, c in enumerate(tgt["clause_id"])}
    b = tx(10, 18, "EU (source)", "tl") + tx(480, 18, "US (target)", "tl")
    for s, t in zip(mp["source_id"], mp["target_id"]):
        cls = "lgap" if (s, t) in bad_link else "lpart" if (s, t) in conflict_link else "lok"
        b += ln(250, sy[s] + 11, 480, ty[t] + 11, cls)
    for c, y in sy.items():
        cls = "gap" if c in uncovered else "ca"
        b += box(10, y, 240, 22, cls) + tx(18, y + 15, f"{short(c)}  {TOY_GIST.get(c, '')}", "sm")
    for c, y in ty.items():
        b += box(480, y, 250, 22, "cb") + tx(488, y + 15, f"{short(c)}  {TOY_GIST.get(c, '')}", "sm")
    return fig(svg(740, 310, b, "toy mapping coloured by the audit findings"),
               "The toy example as lblkit sees it, coloured by the findings of the audit run when this page was built. "
               "Green: link checks out. Red line: wrong link. Amber dashed: the two sides contradict each other. "
               "Red box: no credible link.") + legend(
        [("#dcf0d5", "link checks out"), ("#f9ddd5", "wrong link or uncovered"), ("#fbe5c8", "conflict")])


KIND_WORDS = {"weak_link": "wrong or weak link", "conflict": "conflict", "uncovered": "uncovered",
              "gap_pattern": "uncovered topic", "partial": "partly covered", "combination_gap": "combination gap",
              "direction": "direction"}


def toy_findings():
    res = toy_result()
    rows = ""
    for f in sorted(res["findings"], key=lambda f: -f["score"]):
        where = ", ".join(short(s) for s in f["source"])
        if f.get("target"):
            where += " → " + ", ".join(short(t) for t in f["target"])
        rows += (f"<tr><td>{KIND_WORDS.get(f['kind'], f['kind'])}</td><td>{where}</td><td>{f['score']:.2f}</td>"
                 f"<td>{f['reason']}</td></tr>")
    s = res["summary"]
    return (f'<div class="table-wrap"><table class="findings"><tr><th>finding</th><th>where</th><th>score</th><th>the reason lblkit gives</th></tr>{rows}</table></div>'
            f'<p class="meta">Live output of <code>lblkit gaps examples/toy/eu.md examples/toy/us.md examples/toy/mapping.csv</code>: '
            f'{s["source_clauses"]} EU clauses, {s["target_clauses"]} US clauses, {s["links"]} links, coverage {s["coverage"]:.0%}.</p>')


def toy_weak_bars():
    """Live: the three parts of the text-only weak score for every toy link."""
    from lblkit.gaps import audit
    d = ROOT / "examples" / "toy"
    res = json.loads(audit(d / "eu.md", d / "us.md", d / "mapping.csv", checks=("weak",), weak_threshold=0.0).to_json())
    from lblkit.gaps.core import WEAK_WEIGHTS
    import math
    rows = []
    for f in res["findings"]:
        if f["kind"] != "weak_link":
            continue
        e = f["evidence"]
        rank = min(1.0, math.log1p(e["rank_target"]) / math.log1p(50))
        link = f"{short(f['source'][0])} → {short(f['target'][0])}"
        for part, v in (("looks like a random pair", WEAK_WEIGHTS["chance"] * e["chance"]),
                        ("target ranks low among candidates", WEAK_WEIGHTS["rank"] * rank),
                        ("target misses key terms", WEAK_WEIGHTS["missing"] * e["missing_weight"])):
            rows.append({"link": link, "part": part, "contribution": v, "total": e["raw"]})
    if not rows:
        return ""
    dfr = pl.DataFrame(rows)
    order = dfr.group_by("link").agg(pl.col("total").first()).sort("total", descending=True)["link"].to_list()
    c = alt.Chart(dfr).mark_bar().encode(
        y=alt.Y("link:N", sort=order, title=None, axis=alt.Axis(labelLimit=240)),
        x=alt.X("sum(contribution):Q", title="weak-link score (0 = solid, 1 = no evidence at all)", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("part:N", scale=alt.Scale(range=[AMBER, BLUE, RED]), title=None),
        tooltip=["link", "part", alt.Tooltip("contribution:Q", format=".2f"), alt.Tooltip("total:Q", format=".2f")],
    ).properties(width="container", height=200, title="What makes up each toy link's weak score")
    return c


# ----------------------------------------------------------------------------- testing pictures


def harness():
    b = ""
    items = [("Known answer", ["official crosswalk links,", "labelled changes, or", "the agency's own labels"], "ok"),
             ("Break it on purpose", ["rewire 10% of links,", "hide some, paraphrase,", "plant look-alikes (tiers)"], "part"),
             ("Run the method", ["the lblkit default,", "simple baselines,", "and a random guess"], "cb"),
             ("Count what it caught", ["score with a 95% interval;", "passes only if the low end", "clears the gate"], "nb")]
    for i, (t, lines, cls) in enumerate(items):
        x = 10 + i * 196
        b += box(x, 26, 180, 96, cls) + tx(x + 10, 46, t, "tl") + multiline(x + 10, 68, lines)
        if i:
            b += ln(x - 16, 74, x, 74, "ln", True)
    return fig(svg(800, 136, b, "how every component is tested"),
               "Every component is tested the same way. Because we broke the answer ourselves, we know exactly what a "
               "perfect method would flag, so we can count hits and false alarms instead of judging by eye.")


TIER_STEPS = [("T0", "base", "today's documents as they are", "the yardstick"),
              ("T1", "surface noise", "OCR noise, wrapped lines, page headers", "should not matter"),
              ("T2", "wording", "“shall” → “must”, another rulebook's words", "should not matter"),
              ("T3", "structure", "clauses split, merged, moved, renumbered", "should not matter"),
              ("T4", "adversarial", "look-alike wrong links, meaning flips", "the hard cases"),
              ("T5", "held out", "a document never used to build the method", "does it travel?")]


def tiers():
    b = ""
    for i, (t, name, what, why) in enumerate(TIER_STEPS):
        x, y = 10 + i * 128, 150 - i * 22
        cls = "gap" if t == "T4" else "part" if t == "T5" else "nb" if t != "T0" else "ok"
        b += box(x, y, 120, 190 - y, cls) + tx(x + 8, y + 20, f"{t} {name}", "tl")
        words = what.split()
        lines, cur = [], ""
        for w in words:
            if len(cur) + len(w) > 16:
                lines.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        lines.append(cur)
        b += multiline(x + 8, y + 40, lines, "sm")
        b += tx(x + 8, 182, why, "sm mut")
    return fig(svg(790, 200, b, "the six tiers of the eval suite"),
               "Each tier changes one thing about the base case. T1 to T3 should not change the answer, so a good method "
               "scores the same. T4 is built to fool the method. T5 asks whether it works on text it has never seen.")


# ----------------------------------------------------------------------------- technique pictures


def lookalike():
    b = tx(10, 18, "Sources", "tl") + tx(470, 18, "Targets", "tl")
    S = {"s1": 50, "s2": 110, "s3": 170}
    T = {"t1": 40, "t2": 95, "t3": 150, "t9": 205}
    for k, y in S.items():
        b += box(10, y - 14, 150, 28, "hl" if k == "s1" else "ca") + tx(20, y + 4, {"s1": "s1 (the one we check)", "s2": "s2", "s3": "s3"}[k], "sm")
    for k, y in T.items():
        b += box(470, y - 14, 160, 28, "gap" if k == "t9" else "cb") + tx(480, y + 4, {"t9": "t9 reads most like s1"}.get(k, k), "sm")
    for s, t in (("s1", "t1"), ("s1", "t2"), ("s2", "t1"), ("s2", "t2"), ("s3", "t2"), ("s3", "t3")):
        b += ln(160, S[s], 470, T[t], "lok")
    b += ln(160, S["s1"], 470, T["t9"], "lgap")
    b += tx(300, 236, "s1's other targets (t1, t2) are linked together by s2 as well;", "sm", "middle")
    b += tx(300, 252, "nobody links t9 with them, so the s1 → t9 link is out of place", "sm", "middle")
    return fig(svg(650, 262, b, "a look-alike wrong link and the mapping context that exposes it"),
               "A look-alike wrong link points to a target that reads even more like the source than the right one. Text "
               "similarity rates it highly by construction. The rest of the mapping does not: the other sources that link "
               "s1's targets never link t9.")


def conformal_chart():
    rng = np.random.default_rng(3)
    cal = np.clip(rng.beta(7, 3, 40), 0, 1)
    d = pl.DataFrame({"best similarity": cal, "y": rng.uniform(-0.3, 0.3, 40), "who": ["clauses with a known match"] * 40})
    new = pl.DataFrame({"best similarity": [0.18, 0.62], "y": [0.0, 0.0], "who": ["new clause A", "new clause B"]})
    pa = float((np.sum(cal <= 0.18) + 1) / (len(cal) + 1))
    pb = float((np.sum(cal <= 0.62) + 1) / (len(cal) + 1))
    labels = pl.DataFrame({"best similarity": [0.18, 0.62], "y": [0.55, 0.55],
                           "t": [f"A: p = {pa:.2f}, nothing like it → likely real gap", f"B: p = {pb:.2f} → probably just a missing link"]})
    base = alt.Chart(d).mark_circle(size=60, opacity=.75, color=TEAL).encode(
        x=alt.X("best similarity:Q", scale=alt.Scale(domain=[0, 1]), title="similarity of the closest target clause"),
        y=alt.Y("y:Q", axis=None, scale=alt.Scale(domain=[-0.6, 0.8])))
    pts = alt.Chart(new).mark_point(size=260, shape="diamond", filled=True).encode(
        x="best similarity:Q", y="y:Q", color=alt.Color("who:N", scale=alt.Scale(range=[RED, AMBER]), title=None))
    txt = alt.Chart(labels).mark_text(align="left", dx=-10, fontSize=11, color=INK).encode(x="best similarity:Q", y="y:Q", text="t:N")
    return (base + pts + txt).properties(width="container", height=170, title="A conformal p-value: rank the new clause among known matches")


def bh_chart():
    rng = np.random.default_rng(11)
    p = np.sort(np.concatenate([rng.uniform(0, 0.02, 5), rng.uniform(0, 1, 15)]))
    m, a = len(p), 0.10
    k = np.arange(1, m + 1)
    below = p <= k * a / m
    kmax = int(np.max(np.where(below)[0])) + 1 if below.any() else 0
    d = pl.DataFrame({"rank": k, "p-value": p, "kept": ["flagged as a gap" if i < kmax else "not flagged" for i in range(m)]})
    line = pl.DataFrame({"rank": [0.0, float(m)], "p-value": [0.0, a]})
    c = (alt.Chart(line).mark_line(strokeDash=[5, 4], color=RED).encode(x="rank:Q", y="p-value:Q")
         + alt.Chart(d).mark_point(filled=True, size=70).encode(
             x=alt.X("rank:Q", title="clauses sorted by p-value"), y=alt.Y("p-value:Q", scale=alt.Scale(domain=[0, 0.5], clamp=True)),
             color=alt.Color("kept:N", scale=alt.Scale(domain=["flagged as a gap", "not flagged"], range=[RED, MUTED]), title=None),
             tooltip=["rank", alt.Tooltip("p-value:Q", format=".3f")]))
    return c.properties(width="container", height=200, title="Benjamini–Hochberg at a 10% false discovery rate")


def bh_adaptive_chart():
    """Plain and adaptive Benjamini-Hochberg lines over the same p-values: half the clauses are gaps."""
    rng = np.random.default_rng(3)
    n_cal, a = 66, 0.10
    p = np.sort(np.concatenate([(rng.integers(1, 7, 15)) / (n_cal + 1.0), rng.integers(1, n_cal + 2, 15) / (n_cal + 1.0)]))
    m = len(p)
    k = np.arange(1, m + 1)
    lam_k = round(0.5 * (n_cal + 1))
    lam = lam_k / (n_cal + 1.0)
    pi0 = min(1.0, (1 + (p > lam).sum()) / (m * (1 - lam)))

    def kept(level):
        below = p <= k * level / m
        return int(np.max(np.where(below)[0])) + 1 if below.any() else 0

    kb, ka = kept(a), kept(a / pi0)
    lab = ["flagged by both" if i < kb else ("flagged only by adaptive" if i < ka else "not flagged") for i in range(m)]
    d = pl.DataFrame({"rank": k, "p-value": p, "kept": lab})
    lines = pl.DataFrame({"rank": [0.0, float(m), 0.0, float(m)], "p-value": [0.0, a, 0.0, a / pi0],
                          "line": ["plain BH: k × 10% / m"] * 2 + [f"adaptive: k × 10% / (m × {pi0:.2f})"] * 2})
    c = (alt.Chart(lines).mark_line(strokeDash=[5, 4]).encode(
            x="rank:Q", y="p-value:Q",
            color=alt.Color("line:N", scale=alt.Scale(range=[RED, TEAL]), title=None, legend=alt.Legend(orient="top-left")))
         + alt.Chart(d).mark_point(filled=True, size=70).encode(
             x=alt.X("rank:Q", title="unlinked clauses sorted by p-value"),
             y=alt.Y("p-value:Q", scale=alt.Scale(domain=[0, 0.3], clamp=True)),
             fill=alt.Fill("kept:N", scale=alt.Scale(domain=["flagged by both", "flagged only by adaptive", "not flagged"],
                                                     range=[RED, TEAL, MUTED]), title=None),
             tooltip=["rank", alt.Tooltip("p-value:Q", format=".3f"), "kept"]))
    return c.properties(width="container", height=220,
                        title=f"Only {(p > lam).sum()} of {m} p-values are above {lam:.2f}, so about {pi0:.0%} of these clauses look like forgotten links, and the line can rise")


def auc_chart():
    rng = np.random.default_rng(5)
    right = rng.beta(2, 5, 300)
    wrong = rng.beta(5, 2.4, 60)
    d = pl.concat([pl.DataFrame({"score": right, "link": "right links"}), pl.DataFrame({"score": wrong, "link": "wrong links"})])
    auc = float(np.mean(wrong[:, None] > right[None, :]))
    return alt.Chart(d).transform_density("score", groupby=["link"], as_=["score", "density"], extent=[0, 1]).mark_area(opacity=.5).encode(
        x=alt.X("score:Q", title="weak-link score"), y=alt.Y("density:Q", axis=None),
        color=alt.Color("link:N", scale=alt.Scale(range=[TEAL, RED]), title=None)).properties(
        width="container", height=150, title=f"AUC {auc:.2f}: a random wrong link outscores a random right one {auc:.0%} of the time")


def redline_pic():
    b = tx(10, 18, "Old version", "tl") + tx(420, 18, "New version", "tl")
    b += box(10, 28, 380, 52, "nb") + multiline(20, 48, ["§ 900.3(b) A dealer shall deliver the", "margin statement within 30 days."], "sm")
    b += box(420, 28, 370, 52, "nb") + multiline(430, 48, ["§ 900.3(b) A dealer may deliver the", "margin statement within 45 days."], "sm")
    b += ln(390, 54, 420, 54, "ln", True)
    chips_ = [(10, "deontic shift: shall → may", "high", "gap"), (280, "number: 30 → 45 days", "high", "gap"),
              (520, "same address, so not moved", "info", "ok")]
    for x, t, sev, cls in chips_:
        b += box(x, 96, 250, 40, cls) + tx(x + 10, 113, t, "sm") + tx(x + 10, 128, f"severity {sev}", "sm mut")
    return fig(svg(800, 146, b, "a meaning-aware redline finding"),
               "A text diff shows two changed words. The redline names what they mean: the duty became optional and the "
               "deadline moved. Each change gets a kind, a severity and the two paragraphs it came from.")


def recovery_pic():
    b = tx(10, 18, "Plan v1", "tl") + tx(300, 18, "Plan v2", "tl") + tx(580, 18, "Requirement list", "tl")
    v1 = ["1 Governance", "2 Indicators", "3 Options", "4 Communication"]
    v2 = ["1 Governance", "2 Recovery indicators", "3 Communication", "4 Options (expanded)"]
    m = {0: 0, 1: 1, 2: 3, 3: 2}
    for i, s in enumerate(v1):
        b += box(10, 30 + i * 40, 200, 28, "ca") + tx(20, 48 + i * 40, s, "sm")
    for i, s in enumerate(v2):
        b += box(300, 30 + i * 40, 200, 28, "cb") + tx(310, 48 + i * 40, s, "sm")
    for a, c in m.items():
        b += ln(210, 44 + a * 40, 300, 44 + c * 40, "lpart" if a != c else "lok")
    reqs = [("indicator thresholds", "ok"), ("escalation process", "part"), ("feasibility of options", "ok"), ("testing / scenarios", "gap")]
    for i, (r, cls) in enumerate(reqs):
        b += box(580, 30 + i * 40, 200, 28, cls) + tx(590, 48 + i * 40, r, "sm")
    return fig(svg(790, 196, b, "plan comparison: section alignment and requirement coverage"),
               "Two plan versions lined up by content, so renamed and moved sections (dashed) are compared with their real "
               "counterpart. On the right, each requirement in the catalog gets covered, partly covered or missing, with the "
               "clause that is the evidence.")


def split_pic():
    b = tx(10, 18, "What the PDF gives you", "tl") + tx(400, 18, "What lblkit hands on", "tl")
    raw = ["Page 12   OFFICIAL JOURNAL   L 52/34", "(3) Counterparties may agree an ini-", "tial margin threshold not exceed-",
           "ing EUR 50 million at group level.", "(4) Collateral shall be segregated"]
    b += box(10, 28, 360, 100, "nb") + multiline(20, 46, raw, "sm", dy=17)
    rows = [("clause_id", "text"), ("eu:Article 11(3)", "Counterparties may agree an initial…"), ("eu:Article 11(4)", "Collateral shall be segregated…")]
    for i, (a, c) in enumerate(rows):
        cls = "dk" if i == 0 else "cb"
        b += box(400, 28 + i * 32, 150, 28, cls) + box(552, 28 + i * 32, 240, 28, cls)
        b += tx(408, 46 + i * 32, a, "sm") + tx(560, 46 + i * 32, c, "sm")
    b += ln(370, 78, 400, 78, "ln", True)
    return fig(svg(800, 140, b, "splitting a document into clauses with stable ids"),
               "Running headers dropped, hyphenated words joined, each clause given the address it has in the law. Every "
               "other tool keys its findings on these ids, so they have to survive a re-download or a reflowed PDF.")


def cycles_pic():
    b = ""
    N = {"A": (100, 60), "B": (330, 60), "C": (215, 170)}
    names = {"A": "EU rule", "B": "US rule", "C": "your policy"}
    for k, (x, y) in N.items():
        b += box(x - 60, y - 18, 120, 36, "ca" if k == "A" else "cb") + tx(x, y + 4, names[k], "", "middle")
    b += ln(160, 60, 270, 60, "lok", True) + tx(215, 50, "A → B", "sm", "middle")
    b += ln(330, 78, 250, 152, "lok", True) + tx(310, 125, "B → C", "sm")
    b += ln(100, 78, 180, 152, "lgap", True) + tx(40, 125, "A → C direct", "sm")
    b += tx(450, 70, "Compose A → B → C and compare", "sm") + tx(450, 86, "with the direct A → C links:", "sm")
    b += tx(450, 106, "• a direct link no path supports", "sm") + tx(450, 122, "• a path the direct map misses", "sm")
    b += tx(450, 142, "Round trip: A → B, then B → A", "sm") + tx(450, 158, "should come back home", "sm")
    return fig(svg(700, 200, b, "cycle consistency across three mappings"),
               "When you hold three mappings among three corpora, they should agree with each other. Disagreements point to a "
               "wrong or missing link without reading any text.")


def eval_flow_steps():
    return steps([
        (svg(220, 70, box(10, 10, 200, 50, "ok") + tx(110, 40, "the correct mapping", "", "middle"), "x"), "Start from links we know are right."),
        (svg(220, 70, box(10, 10, 200, 50, "part") + tx(110, 40, "rewire 10% of them", "", "middle"), "x"), "Break a known share on purpose."),
        (svg(220, 70, box(10, 10, 200, 50, "cb") + tx(110, 40, "score every link", "", "middle"), "x"), "Let the method score every link without telling it which."),
        (svg(220, 70, box(10, 10, 200, 50, "nb") + tx(110, 40, "AUC with interval", "", "middle"), "x"), "Check that broken links score worse than intact ones."),
    ])


FIGURES = {
    "pipeline": pipeline, "agent-vs-kit": agent_vs_kit, "toy-map": toy_map, "toy-findings": toy_findings,
    "harness": harness, "tiers": tiers, "lookalike": lookalike, "redline": redline_pic, "recovery": recovery_pic,
    "split": split_pic, "cycles": cycles_pic, "eval-steps": eval_flow_steps,
}
CHARTS = {"conformal": conformal_chart, "bh": bh_chart, "bh-adaptive": bh_adaptive_chart, "auc": auc_chart, "toy-weak": toy_weak_bars}

# kernel two-sample page (docs/twosample_figs.py)
from twosample_figs import CHARTS as _TS_CHARTS  # noqa: E402

CHARTS.update(_TS_CHARTS)
