"""One HTML page that explains an audit: which clues drive this mapping's scores, how each clue
bends the score, and a waterfall, the shared words and what-would-make-it-pass for each flagged
link. The page loads vega-embed from a CDN to draw the charts; everything else is in the file.

    from lblkit.explain import explain
    explain(res).report("audit-explained.html")
"""

from __future__ import annotations

import html
import json
from pathlib import Path

from .._optional import require

_CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;color:#1c150d;background:#fffaf0}
h1{font-size:1.5rem}h2{font-size:1.15rem;margin-top:2rem;border-bottom:1px solid #e4d6b8;padding-bottom:.3rem}
.link{border:1px solid #e4d6b8;border-radius:8px;padding:1rem;margin:1rem 0;background:#fff}
.muted{color:#7a6a52}.pill{display:inline-block;background:#f4e7cf;border-radius:10px;padding:0 .5rem;margin:0 .2rem .2rem 0;font-size:.85rem}
.miss{background:#f9d9d2}ul{margin:.3rem 0}code{background:#f4e7cf;padding:0 .2rem;border-radius:3px}
"""


def _embed(cid: str, chart) -> str:
    spec = json.dumps(chart.to_dict())
    return f"<div id='{cid}'></div><script>vegaEmbed('#{cid}', {spec}, {{actions:false}}).catch(()=>{{}});</script>"


def render(ex, top: int = 10) -> str:
    """The report as an HTML string."""
    require("altair", "charts", "explain reports")
    from .charts import importance_chart, shapes_chart, waterfall_chart

    e = html.escape
    t = ex.table
    gi = ex.global_importance()
    flagged = sorted(ex.flagged, key=lambda k: -float(t.filter((t["source_id"] == k[0]) & (t["target_id"] == k[1]))["score"][0]))
    head = [
        "<!doctype html><html><head><meta charset='utf-8'><title>lblkit: why these links were flagged</title>",
        "<script src='https://cdn.jsdelivr.net/npm/vega@5'></script><script src='https://cdn.jsdelivr.net/npm/vega-lite@5'></script>",
        "<script src='https://cdn.jsdelivr.net/npm/vega-embed@6'></script>", f"<style>{_CSS}</style></head><body>",
        "<h1>Why these links were flagged</h1>",
        f"<p>{t.height} links, {len(ex.flagged)} flagged. Scores are on the <b>{e(ex.scale)}</b> scale; a typical link scores "
        f"{ex.typical:.2f} and the flag threshold is {ex.score_threshold:.2f}. Every score below is the typical score plus one "
        "push per clue, exactly.</p>",
    ]
    if ex.combiner is not None:
        ci = getattr(ex.combiner, "weights_ci", {})
        w = ", ".join(f"{e(k)} {v:.2f}" + (f" (90%: {ci[k][0]:.2f} to {ci[k][1]:.2f})" if k in ci else "")
                      for k, v in sorted(ex.combiner.weights.items(), key=lambda kv: -kv[1]) if v > 0)
        head.append(f"<p class='muted'>Weights learned on this pair from {ex.combiner.n_decoys} decoy links: {w}.</p>")
    body = ["<h2>Which clues move scores in this mapping</h2>", _embed("gi", importance_chart(gi)),
            "<h2>How each clue bends the score</h2><p class='muted'>Curves: the clue's push at the mapping's typical weight. "
            "Dots: this mapping's links.</p>", _embed("sh", shapes_chart(ex.shapes()))]
    body.append(f"<h2>Flagged links ({min(top, len(flagged))} of {len(flagged)}, highest score first)</h2>")
    for n, (s, tg) in enumerate(flagged[:top]):
        lo = ex.local(s, tg)
        tm = ex.terms(s, tg, top=6)
        cf = ex.counterfactual(s, tg)
        shared = "".join(f"<span class='pill'>{e(d['term'])} {d['share']:.0%}</span>" for d in tm["shared"]) or "<span class='muted'>none</span>"
        miss = "".join(f"<span class='pill miss'>{e(d['term'])}</span>" for d in tm["missing"][:8]) or "<span class='muted'>none</span>"
        opts = "".join(f"<li>{e(o['change'])}</li>" for o in cf["options"]) or f"<li class='muted'>{e(cf['note'] or 'no single clue')}</li>"
        body += [f"<div class='link'><b>{e(s)} → {e(tg)}</b><p>{e(lo['sentence'])}</p>", _embed(f"w{n}", waterfall_chart(lo)),
                 f"<p>Similarity {tm['sim']:.3f} rests on: {shared}</p><p>Source key terms the target never mentions: {miss}</p>",
                 f"<p>It would pass if, one clue at a time:</p><ul>{opts}</ul></div>"]
    body.append("<p class='muted'>Made by lblkit.explain. Explanations explain the score, not the truth: a large push says why "
                "lblkit scored a link high, not that the link is wrong.</p></body></html>")
    return "".join(head + body)


def write(ex, path, top: int = 10) -> Path:
    p = Path(path)
    p.write_text(render(ex, top), encoding="utf-8")
    return p
