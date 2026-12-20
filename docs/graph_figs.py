"""Pictures for the 'Any corpus' page: hand-drawn SVG in the scout theme."""
from __future__ import annotations

from visuals import box, fig, ln, svg, tx

INK, AMBER, TEAL, GREEN, RED, BLUE, MUTED = "#1c150d", "#e8902e", "#1f9e8e", "#54b441", "#df5236", "#3a6ea5", "#9b8a6f"


def _node(x, y, label, cls="nb", w=58):
    return box(x - w / 2, y - 11, w, 22, cls, 4) + tx(x, y + 4, label, "sm", "middle")


def _edge(x1, y1, x2, y2, color, dash=False, width=1.8):
    d = ' stroke-dasharray="6 4"' if dash else ""
    return f'<path d="M{x1},{y1} L{x2},{y2}" style="fill:none;stroke:{color};stroke-width:{width}"{d}/>'


def _curve(x1, y1, x2, y2, color, dash=False, width=1.8, bend=-40):
    d = ' stroke-dasharray="3 3"' if dash else ""
    mx, my = (x1 + x2) / 2, min(y1, y2) + bend
    return f'<path d="M{x1},{y1} Q{mx},{my} {x2},{y2}" style="fill:none;stroke:{color};stroke-width:{width}"{d}/>'


def funnel_pic():
    b = tx(10, 18, "Many document types in, one graph out, every check unchanged.", "tl")
    fmts = [("US law (USLM XML)", "markup"), ("EU / other law (Akoma Ntoso)", "markup"),
            ("Equipment manual (S1000D)", "markup"), ("Product docs, SOPs (DITA)", "markup"),
            ("Markdown", "markup"), ("PDF, Word, HTML, text", "guessed")]
    for i, (name, how) in enumerate(fmts):
        y = 52 + i * 34
        b += box(10, y - 13, 210, 26, "nb", 4) + tx(20, y + 4, name, "sm")
        b += _edge(222, y, 300, 150, TEAL if how == "markup" else AMBER, dash=how != "markup", width=1.4)
    # the graph
    b += (f'<rect x="300" y="30" width="300" height="238" rx="10" '
          f'style="fill:none;stroke:{MUTED};stroke-width:1.2" stroke-dasharray="2 3"/>')
    b += tx(450, 44, "the corpus graph", "th", "middle")
    b += _node(450, 70, "document", "nb", 84)
    kids = [(380, 126, "§ 1"), (520, 126, "§ 2")]
    for x, y, lab in kids:
        b += _edge(450, 81, x, y - 11, INK) + _node(x, y, lab)
    leaves = [(340, 186, "(a)"), (410, 186, "(b)"), (490, 186, "(a)"), (560, 186, "(b)")]
    for (x, y, lab), par in zip(leaves, [380, 380, 520, 520]):
        b += _edge(par, 137, x, y - 11, INK) + _node(x, y, lab, "nb", 44)
    b += _curve(560, 175, 340, 175, BLUE, width=2.2, bend=-58)       # stated cross-reference
    b += _curve(490, 197, 410, 197, AMBER, dash=True, width=2.0, bend=60)   # guessed cross-reference
    b += box(395, 236, 110, 22, "nb", 11) + tx(450, 251, "term: operator", "sm", "middle")
    b += _edge(340, 197, 420, 236, GREEN, width=1.4) + _edge(560, 197, 480, 236, GREEN, dash=True, width=1.4)
    # legend
    lg = [(BLUE, False, "cross-reference the markup states"), (AMBER, True, "cross-reference guessed from the words"),
          (GREEN, False, "defines / uses a term"), (INK, False, "contains (the section tree)")]
    for i, (c, dash, lab) in enumerate(lg):
        y = 290 + i * 17
        b += _edge(300, y - 4, 330, y - 4, c, dash) + tx(338, y, lab, "sm")
    # the checks
    checks = ["wording similarity", "wrong-link scores", "calibration", "GW section-tree alignment",
              "sheaf consistency", "coverage holes", "redline, recovery"]
    b += tx(760, 44, "every lblkit check", "th", "middle")
    for i, c in enumerate(checks):
        y = 70 + i * 30
        b += box(670, y - 12, 180, 24, "nb", 4) + tx(680, y + 4, c, "sm")
    b += _edge(600, 150, 668, 150, INK, width=2.2) + _edge(660, 144, 668, 150, INK, width=2.2) + _edge(660, 156, 668, 150, INK, width=2.2)
    return fig(svg(870, 360, b, "documents of many types read into one graph"),
               "Each document becomes the same thing: text units in a section tree, cross-references, defined terms and a "
               "role per unit (requirement, definition, procedure, warning). Solid lines come from the document's own "
               "markup; dashed lines were guessed from the words. Checks that only read text see exactly the clauses they "
               "always saw; checks that use structure now get the real structure when the format has it.")


def guess_pic():
    b = tx(10, 18, "What a guess from numbering sees in a manual, against what the markup says.", "tl")
    b += tx(210, 44, "the markup (S1000D procedure)", "th", "middle") + _node(210, 70, "remove valve", "nb", 104)
    b += _edge(210, 81, 90, 115, INK) + _node(90, 126, "safety", "nb", 64)
    b += _edge(210, 81, 290, 115, INK) + _node(290, 126, "steps", "nb", 64)
    b += _edge(90, 137, 90, 170, INK) + _node(90, 182, "WARNING", "nb", 76)
    for i, lab in enumerate(["step 1", "step 2", "step 3"]):
        x = 200 + i * 80
        b += _edge(290, 137, x, 170, INK) + _node(x, 182, lab, "nb", 60)
    b += _edge(360, 193, 360, 214, INK) + _node(360, 226, "CAUTION", "nb", 72)
    b += tx(660, 44, "guessed from paragraph order (no numbers)", "th", "middle") + _node(660, 70, "document", "nb", 84)
    for i, lab in enumerate(["para 3", "para 6", "para 8", "para 11", "para 12"]):
        x = 500 + i * 80
        b += _edge(660, 81, x, 115, AMBER, dash=True) + _node(x, 126, lab, "nb", 64)
    b += tx(660, 182, "every paragraph is as far from every other:", "sm", "middle")
    b += tx(660, 198, "the caution is no closer to its step than to the warning", "sm", "middle")
    return fig(svg(860, 250, b, "a manual's section tree from markup and the flat list a guess finds"),
               "Plain-text input has only clause numbers to go on. That works for numbering like § 23.152(b)(1), and lblkit "
               "keeps doing exactly that. Manuals, product topics and policies are organised by headed sections, steps and "
               "warnings instead, so a guess finds a flat list. A reader takes the tree from the markup.")


FIGURES = {"graph-funnel": funnel_pic, "graph-guess": guess_pic}
