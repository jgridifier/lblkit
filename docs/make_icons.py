"""Draw the lblkit mark and write the favicon, home-screen and manifest icons.

    python docs/make_icons.py      # writes docs/assets/icons/*; rerun after changing the mark

The mark follows the research-lab line-by-line icon (scout theme): clauses on the left linked
to clauses on the right. lblkit's version marks what it finds: one link flagged as wrong (red)
and one clause left without a partner (amber).
"""

from pathlib import Path

import vl_convert as vlc

OUT = Path(__file__).resolve().parent / "assets" / "icons"
INK, CREAM, PAPER, TEAL, AMBER, RED = "#1c150d", "#f2e8d5", "#fffdf7", "#1f9e8e", "#e8902e", "#df5236"


def mark() -> str:
    bars = ""
    for y in (-115, -15, 85):
        bars += f'<rect x="-148" y="{y}" width="92" height="30" fill="{INK}"/>'
    for y, fill in ((-129, INK), (-53, INK), (23, INK), (99, AMBER)):
        bars += f'<rect x="56" y="{y}" width="92" height="30" fill="{fill}"/>'
    links = (f'<polyline points="-56,-100 56,-114" fill="none" stroke="{INK}" stroke-width="20"/>'
             f'<polyline points="-56,0 56,38" fill="none" stroke="{INK}" stroke-width="20"/>'
             f'<polyline points="-56,100 56,-38" fill="none" stroke="{RED}" stroke-width="24"/>')
    card = (f'<rect x="64" y="64" width="432" height="432" fill="{TEAL}"/>'
            f'<rect x="36" y="36" width="392" height="392" fill="{PAPER}" stroke="{INK}" stroke-width="40"/>'
            f'<g transform="translate(242 242) scale(0.98)" stroke-linecap="round" stroke-linejoin="round">{bars}{links}</g>')
    return card


def svg(body: str) -> str:
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">{body}</svg>'


def framed(scale: float) -> str:
    return svg(f'<rect width="512" height="512" fill="{CREAM}"/>'
               f'<g transform="translate(256 256) scale({scale}) translate(-256 -256)">{mark()}</g>')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = {"favicon.svg": svg(mark()), "icon.svg": framed(0.86), "icon-maskable.svg": framed(0.7)}
    for name, text in files.items():
        (OUT / name).write_text(text)
    for name, src, px in (("favicon-32.png", "favicon.svg", 32), ("apple-touch-icon.png", "icon.svg", 180),
                          ("icon-192.png", "icon.svg", 192), ("icon-512.png", "icon.svg", 512),
                          ("icon-512-maskable.png", "icon-maskable.svg", 512)):
        (OUT / name).write_bytes(vlc.svg_to_png(files[src], scale=px / 512))
    print("wrote", ", ".join(sorted(p.name for p in OUT.iterdir())))


if __name__ == "__main__":
    main()
