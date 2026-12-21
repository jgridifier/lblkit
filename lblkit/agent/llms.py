"""llms.txt (https://llmstxt.org) for the docs site, built from the tool registry so it never
drifts from the code."""

from __future__ import annotations

from pathlib import Path

from .. import __version__
from .mcp import INSTRUCTIONS, guide_text
from .tools import TOOLS

PAGES = [
    ("For agents", "agents.html", "tools, the MCP server, the loop an agent runs, output sizes, errors"),
    ("Using lblkit inside an agent", "drop-in.html", "pair-at-a-time calls, quote lookup, reasons-only output"),
    ("Where it fits", "workflow.html", "the six-step workflow and a worked example"),
    ("Any corpus", "any-corpus.html", "readers, clause ids and the corpus graph"),
    ("Techniques", "techniques/index.html", "one page per method, with what is ours"),
    ("Scoreboard", "scoreboard.html", "how each method scores on the eval, per tier"),
]


def _first_sentence(text: str) -> str:
    import re

    head = re.split(r"(?<!e\.g)(?<!i\.e)\.\s", text, maxsplit=1)[0].rstrip(".")
    return head + "."


def llms_txt(site: str) -> str:
    lines = [
        "# lblkit",
        "",
        f"> Line-by-line comparison of regulation, policy and code (version {__version__}): audit a mapping "
        "between two corpora, find gaps, wrong links and conflicts, redline versions. Every tool returns JSON "
        "with plain-language reasons; an MCP server (`lblkit mcp`) and function-calling schemas "
        "(`lblkit tools --format anthropic|openai|mcp`) expose it to agents.",
        "",
        INSTRUCTIONS,
        "",
        "Install: `pip install \"lblkit @ git+https://github.com/jgridifier/lblkit\"`. Run as an MCP server: "
        "`{\"mcpServers\": {\"lblkit\": {\"command\": \"lblkit\", \"args\": [\"mcp\", \"--root\", \"DOCS_FOLDER\"]}}}`. "
        "Without MCP: `lblkit call TOOL '{json args}'`, or `from lblkit.agent import call`.",
        "",
        "## Docs",
        "",
    ]
    lines += [f"- [{t}]({site}/{href}): {d}" for t, href, d in PAGES]
    lines += ["", "## Tools", ""]
    lines += [f"- `{t.name}`: {_first_sentence(t.description)}" for t in TOOLS.values()]
    lines += ["", "## Optional", "", f"- [Full agent guide]({site}/llms-full.txt): every tool and finding kind in one file",
              "- [Source](https://github.com/jgridifier/lblkit)"]
    return "\n".join(lines) + "\n"


def llms_full_txt(site: str, content: Path | None = None) -> str:
    out = [llms_txt(site), "", guide_text()]
    if content is not None:
        for name in ("agents.md", "drop-in.md"):
            p = content / name
            if p.exists():
                out += ["", f"<!-- {name} -->", p.read_text(encoding="utf-8")]
    return "\n".join(out)


__all__ = ["llms_txt", "llms_full_txt"]
