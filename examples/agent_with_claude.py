"""Let Claude review a mapping with lblkit's tools (Anthropic Messages API, tool use).

    pip install lblkit anthropic
    ant auth login            # or set ANTHROPIC_API_KEY
    python examples/agent_with_claude.py examples/toy/eu.md examples/toy/us.md examples/toy/mapping.csv
    python examples/agent_with_claude.py --dry-run ...   # show the tools and the first call, no API call

The tools run here, on your machine: Claude only sees what each lblkit call returns (compact
JSON: findings, reasons, clause text). The loop is the plain Messages API tool loop; nothing in
lblkit depends on it. For an MCP client (Claude Code, Claude Desktop), use `lblkit mcp` instead.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, cast

from lblkit.agent import Workspace, call, tool_schemas
from lblkit.agent.mcp import INSTRUCTIONS, _prompt

MODEL = "claude-opus-5-5"
MAX_TURNS = 30


def run_tool(ws: Workspace, name: str, args: dict) -> tuple[str, bool]:
    """Run one lblkit tool; errors come back as lblkit.error/v1 documents, never as exceptions."""
    out = call(name, args, workspace=ws)
    return json.dumps(out, ensure_ascii=False), out.get("schema") == "lblkit.error/v1"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source")
    ap.add_argument("target")
    ap.add_argument("mapping")
    ap.add_argument("--root", default=".", help="folder the tools may read (default: here)")
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--dry-run", action="store_true", help="print the tools and the task, call nothing")
    a = ap.parse_args(argv)

    ws = Workspace(a.root, confine=True)
    tools = tool_schemas("anthropic")
    # the same workflow the MCP server offers as a prompt: audit, check each finding, then report
    task = _prompt("review_mapping", {"source": a.source, "target": a.target, "mapping": a.mapping})
    first = task["messages"][0]["content"]["text"]
    if a.dry_run:
        print(f"{len(tools)} tools: {', '.join(t['name'] for t in tools)}\n\n{first}")
        print("\nFirst call:", run_tool(ws, "audit_mapping", {"source": a.source, "target": a.target,
                                                             "mapping": a.mapping, "focus": "review",
                                                             "limit": 5})[0][:600], "...")
        return 0

    import anthropic

    client = anthropic.Anthropic()
    messages: list = [{"role": "user", "content": first}]
    for _ in range(MAX_TURNS):
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=INSTRUCTIONS,
            tools=cast(Any, tools),  # lblkit's JSON Schemas, as the Messages API takes them
            messages=messages,
            output_config=cast(Any, {"effort": a.effort}),
            # if a safety check declines the request, the API re-runs it on a fallback model
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            print("The request was declined:", response.stop_details, file=sys.stderr)
            return 1
        # keep every block, thinking included, so the next turn continues the same conversation
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason == "pause_turn":
            continue
        uses = [b for b in response.content if b.type == "tool_use"]
        if response.stop_reason == "max_tokens" and not uses:
            print("Stopped at max_tokens before finishing.", file=sys.stderr)
            return 1
        if not uses:
            print("\n".join(b.text for b in response.content if b.type == "text"))
            return 0
        results = []
        for b in uses:  # every result goes back in one user message
            text, is_error = run_tool(ws, b.name, b.input)
            print(f"  {b.name}({', '.join(k for k in b.input)}) -> {len(text):,} chars", file=sys.stderr)
            results.append({"type": "tool_result", "tool_use_id": b.id, "content": text, "is_error": is_error})
        messages.append({"role": "user", "content": results})
    print(f"Stopped after {MAX_TURNS} turns.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
