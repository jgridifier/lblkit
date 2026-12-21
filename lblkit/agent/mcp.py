"""A Model Context Protocol server for lblkit, on stdio, with no dependencies.

    lblkit mcp [--root DIR] [--allow-any-path]

Speaks JSON-RPC 2.0, one message per line (the MCP stdio transport): `initialize`,
`tools/list`, `tools/call`, `ping`, `resources/list`, `resources/read` (the agent guide). Every
tool is read-only. Paths are read relative to --root (default: the current directory) and, unless
--allow-any-path is given, must stay inside it.

Client config (Claude Code, Claude Desktop, Cursor and others use the same shape):

    {"mcpServers": {"lblkit": {"command": "lblkit", "args": ["mcp", "--root", "/path/to/docs"]}}}
"""

from __future__ import annotations

import json
import sys
from typing import IO, Any

from .. import __version__
from .tools import TOOLS, Workspace, call, tool_schemas

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")

INSTRUCTIONS = (
    "lblkit compares documents clause by clause (regulation vs regulation, policy vs controls, "
    "two versions of a rule). Typical flow: list_files -> get_clauses (see the clause ids) -> "
    "audit_mapping (if a mapping exists) or compare_corpora (if not) -> follow each finding's `next` "
    "calls (explain_link, explain_gap, suggest_targets) before telling a person anything. Results are "
    "compact by default; findings are sorted by severity and `truncated` says what was left out. "
    "Errors come back as {error: {code, message, hint}}: follow the hint. Quote clause text, not scores, "
    "to people; use output='reasons' for wording safe to pass on."
)


class Server:
    def __init__(self, workspace: Workspace) -> None:
        self.ws = workspace

    def handle(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        mid = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params") or {}
        if mid is None:  # a notification: nothing to answer
            return None
        try:
            result = self._dispatch(method, params)
        except _RpcError as e:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": e.code, "message": e.message}}
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def _dispatch(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            want = params.get("protocolVersion")
            return {"protocolVersion": want if want in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                    "capabilities": {"tools": {"listChanged": False}, "resources": {"listChanged": False}},
                    "serverInfo": {"name": "lblkit", "title": "lblkit line-by-line comparison", "version": __version__},
                    "instructions": INSTRUCTIONS}
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": tool_schemas("mcp")}
        if method == "tools/call":
            name = params.get("name", "")
            if name not in TOOLS:
                raise _RpcError(-32602, f"Unknown tool {name!r}. Tools: {', '.join(TOOLS)}")
            out = call(name, params.get("arguments") or {}, workspace=self.ws)
            is_error = isinstance(out, dict) and out.get("schema") == "lblkit.error/v1"
            return {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                    "structuredContent": out, "isError": is_error}
        if method == "resources/list":
            return {"resources": [{"uri": "lblkit://guide", "name": "lblkit agent guide", "mimeType": "text/markdown",
                                   "description": "How to use lblkit's tools, finding kinds and what to do about each"}]}
        if method == "resources/read":
            if params.get("uri") != "lblkit://guide":
                raise _RpcError(-32602, "Unknown resource")
            return {"contents": [{"uri": "lblkit://guide", "mimeType": "text/markdown", "text": guide_text()}]}
        if method in ("prompts/list",):
            return {"prompts": []}
        raise _RpcError(-32601, f"Method not found: {method}")


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def guide_text() -> str:
    from .guide import kinds_table

    lines = ["# lblkit for agents", "", INSTRUCTIONS, "", "## Tools", ""]
    lines += [f"- **{t.name}**: {t.description}" for t in TOOLS.values()]
    lines += ["", "## Finding kinds", ""]
    lines += [f"- **{k['kind']}** ({k['tool']}): {k['meaning']} {k['what_to_do']}" for k in kinds_table()]
    return "\n".join(lines) + "\n"


def serve(workspace: Workspace | None = None, stdin: IO[str] | None = None, stdout: IO[str] | None = None) -> int:
    """Read JSON-RPC messages from stdin, one per line, and answer on stdout until stdin closes."""
    inp, out = stdin or sys.stdin, stdout or sys.stdout
    srv = Server(workspace or Workspace(confine=True))
    for line in inp:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            reply: Any = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        else:
            if isinstance(msg, list):  # a batch
                reply = [r for r in (srv.handle(m) for m in msg) if r is not None] or None
            else:
                reply = srv.handle(msg)
        if reply is not None:
            out.write(json.dumps(reply, ensure_ascii=False) + "\n")
            out.flush()
    return 0


__all__ = ["Server", "serve", "guide_text", "INSTRUCTIONS", "PROTOCOL_VERSIONS"]
