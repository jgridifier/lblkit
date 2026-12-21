"""lblkit for AI agents: tool schemas, a tool runner and an MCP server.

    from lblkit.agent import call, tool_schemas
    tools = tool_schemas("anthropic")            # or "openai", "mcp"
    call("audit_mapping", {"source": "eu.md", "target": "us.md", "mapping": "map.csv"})

    lblkit mcp                                    # MCP server on stdio (no extra dependencies)
    lblkit tools --format openai                  # print the definitions
    lblkit call audit_mapping '{"source": ...}'   # run one tool from the shell

See docs/content/agents.md and llms.txt.
"""

from .guide import KIND_GUIDE, describe_kind, install, kinds_table, next_steps
from .tools import TOOLS, Tool, Workspace, call, tool_schemas

install()

__all__ = ["TOOLS", "Tool", "Workspace", "call", "tool_schemas", "KIND_GUIDE", "describe_kind", "kinds_table",
           "next_steps", "install"]
