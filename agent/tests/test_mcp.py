"""MCP servers as tools: registration, namespacing, calls, and a broken server."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from frank_local.config import Settings
from frank_local.loop import Agent
from frank_local.mcp import McpTool, start_servers
from frank_local.tools.base import Registry, ToolContext

from test_loop import FakeClient

FAKE_SERVER = r"""
import json, sys

TOOLS = [
    {"name": "read_note", "description": "Read a note.",
     "inputSchema": {"type": "object", "properties": {"which": {"type": "string"}}},
     "annotations": {"readOnlyHint": True}},
    {"name": "write_note", "description": "Write a note.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}},
    {"name": "boom", "description": "Always fails.", "inputSchema": {"type": "object"}},
]

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    if msg.get("method") == "initialize":
        reply = {"jsonrpc": "2.0", "id": msg["id"],
                 "result": {"protocolVersion": "2025-06-18", "serverInfo": {"name": "fake", "version": "1.0"}}}
    elif msg.get("method") == "tools/list":
        reply = {"jsonrpc": "2.0", "id": msg["id"], "result": {"tools": TOOLS}}
    elif msg.get("method") == "tools/call":
        name = msg["params"]["name"]
        args = msg["params"].get("arguments", {})
        if name == "boom":
            reply = {"jsonrpc": "2.0", "id": msg["id"],
                     "result": {"content": [{"type": "text", "text": "boom went wrong"}], "isError": True}}
        else:
            reply = {"jsonrpc": "2.0", "id": msg["id"],
                     "result": {"content": [{"type": "text", "text": f"{name} got {json.dumps(args, sort_keys=True)}"}]}}
    else:
        continue
    sys.stdout.write(json.dumps(reply) + "\n")
    sys.stdout.flush()
"""


def fake_server(tmp_path: Path) -> Path:
    script = tmp_path / "fake_mcp_server.py"
    script.write_text(FAKE_SERVER)
    return script


def wait_for(predicate, timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_tools_register_namespaced_and_call(tmp_path):
    script = fake_server(tmp_path)
    settings = Settings(permission_mode="auto",
                        mcp_servers={"fake": {"command": sys.executable, "args": [str(script)]}})
    registry = Registry()
    notes: list[str] = []
    start_servers(settings, registry, notes.append)
    assert wait_for(lambda: any("3 tools" in n for n in notes)), notes
    assert registry.names().count("fake__read_note") == 1
    tool = registry.get("fake__read_note")
    assert isinstance(tool, McpTool) and tool.read_only is True          # the hint carries over
    assert registry.get("fake__write_note").read_only is False           # no hint: not read-only
    ctx = ToolContext(cwd=tmp_path, agent=None)  # type: ignore[arg-type]
    result = tool.run({"which": "groceries"}, ctx)
    assert result.content == 'read_note got {"which": "groceries"}' and not result.is_error
    failed = registry.get("fake__boom").run({}, ctx)
    assert failed.is_error and "boom went wrong" in failed.content       # the server's isError


def test_a_broken_server_leaves_the_session_working(tmp_path):
    settings = Settings(permission_mode="auto",
                        mcp_servers={"fake": {"command": "/bin/false", "args": []}})
    registry = Registry()
    notes: list[str] = []
    start_servers(settings, registry, notes.append)
    assert wait_for(lambda: any("fake" in n for n in notes)), notes
    assert registry.names() == []                                        # no tools, no crash
    assert any("fake" in n for n in notes)


def test_the_agent_registers_mcp_tools(tmp_path):
    script = fake_server(tmp_path)
    settings = Settings(permission_mode="auto",
                        mcp_servers={"fake": {"command": sys.executable, "args": [str(script)]}})
    from frank_local.render import UI
    import io
    from rich.console import Console
    ui = UI(Console(file=io.StringIO(), width=100), interactive=False)
    agent = Agent(settings, FakeClient([]), ui, tmp_path, context_window=100_000)
    assert wait_for(lambda: "fake__read_note" in agent.registry), "the agent did not register the tools"
    assert agent.registry.get("fake__read_note").read_only is True
