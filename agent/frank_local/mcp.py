"""MCP servers as frank tools.

An MCP server is a program that speaks JSON-RPC over stdin/stdout and offers
tools (REA's reverse-engineering server is one). This module keeps one
connection per configured server, asks it for its tool list, and wraps each
tool as a frank Tool under a "<server>__<name>" name.

Registration happens in a background thread when an Agent starts, so a slow or
broken server never blocks or breaks a session: its tools simply arrive when
it is ready, or not at all. Tools are read from the registry on every request,
so a tool that registers late is usable from the next request on.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from collections import deque
from typing import Any

from . import __version__
from .tools.base import Registry, Tool, ToolContext, ToolResult

PROTOCOL = "2025-06-18"
CLIENT_INFO = {"name": "frank", "version": __version__}


class McpError(RuntimeError):
    pass


class McpServer:
    """One stdio connection to one MCP server: handshake, list, call."""

    def __init__(self, name: str, command: str, args: list[str], env: dict[str, str] | None = None,
                 timeout: float = 600.0, startup_timeout: float = 60.0):
        self.name = name
        self.command = command
        self.args = list(args)
        self.env = env
        self.timeout = float(timeout)
        self.startup_timeout = float(startup_timeout)
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._id = 0
        self.stderr: deque[str] = deque(maxlen=40)

    # ---- connection --------------------------------------------------------

    def start(self) -> None:
        """Spawn the server and run the initialize handshake."""
        env = {**os.environ, **(self.env or {})}
        self._proc = subprocess.Popen([self.command, *self.args], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      text=True, bufsize=1, env=env)
        threading.Thread(target=self._drain_stderr, daemon=True).start()
        deadline = time.time() + self.startup_timeout
        info = self._request("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                            "clientInfo": CLIENT_INFO}, deadline)
        server = (info or {}).get("serverInfo") or {}
        self._notify("notifications/initialized")
        return server  # kept for the caller's log line

    def _drain_stderr(self) -> None:
        proc = self._proc
        if not proc or not proc.stderr:
            return
        for line in proc.stderr:
            self.stderr.append(line.rstrip())

    def _alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc and proc.poll() is None:
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    # ---- requests ----------------------------------------------------------

    def _send(self, obj: dict[str, Any]) -> None:
        proc = self._proc
        if not proc or not proc.stdin:
            raise McpError(f"the {self.name} server is not running")
        proc.stdin.write(json.dumps(obj) + "\n")
        proc.stdin.flush()

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def _request(self, method: str, params: dict[str, Any], deadline: float | None = None) -> Any:
        """One request, one response. Notifications and late replies are skipped."""
        with self._lock:
            if not self._alive():
                raise McpError(f"the {self.name} server stopped; restart frank to reconnect")
            self._id += 1
            rid = self._id
            self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
            deadline = deadline if deadline is not None else time.time() + self.timeout
            proc = self._proc
            while time.time() < deadline:
                line = proc.stdout.readline() if proc and proc.stdout else ""
                if not line:
                    if not self._alive():
                        tail = "; ".join(list(self.stderr)[-3:])
                        raise McpError(f"the {self.name} server stopped ({tail})")
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if msg.get("id") != rid:
                    continue
                if "error" in msg:
                    err = msg["error"] or {}
                    raise McpError(f"{err.get('code', '?')}: {err.get('message', 'MCP error')}")
                return msg.get("result")
            raise McpError(f"the {self.name} server did not answer {method} within {int(self.timeout)} s")

    # ---- tools -------------------------------------------------------------

    def list_tools(self) -> list[dict[str, Any]]:
        result = self._request("tools/list", {}) or {}
        return [t for t in result.get("tools", []) if t.get("name")]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        """Returns (text, is_error). The server's own isError is the error flag."""
        result = self._request("tools/call", {"name": name, "arguments": arguments}) or {}
        parts: list[str] = []
        for content in result.get("content") or []:
            if content.get("type") == "text":
                parts.append(str(content.get("text", "")))
            elif content.get("type"):
                parts.append(f"[{content['type']} content omitted]")
        if result.get("isError"):
            text = "\n".join(parts) or "the tool reported an error"
            return text, True
        return "\n".join(parts), False


class McpTool(Tool):
    """One MCP server tool, named <server>__<tool> so names cannot collide."""

    def __init__(self, server: McpServer, tool: dict[str, Any]):
        self.server = server
        self.mcp_name = str(tool["name"])
        self.name = f"{server.name}__{self.mcp_name}"
        self.read_only = bool((tool.get("annotations") or {}).get("readOnlyHint", False))
        self.parameters = tool.get("inputSchema") or {"type": "object", "properties": {}}
        self._description = str(tool.get("description") or self.mcp_name)

    @property
    def description(self) -> str:
        return self._description

    def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            text, is_error = self.server.call_tool(self.mcp_name, args)
        except McpError as e:
            return ToolResult(f"the {self.server.name} server failed: {e}", is_error=True)
        return ToolResult(text or "(no output)", is_error=is_error)


def start_servers(settings: Any, registry: Registry, note: Any = None) -> list[threading.Thread]:
    """Register the configured servers' tools in the background, one thread each.

    note(msg) receives a line when a server is ready or fails; without it the
    outcome is silent. A server that never comes up leaves the session working
    exactly as before: its tools are simply not there.
    """
    note = note or (lambda msg: None)
    threads: list[threading.Thread] = []
    for name, spec in sorted((settings.mcp_servers or {}).items()):
        spec = dict(spec or {})
        command = spec.get("command")
        if not command:
            note(f"mcp server {name}: no command set; skipped")
            continue
        server = McpServer(str(name), str(command), list(spec.get("args") or []),
                           env=spec.get("env"), timeout=spec.get("timeout", 600.0),
                           startup_timeout=spec.get("startup_timeout", 60.0))

        def register(server: McpServer = server, note=note) -> None:
            try:
                info = server.start()
                tools = server.list_tools()
                added = 0
                for tool in tools:
                    wrapped = McpTool(server, tool)
                    if wrapped.name in registry:
                        note(f"mcp {server.name}: {wrapped.name} already exists; not registered")
                        continue
                    registry.add(wrapped)
                    added += 1
                who = f" ({info.get('name', '?')} {info.get('version', '?')})" if info else ""
                note(f"mcp {server.name}{who}: {added} tools")
            except Exception as e:  # a broken server must not break the session
                note(f"mcp {server.name}: {e}")

        t = threading.Thread(target=register, daemon=True, name=f"mcp-{name}")
        t.start()
        threads.append(t)
    return threads
