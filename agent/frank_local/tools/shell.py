from __future__ import annotations

import codecs
import os
import select
import signal
import subprocess
import time
from typing import Any, Callable

from .base import Tool, ToolContext, ToolResult, truncate_middle

CWD_MARK = "\x1e__FRANK_CWD__="
TRAIL = 512  # bytes held back from the live view: printf puts the cwd marker at the very end


def _stop(proc: subprocess.Popen) -> bytes:
    """End the command and everything it started, and return the output read so far.

    The command has a process group of its own, so this reaches what bash left running too:
    a job sent to the background, or the children of a command that timed out. It sends SIGINT
    as Ctrl-C would, then SIGTERM, then SIGKILL, a second apart.
    """
    out = b""
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:  # nothing left in the group
            pass
        try:
            return proc.communicate(timeout=1)[0] or b""
        except subprocess.TimeoutExpired as e:
            out = e.output or out
        except KeyboardInterrupt:  # Ctrl-C again: on to the next signal
            pass
    # What still holds the output open has left the group (setsid, a daemon); stop reading.
    if proc.stdout:
        proc.stdout.close()
    try:
        proc.wait(timeout=1)
    except subprocess.TimeoutExpired:
        pass
    return out


def _strip_marker(text: str) -> str:
    """Drop the cwd marker printf adds at the end, as the result path does."""
    if CWD_MARK in text:
        text = text.rpartition(CWD_MARK)[0]
        if text.endswith("\n"):
            text = text[:-1]
    return text


def _stream(proc: subprocess.Popen, on_chunk: Callable[[str], None] | None, timeout: int) -> tuple[bytes, bool]:
    """Read what the command prints as it prints it, until it ends or runs out of time.

    Output goes to on_chunk as it arrives, except a TRAIL-byte tail that could still
    be followed by the cwd marker: that is released once the command goes quiet or
    ends, marker stripped. Returns the whole output, marker included, and whether
    time ran out.
    """
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    acc: list[bytes] = []
    pending = b""
    fd = proc.stdout.fileno()
    deadline = time.monotonic() + timeout
    last_data = time.monotonic()

    def flush(rest: bool = False) -> None:
        """Send pending output; hold back from the marker's first byte onward."""
        nonlocal pending
        if not on_chunk or not pending:
            return
        cut = pending.find(b"\x1e")  # printf's cwd marker starts with this one byte
        if cut == 0 and not rest:
            return
        show = pending if cut < 0 else pending[:cut]
        if cut >= 0:
            pending = pending[cut:]
            if not rest:
                return
        else:
            pending = b""
        text = _strip_marker(dec.decode(show))
        if text:
            on_chunk(text)

    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            return b"".join(acc), True
        if not select.select([fd], [], [], min(left, 0.5))[0]:
            if time.monotonic() - last_data > 1.0:
                flush()  # quiet but alive: show what has come in so far
            continue
        data = os.read(fd, 65536)
        if not data:
            break
        acc.append(data)
        pending += data
        last_data = time.monotonic()
        if on_chunk and len(pending) > TRAIL:
            flush_bytes, pending = pending[:-TRAIL], pending[-TRAIL:]
            text = _strip_marker(dec.decode(flush_bytes))
            if text:
                on_chunk(text)
    flush(rest=True)
    dec.decode(b"", True)
    return b"".join(acc), False


class Bash(Tool):
    name = "bash"
    read_only = False
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The command to run"},
            "timeout": {"type": "integer", "description": "Seconds before the command is killed (max 600)"},
        },
        "required": ["command"],
    }

    def summary(self, args: dict[str, Any]) -> str:
        cmd = str(args.get("command", "")).strip().replace("\n", " ⏎ ")
        return cmd if len(cmd) <= 160 else cmd[:157] + "..."

    def detail(self, args: dict[str, Any], ctx: ToolContext) -> str:
        return f"$ {args.get('command', '')}\n(in {ctx.cwd})"

    def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        command = str(args.get("command", ""))
        if not command.strip():
            return ToolResult("empty command", is_error=True)
        settings = ctx.agent.settings
        timeout = int(args.get("timeout") or settings.bash_timeout)
        timeout = max(1, min(timeout, 600))
        # Run the command, then report the final working directory so `cd` persists.
        script = f"{command}\n__rc=$?\nprintf '\\n{CWD_MARK}%s' \"$PWD\"\nexit $__rc"
        env = dict(os.environ, FRANK_AGENT="1", GIT_TERMINAL_PROMPT="0")
        # A session of its own, so that an interrupt or a timeout can end all of it (_stop).
        # It also has no terminal, so a password prompt fails at once instead of waiting.
        proc = subprocess.Popen(
            ["bash", "-c", script],
            cwd=ctx.cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        # Show the output as it arrives. The UI is asked only if it streams (the chat page does);
        # the result then says not to repeat what the viewer already watched.
        ui = getattr(ctx.agent, "ui", None)
        on_chunk = None
        if ui is not None and hasattr(ui, "tool_chunk"):
            def on_chunk(text: str, _ui=ui) -> None:
                _ui.tool_chunk(self.name, text)
        try:
            raw, timed_out = _stream(proc, on_chunk, timeout)
            if timed_out:
                rest = _stop(proc).decode("utf-8", "replace")
                out = (raw.decode("utf-8", "replace") + rest).strip()
                return ToolResult(f"command timed out after {timeout}s\n{out}".strip(), is_error=True)
            rc = proc.wait()
        except BaseException:  # Ctrl-C in the terminal, Stop on the chat page
            _stop(proc)
            raise
        out = raw.decode("utf-8", "replace")
        if CWD_MARK in out:
            out, _, new_cwd = out.rpartition(CWD_MARK)
            new_cwd = new_cwd.strip()
            if new_cwd and os.path.isdir(new_cwd):
                ctx.cwd = type(ctx.cwd)(new_cwd)
                ctx.agent.cwd = ctx.cwd
            out = out[:-1] if out.endswith("\n") else out  # the newline printf added
        out = out.rstrip("\n")
        out = truncate_middle(out, ctx.agent.tool_output_limit)
        display = "" if on_chunk and out.strip() else None  # streamed output needs no repeat
        if rc != 0:
            return ToolResult(f"{out}\n[exit code {rc}]".strip(), is_error=True, display=display)
        return ToolResult(out if out.strip() else "(no output)", display=display)
