"""Terminal rendering with rich."""

from __future__ import annotations

import time
from dataclasses import dataclass

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from .tools.base import ToolResult


def fmt_tokens(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


def fmt_secs(s: float) -> str:
    s = int(s)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{s % 3600 // 60:02d}m"


def _wrap_words(text: str, width: int) -> tuple[list[str], str]:
    """Wrap words to width; the wrapped lines and the last, unfinished one."""
    lines: list[str] = []
    cur = ""
    for word in text.split():
        if cur and len(cur) + 1 + len(word) > width:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".lstrip()
    return lines, cur


@dataclass
class Activity:
    """What the agent is doing right now. The terminal repl draws it in the
    status line under the conversation."""

    what: str = ""          # "" while idle
    since: float = 0.0      # when this step started
    turn_since: float = 0.0  # when the user's message went out; 0 outside a turn
    tokens: int = 0         # streamed during this step
    done: int = 0           # prompt tokens read so far, when the server says (llama.cpp)
    total: int = 0
    cached: int = 0
    took_ms: int = 0

    def step(self, what: str) -> None:
        if what != self.what:
            self.what, self.since = what, time.time()
            self.tokens = self.done = self.total = self.cached = self.took_ms = 0

    def begin_turn(self) -> None:
        self.turn_since = time.time()

    def end_turn(self) -> None:
        self.what, self.turn_since = "", 0.0


class UI:
    def __init__(self, console: Console | None = None, *, show_thinking: bool = False, interactive: bool = True, activity: Activity | None = None):
        self.console = console or Console(highlight=False, soft_wrap=True)
        self.show_thinking = show_thinking
        self.interactive = interactive
        self.activity = activity or Activity()
        self._in_text = False
        self._in_reasoning = False
        self._reasoning_since = 0.0
        self._think_buf = ""   # reasoning words not yet printed as a whole line
        self._think_blank = False  # last reasoning line printed was blank
        # the terminal repl sets this so permission questions come back to the
        # prompt thread, which is the only one that reads stdin
        self.permission_router = None
        self._streamed = 0  # bytes of live tool output shown since the last tool_call
        self._stream_capped = False

    # --- what is going on, for the status line -----------------------------
    def phase(self, what: str) -> None:
        self.activity.step(what)

    def progress(self, done: int, total: int, cached: int = 0, took_ms: int = 0) -> None:
        """The server reading the prompt, before the first token."""
        self.phase("reading the prompt")
        a = self.activity
        a.done, a.total, a.cached, a.took_ms = done, total, cached, took_ms

    # --- streaming assistant output ---------------------------------------
    def text(self, s: str) -> None:
        self.phase("writing")
        self.activity.tokens += 1
        self._end_reasoning()
        self._in_text = True
        self.console.print(s, end="", markup=False, highlight=False, soft_wrap=True)

    def reasoning(self, s: str) -> None:
        self.phase("thinking")
        self.activity.tokens += 1
        if self._in_text:  # reasoning again after some text: start it on its own line
            self.console.print()
            self._in_text = False
        if not self._in_reasoning:
            self._in_reasoning = True
            self._reasoning_since = time.time()
            self._think_buf = ""
            self._think_blank = True  # a leading blank paragraph would only pad the header
            if self.show_thinking:
                self.console.print("[dim italic]thinking:[/dim italic]")
        if self.show_thinking:
            self._think_emit(s)

    def _think_emit(self, s: str) -> None:
        """Reasoning prints to the terminal as it arrives, in grey, in whole
        wrapped lines: a line still being written would otherwise sit in the
        live preview and scroll past too fast to read, while these stay in
        the scrollback."""
        self._think_buf += s
        width = self._think_width()
        while "\n" in self._think_buf:
            para, _, self._think_buf = self._think_buf.partition("\n")
            self._think_para(para, width)
        if len(self._think_buf) > width:  # no newline yet but past the screen: print what wraps
            lines, tail = _wrap_words(self._think_buf, width)
            for line in lines:
                self._think_out(line)
            self._think_buf = tail

    def _think_width(self) -> int:
        return max(40, self.console.width or 80)

    def _think_para(self, para: str, width: int) -> None:
        """Print one paragraph of reasoning wrapped to the terminal, collapsing
        the blank line of an empty paragraph so consecutive newlines do not
        pad the history."""
        lines, tail = _wrap_words(para, width)
        if tail:
            lines.append(tail)
        if not lines:
            if not self._think_blank:
                self.console.print()
                self._think_blank = True
            return
        for line in lines:
            self._think_out(line)

    def _think_out(self, line: str) -> None:
        self._think_blank = False
        self.console.print(f"[dim]{escape(line)}[/dim]")

    def tool_progress(self, name: str) -> None:
        """A tool call streaming in; it is shown once complete."""
        self.phase(f"writing a {name or 'tool'} call")
        self.activity.tokens += 1
        self._end_reasoning()

    def _end_reasoning(self) -> None:
        """Close the reasoning: the text itself when shown, else how long it took."""
        if not self._in_reasoning:
            return
        self._in_reasoning = False
        if self.show_thinking:
            if self._think_buf.strip():
                self._think_para(self._think_buf, self._think_width())
            self._think_buf = ""
        else:
            self.console.print(f"[dim italic]thought for {fmt_secs(time.time() - self._reasoning_since)}[/dim italic]")

    def turn_end(self) -> None:
        self._end_reasoning()
        if self._in_text:
            self.console.print()
        self._in_text = False

    # --- tools -------------------------------------------------------------
    def tool_call(self, name: str, summary: str) -> None:
        self.turn_end()
        self.phase(f"{name} {summary}".strip())
        self._streamed = 0
        self._stream_capped = False
        self.console.print(f"[bold cyan]{name}[/bold cyan] [dim]{escape(summary)}[/dim]")

    def tool_chunk(self, name: str, s: str) -> None:
        """Live output from a running tool; the terminal streams it as it arrives, up to a cap."""
        if self._stream_capped:
            return
        room = 65536 - self._streamed
        self._streamed += len(s)
        if len(s) > room:
            s = s[:room]
            self._stream_capped = True
        self.console.print(s, end="", markup=False, highlight=False, soft_wrap=True)
        if self._stream_capped:
            self.console.print("[dim]… live output stopped at 64k; the result follows[/dim]")

    def tool_result(self, name: str, result: ToolResult, max_lines: int = 8) -> None:
        shown = result.display if result.display is not None else result.content
        if not shown.strip():
            return  # live output was already streamed
        lines = shown.splitlines() or [""]
        style = "red" if result.is_error else "dim"
        for line in lines[:max_lines]:
            self.console.print(f"  [{style}]{escape(line[:200])}[/{style}]")
        if len(lines) > max_lines:
            self.console.print(f"  [dim]... +{len(lines) - max_lines} lines[/dim]")

    def ask_permission(self, name: str, summary: str, detail: str) -> str:
        self.turn_end()
        if not self.interactive:
            return "n"
        if self.permission_router is not None:
            return self.permission_router(name, summary, detail)
        self.console.print(Panel(escape(detail), title=f"{name} wants to run", border_style="yellow", expand=False))
        try:
            return input("allow? [y]es / [n]o / [a]lways for this tool: ")
        except EOFError:
            return "n"

    # --- messages ----------------------------------------------------------
    def info(self, msg: str) -> None:
        self.turn_end()
        self.console.print(f"[dim]{escape(msg)}[/dim]")

    def warn(self, msg: str) -> None:
        self.turn_end()
        self.console.print(f"[yellow]{escape(msg)}[/yellow]")

    def error(self, msg: str) -> None:
        self.turn_end()
        self.console.print(f"[bold red]{escape(msg)}[/bold red]")

    def status(self, used: int, window: int, lead: str = "") -> None:
        pct = 100 * used / window if window else 0
        color = "dim" if pct < 60 else ("yellow" if pct < 85 else "red")
        lead = f"{escape(lead)} · " if lead else ""
        self.console.print(f"[{color}]{lead}{fmt_tokens(used)}/{fmt_tokens(window)} tokens ({pct:.0f}%)[/{color}]")
