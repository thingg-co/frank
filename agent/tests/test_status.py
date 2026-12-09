import io
import time

from rich.console import Console

from frank_local.cli import LineWriter, describe
from frank_local.render import UI, Activity


class Sink:
    def __init__(self):
        self.out = []

    def write(self, s):
        self.out.append(s)


def test_line_writer_holds_back_the_unfinished_line():
    sink = Sink()
    w = LineWriter(sink)
    w.write("hello ")
    w.flush()  # rich flushes after every print; nothing half-written may reach the terminal
    assert sink.out == [] and w.tail == "hello "
    w.write("world\nnext")
    assert sink.out == ["hello world\n"] and w.tail == "next"
    w.close_line()
    assert sink.out == ["hello world\n", "next\n"] and w.tail == ""


def test_preview_is_plain_and_keeps_the_end():
    w = LineWriter(Sink())
    w.write("\x1b[2mthinking:\x1b[0m " + "x" * 500)
    p = w.preview(width=40, lines=2)
    assert "\x1b" not in p and len(p) == 80 and p.startswith("…") and p.endswith("x")


def test_describe_each_step():
    now = 1000.0
    assert describe(Activity(), now) == ""
    assert describe(Activity(what="waiting for the model", since=now - 3), now) == "waiting for the model · 3s"
    a = Activity(what="reading the prompt", since=now - 10, done=6000, total=20000, cached=2000, took_ms=10000)
    assert describe(a, now) == "reading the prompt · 10s · 4.0k/18.0k tokens (22%), 2.0k cached · about 35s left"
    a = Activity(what="thinking", since=now - 40, turn_since=now - 100, tokens=800)
    assert describe(a, now) == "thinking · 40s · 800 tokens (20/s) · 1m40s in all"
    assert describe(Activity(what="writing", since=now, tokens=1), now) == "writing · 0s · 1 token"


def test_ui_keeps_the_activity_and_says_how_long_it_thought():
    out = io.StringIO()
    ui = UI(Console(file=out, width=100), interactive=False)
    ui.reasoning("let me ")
    ui.reasoning("see")
    assert ui.activity.what == "thinking" and ui.activity.tokens == 2
    ui.text("Answer.")
    assert ui.activity.what == "writing" and ui.activity.tokens == 1
    ui.turn_end()
    assert out.getvalue() == "thought for 0s\nAnswer.\n"  # the reasoning itself stays hidden



def test_shown_reasoning_is_printed_in_whole_grey_lines():
    """Reasoning must stay in the scrollback, not in the live preview that
    scrolls past: complete wrapped lines must reach the terminal while the
    model is still thinking, which is the default since /think hides it."""
    import re
    sink = Sink()
    w = LineWriter(sink)  # sink.out collects the finished lines; tail holds the live one
    ui = UI(Console(file=w, width=60, force_terminal=True), show_thinking=True, interactive=False)
    ui.reasoning("Some reasoning ")
    assert sink.out == ["\x1b[2;3mthinking:\x1b[0m\n"]  # the header line closes at once
    ui.reasoning("that keeps going well past the width of this console, so that it has to be "
                 "wrapped into several lines, and the last of them may still be growing.")
    plain = [re.sub(r"\x1b\[[0-9;]*m", "", line) for line in sink.out]
    assert all(len(line.rstrip("\n")) <= 60 for line in plain)
    assert plain[1].startswith("Some reasoning that")
    assert "\x1b[2m" in "".join(sink.out)  # grey
    assert w.tail == ""                    # nothing unfinished sits in the live preview
    ui.turn_end()
    plain = re.sub(r"\x1b\[[0-9;]*m", "", "".join(sink.out))
    assert plain.endswith("growing.\n")    # the tail line closes with the block


def test_reasoning_collapses_runs_of_blank_lines():
    import re
    out = io.StringIO()
    ui = UI(Console(file=out, width=80), show_thinking=True, interactive=False)
    ui.reasoning("one\n\n\n\ntwo")
    ui.turn_end()
    assert re.sub(r"\x1b\[[0-9;]*m", "", out.getvalue()) == "thinking:\none\n\ntwo\n"
