import json
from pathlib import Path

import pytest

from frank_local.client import ContextOverflow, ToolCall, Turn
from frank_local.config import Settings
from frank_local.loop import COMPACT_NOTE, REPEAT_NOTE, Agent, TurnInterrupted
from frank_local.session import Session


class FakeClient:
    """Scripted turns: each item is a Turn to return for successive requests."""

    def __init__(self, turns, usage=None):
        self.turns = list(turns)
        self.usage = usage or {}
        self.model = "fake"
        self.base_url = "http://fake/v1"
        self.requests = []
        self.completions = []

    def stream(self, messages, tools=None, max_tokens=None, stop=None):
        self.requests.append([dict(m) for m in messages])
        turn = self.turns.pop(0)
        turn.usage = dict(self.usage)
        if turn.text:
            yield ("text", turn.text)
        yield ("done", turn)

    def complete(self, messages, max_tokens=None, tools=None):
        self.completions.append(messages)
        return "SUMMARY OF EVERYTHING"

    def probe(self):
        # context matches the window make_agent constructs with: the CLI derives one
        # from the other, so a fake that disagrees would compact on the first turn
        return {"models": ["fake"], "context": 100_000}

    def follow(self):
        return {**self.probe(), "adopted": None}


def make_agent(tmp_path, client, ui, **kw):
    settings = Settings(permission_mode="auto", **kw)
    return Agent(settings, client, ui, tmp_path, context_window=100_000)


def test_tool_round_trip(tmp_path, ui):
    (tmp_path / "hello.txt").write_text("hi there\n")
    client = FakeClient([
        Turn(text="", tool_calls=[ToolCall(id="c1", name="read_file", arguments=json.dumps({"path": "hello.txt"}))], reasoning="let me look"),
        Turn(text="The file says hi."),
    ])
    agent = make_agent(tmp_path, client, ui)
    out = agent.run_turn("what does hello.txt say?")
    assert out == "The file says hi."
    roles = [m["role"] for m in agent.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    assert agent.messages[2]["tool_calls"][0]["function"]["name"] == "read_file"
    assert agent.messages[2]["reasoning_content"] == "let me look"
    assert agent.messages[3]["tool_call_id"] == "c1" and "hi there" in agent.messages[3]["content"]
    # second request carried the tool result
    assert client.requests[1][3]["role"] == "tool"


def test_interrupt_raises_turn_interrupted_and_repairs(tmp_path, ui):
    client = FakeClient([Turn(text="first answer"), Turn(text="second answer")])
    agent = make_agent(tmp_path, client, ui)
    agent.session = Session.new(tmp_path, tmp_path, "fake")  # the repl always has one; hold() repairs on interrupt
    agent._interrupt("clarification", "wait, use tabs")
    with pytest.raises(TurnInterrupted) as ei:
        agent.run_turn("do the thing")
    e = ei.value
    assert e.mode == "clarification" and e.text == "wait, use tabs"
    # the interrupted turn was repaired, so the clarification can follow it
    assert agent.messages[-1]["role"] == "assistant"
    assert agent.messages[-1]["content"] == "[interrupted]"
    # a fresh turn works normally afterwards
    assert agent.run_turn("continue") == "second answer"


def test_plain_stop_interrupts_without_message(tmp_path, ui):
    client = FakeClient([Turn(text="a")])
    agent = make_agent(tmp_path, client, ui)
    agent._stop()
    with pytest.raises(TurnInterrupted) as ei:
        agent.run_turn("go")
    assert ei.value.mode == ""


def test_queue_later_sends_after_the_turn(tmp_path, ui):
    client = FakeClient([Turn(text="first answer"), Turn(text="second answer")])
    agent = make_agent(tmp_path, client, ui)
    agent._queue_later("now do the other thing")
    with pytest.raises(TurnInterrupted) as ei:
        agent.run_turn("do the thing")
    assert ei.value.mode == "instruction" and ei.value.text == "now do the other thing"
    assert not agent.has_pending()


def test_send_now_sends_the_queued_message(tmp_path, ui):
    client = FakeClient([Turn(text="a"), Turn(text="b")])
    agent = make_agent(tmp_path, client, ui)
    agent._queue_later("send me now")
    agent._send_now()
    with pytest.raises(TurnInterrupted) as ei:
        agent.run_turn("go")
    assert ei.value.text == "send me now"
    assert not agent.has_pending()


def test_plain_stop_keeps_the_queue(tmp_path, ui):
    client = FakeClient([Turn(text="a")])
    agent = make_agent(tmp_path, client, ui)
    agent._queue_later("still wanted")
    agent._stop()
    with pytest.raises(TurnInterrupted) as ei:
        agent.run_turn("go")
    assert ei.value.mode == ""  # the turn stopped
    assert agent.has_pending()  # the queued message survived for the next turn
    assert agent._drain() == ("instruction", "still wanted")


def test_reset_interrupt_clears_pending(tmp_path, ui):
    client = FakeClient([Turn(text="a")])
    agent = make_agent(tmp_path, client, ui)
    agent._interrupt("instruction", "no wait")
    agent._reset_interrupt()
    assert agent.run_turn("go") == "a"
    assert not agent.interrupt.is_set()


def test_interrupt_after_tools_is_drained(tmp_path, ui):
    (tmp_path / "hello.txt").write_text("hi there\n")
    client = FakeClient([
        Turn(text="", tool_calls=[ToolCall(id="c1", name="read_file", arguments=json.dumps({"path": "hello.txt"}))]),
        Turn(text="done"),
    ])
    agent = make_agent(tmp_path, client, ui)
    tool = agent.registry.get("read_file")
    orig_run = tool.run

    def run(args, ctx):
        result = orig_run(args, ctx)
        agent._interrupt("instruction", "stop and do it differently")  # lands in the drain after the tools
        return result

    tool.run = run
    with pytest.raises(TurnInterrupted) as ei:
        agent.run_turn("read the file")
    assert ei.value.mode == "instruction" and ei.value.text == "stop and do it differently"
    # the tool result is still in the history, so the next turn can build on it
    assert agent.messages[-1]["role"] == "tool"


def test_a_repeated_turn_is_nudged_into_acting(tmp_path, ui):
    # the loop failure: a cut turn with no tool call gets a nudge instead of ending the turn
    client = FakeClient([
        Turn(text="", reasoning="the same lines over and over", repeated=True),
        Turn(text="done"),
    ])
    agent = make_agent(tmp_path, client, ui)
    assert agent.run_turn("go") == "done"
    last = client.requests[1][-1]
    assert last["role"] == "user" and last["content"] == REPEAT_NOTE


def test_a_repeated_turn_gives_up_after_two_nudges(tmp_path, ui):
    client = FakeClient([Turn(repeated=True), Turn(repeated=True), Turn(repeated=True)])
    agent = make_agent(tmp_path, client, ui)
    assert agent.run_turn("go") == ""
    assert sum(1 for m in agent.messages if m["role"] == "user" and m["content"] == REPEAT_NOTE) == 2


def test_unknown_tool_and_bad_json(tmp_path, ui):
    client = FakeClient([
        Turn(tool_calls=[ToolCall(id="c1", name="nope", arguments="{}"), ToolCall(id="c2", name="bash", arguments="{not json")]),
        Turn(text="done"),
    ])
    agent = make_agent(tmp_path, client, ui)
    agent.run_turn("go")
    tool_msgs = [m for m in agent.messages if m["role"] == "tool"]
    assert len(tool_msgs) == 2
    assert "unknown tool" in tool_msgs[0]["content"] and "JSON" in tool_msgs[1]["content"]


def test_permission_denied_in_readonly(tmp_path, ui):
    client = FakeClient([
        Turn(tool_calls=[ToolCall(id="c1", name="bash", arguments=json.dumps({"command": "touch x"}))]),
        Turn(text="ok"),
    ])
    settings = Settings(permission_mode="ask")
    agent = Agent(settings, client, ui, tmp_path, context_window=100_000)  # non-interactive ui denies
    agent.run_turn("make a file")
    assert not (tmp_path / "x").exists()
    assert "permission denied" in [m for m in agent.messages if m["role"] == "tool"][0]["content"]


def test_compaction_triggers(tmp_path, ui):
    client = FakeClient([Turn(text="first"), Turn(text="second")], usage={"prompt_tokens": 90_000, "completion_tokens": 10})
    agent = make_agent(tmp_path, client, ui)
    agent.run_turn("one")
    assert agent.tokens_used() == 90_010
    agent.run_turn("two")  # maybe_compact runs before the second request
    assert client.completions, "summary was requested"
    assert agent.messages[1]["content"].startswith(COMPACT_NOTE)
    assert agent.messages[1]["content"].endswith("SUMMARY OF EVERYTHING")
    assert [m["role"] for m in agent.messages] == ["system", "user", "assistant", "user", "assistant"]


def test_repair_after_interrupt(tmp_path, ui):
    client = FakeClient([])
    agent = make_agent(tmp_path, client, ui)
    agent.messages.append({"role": "user", "content": "hi"})
    agent.messages.append({"role": "assistant", "content": None, "tool_calls": [{"id": "c9", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]})
    agent.repair()
    assert agent.messages[-2]["role"] == "tool" and agent.messages[-2]["tool_call_id"] == "c9"
    assert agent.messages[-1] == {"role": "assistant", "content": "[interrupted]"}



def test_instruction_files_are_read_again_after_compaction_and_clear(tmp_path, ui, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "CLAUDE.md").write_text("Use tabs.")
    agent = make_agent(tmp_path, FakeClient([Turn(text="ok")]), ui)
    assert "Use tabs." in agent.messages[0]["content"]
    agent.run_turn("hi")
    (tmp_path / "CLAUDE.md").write_text("Use tabs.\n\n- The build runs on omega.")
    assert "The build runs on omega." not in agent.messages[0]["content"]  # read when the session starts
    agent.compact()
    assert "The build runs on omega." in agent.messages[0]["content"]
    (tmp_path / "CLAUDE.md").write_text("Use spaces.")
    agent.reset()
    assert "Use spaces." in agent.messages[0]["content"] and "Use tabs." not in agent.messages[0]["content"]


class StubRegistry:
    """Just schemas: no built-in tools, no MCP servers, deterministic sizes."""

    def __init__(self, schemas):
        self._schemas = list(schemas)

    def schemas(self):
        return list(self._schemas)

    def names(self):
        return [s["function"]["name"] for s in self._schemas]

    def get(self, name):
        return None


def schema_of(name: str, chars: int) -> dict:
    """A tool schema that dumps to exactly `chars` characters."""
    s = {"type": "function",
         "function": {"name": name, "description": "", "parameters": {"type": "object", "properties": {}}}}
    s["function"]["description"] = "x" * (chars - len(json.dumps(s, ensure_ascii=False)))
    assert len(json.dumps(s, ensure_ascii=False)) == chars
    return s


def make_trim_agent(tmp_path, ui, schemas, context_window):
    return Agent(Settings(permission_mode="auto"), FakeClient([]), ui, tmp_path,
                 registry=StubRegistry(schemas), context_window=context_window)


def test_fit_tools_drops_the_widest_schemas_first(tmp_path, ui):
    schemas = [schema_of(n, c) for n, c in
               [("wide", 30_000), ("medium", 20_000), ("small", 5_000), ("tiny", 4_000), ("smallest", 1_000)]]
    agent = make_trim_agent(tmp_path, ui, schemas, 40_000)
    tools = agent.fit_tools()
    # budget: (0.75 * 40_000 - 12_000) * 3.5 / 1.25 = 50_400 characters
    assert {t["function"]["name"] for t in tools} == {"medium", "small", "tiny", "smallest"}
    assert agent._tool_chars == 30_000
    assert "trimmed 1 of 5 tool schemas" in ui.console.file.getvalue()
    agent.fit_tools()  # the same trim again: no repeated warning
    assert ui.console.file.getvalue().count("trimmed") == 1


def test_fit_tools_keeps_everything_that_fits(tmp_path, ui):
    schemas = [schema_of(n, 10_000) for n in "abcdef"]
    agent = make_trim_agent(tmp_path, ui, schemas, 100_000)
    tools = agent.fit_tools()
    assert len(tools) == 6
    assert agent._tool_chars == 60_000
    assert agent._schemas == tools
    assert "trimmed" not in ui.console.file.getvalue()


def test_the_estimate_includes_the_tools(tmp_path, ui):
    schemas = [schema_of(n, 10_000) for n in "abc"]
    agent = make_trim_agent(tmp_path, ui, schemas, 100_000)
    agent.fit_tools()
    agent.messages.append({"role": "user", "content": "hello"})
    msg_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in agent.messages)
    assert agent.estimate_tokens() == int((msg_chars + 30_000) / 3.5)


class SwitchingClient(FakeClient):
    """The first request overflows; follow() then reports the smaller window,
    the way a mid-turn frank switch to a small model lands."""

    def __init__(self, turns):
        super().__init__(turns)
        self.tool_sets = []
        self.follow_calls = 0
        self.overflown = False

    def stream(self, messages, tools=None, max_tokens=None, stop=None):
        self.tool_sets.append(tools)
        if not self.overflown:
            self.overflown = True
            raise ContextOverflow("400 This model's maximum context length is 40000 tokens")
        return super().stream(messages, tools, max_tokens, stop)

    def follow(self):
        self.follow_calls += 1
        if self.follow_calls == 1:
            return {"models": ["fake"], "adopted": None, "context": 100_000}
        return {"models": ["new"], "adopted": "new", "context": 40_000}


def test_an_overflow_after_a_switch_picks_up_the_window_and_trims(tmp_path, ui, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    schemas = [schema_of(n, 10_000) for n in "abcdef"]
    client = SwitchingClient([Turn(text="done")])
    agent = Agent(Settings(permission_mode="auto"), client, ui, tmp_path,
                  registry=StubRegistry(schemas), context_window=100_000)
    out = agent.run_turn("go")
    assert out == "done"
    assert agent.context_window == 40_000
    # the overflowing request still carried every tool; the retry carried the trimmed surface
    assert len(client.tool_sets[0]) == 6
    assert len(client.tool_sets[1]) == 5
    assert agent._tool_chars == 50_000
    text = ui.console.file.getvalue()
    assert "the server now serves new" in text
    assert "trimmed 1 of 6 tool schemas" in text
    assert agent.messages[1]["content"].startswith(COMPACT_NOTE)
    assert [m["role"] for m in agent.messages] == ["system", "user", "assistant", "user", "assistant"]
