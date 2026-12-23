import json

import pytest
from types import SimpleNamespace

from conftest import delta, tc

from frank_local.client import Client, StreamAccumulator, ToolCall
from frank_local.config import Settings


def test_text_and_reasoning():
    acc = StreamAccumulator()
    ev = acc.feed(delta(reasoning="think "))
    ev += acc.feed(delta(content="Hello"))
    ev += acc.feed(delta(content=" world"))
    assert acc.text == "Hello world" and acc.reasoning == "think "
    assert ev == [("reasoning", "think "), ("text", "Hello"), ("text", " world")]
    assert acc.tool_calls() == []


def test_tool_call_split_across_chunks():
    acc = StreamAccumulator()
    acc.feed(delta(tool_calls=[tc(0, id="call_1", name="bash", arguments="")]))
    acc.feed(delta(tool_calls=[tc(0, arguments='{"command": ')]))
    acc.feed(delta(tool_calls=[tc(0, arguments='"ls"}')]))
    acc.feed(delta(tool_calls=[tc(1, id="call_2", name="read_file", arguments='{"path":"x"}')]))
    calls = acc.tool_calls()
    assert [c.name for c in calls] == ["bash", "read_file"]
    assert calls[0].id == "call_1" and calls[0].parsed() == {"command": "ls"}
    assert calls[1].parsed() == {"path": "x"}


def test_missing_id_is_synthesised():
    acc = StreamAccumulator()
    acc.feed(delta(tool_calls=[tc(0, name="bash", arguments="{}")]))
    (call,) = acc.tool_calls()
    assert call.id.startswith("call_") and call.parsed() == {}


def test_tool_call_deltas_are_reported_while_they_stream():
    acc = StreamAccumulator()
    ev = acc.feed(delta(tool_calls=[tc(0, id="call_1", name="bash", arguments="")]))
    ev += acc.feed(delta(tool_calls=[tc(0, arguments='{"command": "ls"}')]))
    assert ev == [("tool", "bash"), ("tool", "bash")]


def test_llama_cpp_prompt_progress_is_asked_for_and_passed_on():
    from frank_local.client import Client
    from frank_local.config import Settings

    def chunk(progress=None, content=None, finish=None):
        choice = SimpleNamespace(delta=delta(content=content), finish_reason=finish)
        return SimpleNamespace(usage=None, choices=[choice], model_extra={"prompt_progress": progress} if progress else {})

    class Stream(list):
        def close(self):
            pass

    sent = {}

    def create(**kw):
        sent.update(kw)
        return Stream([chunk({"total": 100, "cache": 40, "processed": 70, "time_ms": 900}), chunk(content="hi", finish="stop")])

    c = Client(Settings(backend="llama.cpp", model="m"))
    c._oa = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    events = list(c.stream([{"role": "user", "content": "x"}]))
    assert sent["extra_body"]["return_progress"] is True
    assert events[0] == ("progress", {"total": 100, "cache": 40, "processed": 70, "time_ms": 900})
    assert ("text", "hi") in events and events[-1][0] == "done"
    assert c.complete([{"role": "user", "content": "x"}]) == "hi"  # complete() rides the same stream


def test_tool_call_typographic_quotes_become_ascii():
    # the smaller models emit typographic quotes and a non-breaking hyphen inside JSON strings;
    # JSON keeps them as content, but the shell then chokes on them
    raw = '{"command": "awk \u2019{print \\"x\\\"}\u2019 > /tmp/log"}'
    assert ToolCall(id="c1", name="bash", arguments=raw).parsed() == {"command": "awk '{print \"x\"}' > /tmp/log"}
    raw = '{"command": "free\u00a0-mem"}'
    assert ToolCall(id="c1", name="bash", arguments=raw).parsed() == {"command": "free -mem"}


def test_tool_call_keeps_escapes():
    raw = '{"s": "it\u2019s a \\"quoted\\" thing"}'
    assert ToolCall(id="c1", name="read_file", arguments=raw).parsed() == {"s": "it's a \"quoted\" thing"}


def test_tool_call_curly_string_delimiters_get_one_retry():
    raw = '{"command": \u201chello\u201d}'
    assert ToolCall(id="c1", name="bash", arguments=raw).parsed() == {"command": "hello"}
    # a second failure is still reported, not papered over
    with pytest.raises(json.JSONDecodeError):
        ToolCall(id="c1", name="bash", arguments='{"command": "echo "x""}').parsed()


def test_stream_deltas_are_mapped_to_ascii():
    # the smaller models emit typographic quotes and a non-breaking hyphen mid-stream;
    # the user, the history and the tools must all see ASCII
    acc = StreamAccumulator()
    events = acc.feed(delta(content=None, reasoning="let me \u2018search\u2019"))
    events += acc.feed(delta(content="the \u201cfile\u201d is non\u2011ascii", reasoning=None))
    assert events[0] == ("reasoning", "let me 'search'")
    assert acc.reasoning == "let me 'search'"
    assert acc.text == 'the "file" is non-ascii'
    assert acc.raw == 'the "file" is non-ascii'
    assert events[-1] == ("text", 'the "file" is non-ascii')


def test_tool_argument_deltas_are_mapped_to_ascii():
    acc = StreamAccumulator()
    acc.feed(delta(tool_calls=[tc(0, id="c1", name="bash", arguments='{"command": "free\u00a0-mem')]))
    acc.feed(delta(tool_calls=[tc(0, arguments=' and \u2018ls\u2019"}')]))
    assert acc.tool_calls()[0].parsed() == {"command": "free -mem and 'ls'"}


def test_stream_is_cut_when_the_reasoning_loops():
    # the failure this guards: the same lines repeated for a whole window with no tool call
    line = "I think the user is referring to encoding issues or string handling problems. Let me search for what might refer to. "
    chunks = [SimpleNamespace(usage=None, model_extra=None,
                              choices=[SimpleNamespace(delta=delta(content=None, reasoning=line), finish_reason=None)])
              for _ in range(8)]
    class _Stream:  # the SDK's stream object is closed when the loop ends
        def __init__(self):
            self.it = iter(chunks)

        def __iter__(self):
            return self

        def __next__(self):
            return next(self.it)

        def close(self):
            pass

    client = Client(Settings(), base_url="http://fake/v1")
    client._oa = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: _Stream())))
    events = list(client.stream([{"role": "user", "content": "go"}]))
    turn = events[-1][1]
    assert turn.repeated is True
    assert len(turn.reasoning) < 8 * len(line)  # cut early, not after the whole window
