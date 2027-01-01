"""Drive the real Client and Agent against a mock OpenAI-compatible server that
streams SSE chunks the way llama.cpp does, including split tool-call deltas and
a final usage chunk."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from frank_local.client import Client
from frank_local.config import Settings
from frank_local.loop import Agent


def sse(obj):
    return f"data: {json.dumps(obj)}\n\n".encode()


def chunk(delta, finish=None, usage=None):
    body = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "mock",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage:
        body["usage"] = usage
    return body


class Handler(BaseHTTPRequestHandler):
    requests: list = []
    script: list = []
    served: list = ["mock-model"]   # what /models reports
    served_changes: list = []       # one entry per /models GET: the server switching under us

    def log_message(self, *a):  # silence
        pass

    def _send(self, code, payload, stream=False):
        self.send_response(code)
        self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
        self.end_headers()

    def do_GET(self):
        if self.path.endswith("/models"):
            if Handler.served_changes:
                Handler.served = Handler.served_changes.pop(0)
            self._send(200, None)
            self.wfile.write(json.dumps({"data": [{"id": m} for m in Handler.served]}).encode())
        elif self.path.endswith("/props"):
            self._send(200, None)
            self.wfile.write(json.dumps({"default_generation_settings": {"n_ctx": 4096}, "build_info": "mock"}).encode())
        else:
            self._send(404, None)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n))
        Handler.requests.append(req)
        kind, payload = Handler.script.pop(0)
        if kind == "error":
            self._send(400, None)
            self.wfile.write(json.dumps({"error": {"message": payload, "type": "BadRequestError", "code": 400}}).encode())
            return
        if kind == "error500":
            self._send(500, None)
            self.wfile.write(json.dumps({"error": {"message": payload, "type": "InternalServerError", "code": 500}}).encode())
            return
        if not req.get("stream"):
            self._send(200, None)
            self.wfile.write(json.dumps({"choices": [{"message": {"role": "assistant", "content": payload}}],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}}).encode())
            return
        self._send(200, None, stream=True)
        if kind == "cut":  # a long response the client cuts at 90% of max_tokens
            self.wfile.write(sse(chunk({"role": "assistant", "reasoning_content": "hmm "})))
            for i in range(0, len(payload), 200):
                try:
                    self.wfile.write(sse(chunk({"content": payload[i:i + 200]})))
                except (BrokenPipeError, ConnectionResetError):
                    break
            return
        if kind == "content_cut":  # prompted content only (thinking inline), cut at 90%
            for i in range(0, len(payload), 200):
                try:
                    self.wfile.write(sse(chunk({"content": payload[i:i + 200]})))
                except (BrokenPipeError, ConnectionResetError):
                    break
            return
        if kind == "content":  # prompted content only, finished
            self.wfile.write(sse(chunk({"content": payload})))
            self.wfile.write(sse(chunk({}, finish="stop")))
            self.wfile.write(sse(chunk({}, usage={"prompt_tokens": 120, "completion_tokens": 30})))
            self.wfile.write(b"data: [DONE]\n\n")
            return
        if kind == "text":
            self.wfile.write(sse(chunk({"role": "assistant", "reasoning_content": "hmm "})))
            for word in payload.split(" "):
                self.wfile.write(sse(chunk({"content": word + " "})))
            self.wfile.write(sse(chunk({}, finish="stop")))
        else:  # tool call split over several chunks, like llama.cpp
            name, args = payload
            self.wfile.write(sse(chunk({"role": "assistant", "reasoning_content": "hmm "})))
            self.wfile.write(sse(chunk({"tool_calls": [{"index": 0, "id": "call_abc", "type": "function", "function": {"name": name, "arguments": ""}}]})))
            text = json.dumps(args)
            for i in range(0, len(text), 7):
                self.wfile.write(sse(chunk({"tool_calls": [{"index": 0, "function": {"arguments": text[i:i + 7]}}]})))
            self.wfile.write(sse(chunk({}, finish="tool_calls")))
        self.wfile.write(sse(chunk({}, usage={"prompt_tokens": 120, "completion_tokens": 30})))
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    Handler.requests = []
    Handler.served = ["mock-model"]
    Handler.served_changes = []
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_probe_and_tool_loop(server, tmp_path, ui):
    (tmp_path / "data.txt").write_text("answer=42\n")
    settings = Settings(base_url=server, permission_mode="auto", backend="llama.cpp", reasoning_effort="high", thinking="native")
    client = Client(settings)
    info = client.probe()
    assert info["models"] == ["mock-model"] and info["context"] == 4096 and client.model == "mock-model"

    Handler.script = [
        ("tool", ("read_file", {"path": "data.txt"})),
        ("text", "The answer is 42."),
    ]
    agent = Agent(settings, client, ui, tmp_path, context_window=info["context"])
    out = agent.run_turn("what is the answer?")
    assert out.strip() == "The answer is 42."
    assert agent.last_usage == {"prompt_tokens": 120, "completion_tokens": 30}

    first, second = Handler.requests
    assert first["stream"] is True and first["tools"] and first["chat_template_kwargs"] == {"reasoning_effort": "high"}
    assert [m["role"] for m in second["messages"]] == ["system", "user", "assistant", "tool"]
    assert second["messages"][2]["tool_calls"][0]["id"] == "call_abc"
    assert "answer=42" in second["messages"][3]["content"]
    assert second["messages"][2]["reasoning_content"] == "hmm "


def test_a_response_cut_at_max_tokens_is_continued(server, tmp_path, ui):
    Handler.requests.clear()
    settings = Settings(base_url=server, permission_mode="auto", backend="llama.cpp",
                        reasoning_effort="high", thinking="native", max_tokens=2000, context_window=100_000)
    client = Client(settings)
    client.probe()
    long_text = " ".join(str(i) for i in range(2000))  # varied, so the loop detector leaves it alone
    Handler.script = [("cut", long_text), ("text", "rest")]
    agent = Agent(settings, client, ui, tmp_path, context_window=100_000)
    out = agent.run_turn("go")
    # 0.9 * 2000 * 3.5 = 6300 chars: the stream is cut after 32 chunks of 200
    assert out == long_text[:6400] + "rest "
    first, second = Handler.requests
    assert second["continue_final_message"] is True and second["add_generation_prompt"] is False
    assert second["messages"][-1] == {"role": "assistant", "content": long_text[:6400], "reasoning_content": "hmm "}
    assert agent.messages[2]["content"] == long_text[:6400] + "rest "
    assert agent.last_usage == {"prompt_tokens": 120, "completion_tokens": 30}


def test_a_prompted_response_cut_mid_think_is_continued_as_reasoning(server, tmp_path, ui):
    Handler.requests.clear()
    settings = Settings(base_url=server, permission_mode="auto", backend="llama.cpp",
                        reasoning_effort="max", thinking="prompted", max_tokens=2000, context_window=100_000)
    client = Client(settings)
    client.probe()
    thought = " ".join(str(i) for i in range(2000))
    Handler.script = [("content_cut", "\u003cthink\u003e" + thought), ("content", " more\u003c/think\u003eanswer")]
    agent = Agent(settings, client, ui, tmp_path, context_window=100_000)
    out = agent.run_turn("go")
    assert out == "answer"
    first, second = Handler.requests
    partial = second["messages"][-1]["content"]
    assert partial.startswith("\u003cthink\u003e") and "\u003c/think\u003e" not in partial
    assert second["continue_final_message"] is True and second["add_generation_prompt"] is False
    # the continuation resumed inside the block: the rest is reasoning, the answer only the tail
    assert agent.messages[2]["content"] == partial + " more\u003c/think\u003eanswer"


def test_refused_reasoning_effort_is_dropped_and_the_request_retried(server, tmp_path, ui):
    Handler.requests.clear()
    settings = Settings(base_url=server, permission_mode="auto", backend="vllm", reasoning_effort="high", thinking="native")
    client = Client(settings)
    client.probe()
    Handler.script = [
        ("error", "Unexpected reasoning effort high. Supported types are xhigh (default), medium, and low."),
        ("text", "First answer."),
        ("text", "Second answer."),
    ]
    agent = Agent(settings, client, ui, tmp_path, context_window=4096)
    assert agent.run_turn("hello").strip() == "First answer."
    assert agent.run_turn("again").strip() == "Second answer."
    refused, retried, later = Handler.requests
    assert refused["reasoning_effort"] == "high"
    assert "reasoning_effort" not in retried and "reasoning_effort" not in later


def test_switched_server_is_adopted_and_the_effort_remapped(server, tmp_path, ui):
    """The exact switch-under-a-live-session failure: the request still carries the old
    model's effort and llama.cpp answers with a template 500. The client picks up the
    model the server serves now and retries with the effort that template takes."""
    Handler.served_changes = [["glm-5.3-flash"], ["qwen4-35b-a3b"]]  # the switch lands between the two probes
    Handler.requests.clear()
    settings = Settings(base_url=server, permission_mode="auto", backend="llama.cpp", reasoning_effort="max", thinking="native")
    client = Client(settings, model="glm-5.3-flash")  # the session started before the switch
    Handler.script = [
        ("error500", "Error: Jinja Exception: Unexpected reasoning effort max. Supported efforts are xhigh, high, low and off."),
        ("text", "qwen answers"),
    ]
    agent = Agent(settings, client, ui, tmp_path, context_window=4096)
    assert agent.run_turn("hello").strip() == "qwen answers"
    assert client.model == "qwen4-35b-a3b"
    refused, retried = Handler.requests
    assert refused["model"] == "glm-5.3-flash" and refused["chat_template_kwargs"] == {"reasoning_effort": "max"}
    assert retried["model"] == "qwen4-35b-a3b" and retried["chat_template_kwargs"] == {"reasoning_effort": "xhigh"}


def test_turn_start_adopts_a_switched_server(server, tmp_path, ui):
    """frank switch ran in another shell between turns: the next turn takes over the
    model now served before its first request: name, effort, system prompt, window."""
    Handler.served = ["qwen4-35b-a3b"]
    Handler.requests.clear()
    settings = Settings(base_url=server, permission_mode="auto", backend="llama.cpp", reasoning_effort="max", thinking="native")
    client = Client(settings, model="glm-5.3-flash")
    Handler.script = [("text", "hello from qwen")]
    agent = Agent(settings, client, ui, tmp_path, context_window=8192)
    assert agent.run_turn("hello").strip() == "hello from qwen"
    assert client.model == "qwen4-35b-a3b"
    assert agent.context_window == 4096  # the window the server reports now
    first, = Handler.requests
    assert first["model"] == "qwen4-35b-a3b"
    assert first["chat_template_kwargs"] == {"reasoning_effort": "xhigh"}
    assert "qwen4-35b-a3b" in agent.messages[0]["content"]  # the system prompt was rebuilt
