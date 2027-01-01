"""The agent loop: user message, model turn, tool calls, repeat until the model answers."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from . import prompts, thinking
from .client import Client, ContextOverflow, ToolCall, Turn
from .config import Settings
from .permissions import PermissionManager
from .prompt import build_system_prompt
from .render import UI, fmt_tokens
from .session import Session
from .tools import Registry, ToolContext, ToolResult, build_registry, truncate_middle

COMPACT_NOTE = "[context compacted] Summary of the session so far:\n\n"
REPEAT_NOTE = ("[frank] The reasoning looped: the same lines repeated with no tool call and no answer. "
               "Make one tool call now, or write the answer in a few lines.")
CONTINUE_MAX = 4  # continuations of one response cut off at max_tokens
CONTINUE_NOTE = ("[frank] You were cut off at the token limit. Continue exactly where you stopped, "
                 "without repeating anything already written.")
CHARS_PER_TOKEN = 3.5
# Tool schemas are JSON: the tokenizer counts more tokens in them than
# CHARS_PER_TOKEN suggests (measured 1.17x on a GLM tokenizer, similar for Qwen).
JSON_SLACK = 1.25
# What a hard compaction leaves behind: the summary, the system prompt, the ack.
COMPACT_FLOOR_TOKENS = 12_000


def _complete_call(tc: ToolCall) -> bool:
    """True when the tool call's arguments are a complete JSON object (not cut off)."""
    if not tc.arguments.strip():
        return False
    try:
        tc.parsed()
    except (ValueError, json.JSONDecodeError):
        return False
    return True


def _merge_turn(turn: Turn, cont: Turn) -> Turn:
    """Fold a continuation into the turn it continues."""
    turn.text += cont.text
    turn.reasoning += cont.reasoning
    turn.raw += cont.raw
    turn.tool_calls.extend(cont.tool_calls)
    turn.usage = cont.usage or turn.usage
    turn.finish_reason = cont.finish_reason
    turn.repeated = cont.repeated
    return turn


class TurnInterrupted(Exception):
    """The user stopped the turn from the prompt. mode is "" for a plain stop
    (Ctrl-C), "clarification" or "instruction" for what was typed instead."""

    def __init__(self, mode: str = "", text: str = ""):
        super().__init__(mode, text)
        self.mode = mode
        self.text = text


class Agent:
    def __init__(
        self,
        settings: Settings,
        client: Client,
        ui: UI,
        cwd: Path | str,
        *,
        registry: Registry | None = None,
        permissions: PermissionManager | None = None,
        session: Session | None = None,
        system_prompt: str | None = None,
        context_window: int | None = None,
    ):
        self.settings = settings
        self.client = client
        self.ui = ui
        self.cwd = Path(cwd)
        self.registry = registry or build_registry(read_only=settings.permission_mode == "readonly")
        # MCP servers register their tools in the background; a slow or broken one
        # leaves the session exactly as it was, minus those tools
        from . import mcp as _mcp
        _mcp.start_servers(settings, self.registry, self.ui.info)
        self.permissions = permissions or PermissionManager(settings.permission_mode, ui.ask_permission, settings.allowed_commands)
        self.session = session
        self.context_window = int(context_window or settings.context_window or 32768)
        # one tool result may take about a tenth of the window (3.5 chars per token)
        self.tool_output_limit = settings.max_tool_output_chars or max(30_000, int(self.context_window * 0.35))
        self.system_prompt = system_prompt or build_system_prompt(settings, self.cwd, client.model)
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        self.ctx = ToolContext(cwd=self.cwd, agent=self)
        self.last_usage: dict[str, int] = {}
        self._floor = 1  # len(messages) right after the last compaction; blocks back-to-back compactions
        # The tool surface as it fits the window: schemas trimmed when they alone
        # would not fit under it (fit_tools), cached for the summary request
        # (the server has that prefix cached, so it wants the same tools).
        self._schemas: list[dict[str, Any]] | None = None
        self._tool_chars = 0
        self._tool_trimmed = -1
        self.owner = "the terminal"  # named in the lock, so the other side can say who has the session
        # The prompt thread interrupts a running turn through these; the turn
        # thread checks interrupt between chunks and drains at each step
        # boundary (see _turn_loop). _incoming holds messages to send when the
        # turn finishes; an interrupt carries its own message instead.
        self.interrupt = threading.Event()
        self._incoming: deque[tuple[str, str]] = deque()
        self._interrupt_msg: tuple[str, str] | None = None
        self._send_now_flag = False
        self._int_lock = threading.Lock()

    # ---- interrupts from the prompt ---------------------------------------
    def _interrupt(self, mode: str, text: str) -> None:
        """Stop the running turn now and send this message (a clarification)."""
        with self._int_lock:
            self.interrupt.set()
            self._interrupt_msg = (mode, text)

    def _queue_later(self, text: str) -> None:
        """Queue a message to send when the current turn finishes, without stopping it."""
        with self._int_lock:
            self._incoming.append(("instruction", text))

    def _send_now(self) -> None:
        """Stop the turn now and send the queued message."""
        with self._int_lock:
            self.interrupt.set()
            self._send_now_flag = True

    def _stop(self) -> None:
        """Stop the running turn without sending anything (Ctrl-C, Esc)."""
        with self._int_lock:
            self.interrupt.set()

    def has_pending(self) -> bool:
        with self._int_lock:
            return self._interrupt_msg is not None or bool(self._incoming)

    def _drain(self, *, queue_too: bool = True) -> tuple[str, str] | None:
        """What to send after the turn stopped. An interrupt's own message goes
        first; queue_too also pops the send-later queue (the step boundaries
        use it, a plain stop does not)."""
        with self._int_lock:
            self.interrupt.clear()
            msg, self._interrupt_msg = self._interrupt_msg, None
            if msg is not None:
                return msg
            if queue_too or self._send_now_flag:
                self._send_now_flag = False
                try:
                    return self._incoming.popleft()
                except IndexError:
                    return None
            return None

    def _reset_interrupt(self) -> None:
        """A fresh turn starts with no pending interrupts."""
        with self._int_lock:
            self.interrupt.clear()
            self._interrupt_msg = None
            self._send_now_flag = False
            self._incoming.clear()

    # ---- history ----------------------------------------------------------
    def load_history(self, messages: list[dict[str, Any]]) -> None:
        self.messages = [self.messages[0], *[m for m in messages if m.get("role") != "system"]]
        self.repair()

    def _record(self, msg: dict[str, Any], **extra: Any) -> None:
        self.messages.append(msg)
        if self.session:
            self.session.add_message(msg, **extra)

    @contextmanager
    def hold(self) -> Iterator[None]:
        """Have the session to ourselves: no other process can start a turn in it meanwhile, and
        whatever it added since we last looked is picked up first. Raises SessionBusy."""
        if self.session is None:
            yield
            return
        with self.session.turn(self.owner):
            if self.session.changed_elsewhere():
                self.reload()
                self.ui.info(f"this session changed elsewhere; picked up its {len(self.messages) - 1} messages")
            try:
                yield
            except BaseException:
                self.repair()  # while the lock is still ours
                raise

    def reload(self) -> None:
        """Take the history from the session file, which another process has added to."""
        assert self.session is not None
        self.load_history(self.session.messages())
        self.last_usage = {}
        self._floor = 1

    def repair(self) -> None:
        """Make the message list valid again after an interruption."""
        if len(self.messages) < 2:
            return
        last = self.messages[-1]
        if last.get("role") == "assistant" and last.get("tool_calls"):
            for tc in last["tool_calls"]:
                self._record({"role": "tool", "tool_call_id": tc["id"], "name": tc["function"]["name"], "content": "error: interrupted by the user before this tool ran"})
            self._record({"role": "assistant", "content": "[interrupted]"})
        elif last.get("role") == "user":
            self._record({"role": "assistant", "content": "[interrupted]"})

    def set_effort(self, level: str) -> bool:
        """Change the reasoning effort. True if the system prompt had to change (the server's prefix cache is lost)."""
        self.settings.reasoning_effort = level
        return self.refresh_system_prompt()

    def refresh_system_prompt(self) -> bool:
        """Rebuild the system prompt, reading the instruction files again. True if it changed."""
        new = build_system_prompt(self.settings, self.cwd, self.client.model)
        changed = new != self.messages[0]["content"]
        self.system_prompt = new
        self.messages[0] = {"role": "system", "content": new}
        return changed

    def _follow_server(self) -> None:
        """Pick up a model the server has switched to between turns (frank switch in
        another shell, the control page, a bake-off): the name decides the thinking
        effort and sits in the system prompt, the window decides compaction. The web
        page's worker does this before every turn; the terminal does it here."""
        info = self.client.follow()
        new = info.get("adopted")
        if new:
            self.refresh_system_prompt()
            self.ui.info(f"the server now serves {new}")
        if info.get("context"):
            window = int(self.settings.context_window or info["context"] or 32768)
            if window != self.context_window:
                self.context_window = window
                self.tool_output_limit = self.settings.max_tool_output_chars or max(30_000, int(window * 0.35))

    # ---- main loop ----------------------------------------------------------
    def run_turn(self, user_text: str) -> str:
        with self.hold():
            self._follow_server()
            self._record({"role": "user", "content": user_text})
            return self._turn_loop()

    def _turn_loop(self) -> str:
        final = ""
        overflows = 0
        rounds = 0
        nudges = 0
        while not self.settings.max_iterations or rounds < self.settings.max_iterations:
            rounds += 1
            self.maybe_compact()
            try:
                turn = self._step()
            except ContextOverflow:
                overflows += 1
                if overflows > 2:
                    raise
                self._follow_server()  # a switch mid-turn changed the model and the window
                self.compact(hard=True)
                continue
            if turn is None:  # the stream stopped: hand whatever the user sent back
                pending = self._drain(queue_too=False)  # a plain stop keeps the queue for later
                raise TurnInterrupted(*pending) if pending else TurnInterrupted()
            if turn.repeated and not turn.tool_calls and nudges < 2:
                # the model burned time repeating itself; cut it loose and make it act
                nudges += 1
                self.ui.warn("the model was repeating itself without acting; nudged it to move on")
                self._record({"role": "user", "content": REPEAT_NOTE})
                continue
            final = turn.text
            if not turn.tool_calls:
                pending = self._drain()  # typed in the last chunk, after the turn finished
                if pending is None:
                    return final
                raise TurnInterrupted(*pending)
            for tc in turn.tool_calls:
                self._execute_tool(tc)
            pending = self._drain()  # typed while the tools ran
            if pending is not None:
                raise TurnInterrupted(*pending)
        if self.settings.max_iterations:
            self.ui.warn(f"stopped after {self.settings.max_iterations} tool rounds in one turn")
        return final

    def _step(self) -> Turn | None:
        """One model response, continued automatically when cut off at the token cap.
        None when the user interrupted the stream."""
        tools = self.fit_tools()
        # never ask for more than the window has left, or the server rejects the request;
        # with no cap configured the whole remaining room is the cap
        room = self.context_window - max(self.tokens_used(), self.estimate_tokens()) - 2048
        cap = self.settings.max_tokens or room
        limit = max(1024, min(cap, room))
        turn = self._stream_once(self.messages, tools, limit)
        if turn is None:
            self.ui.turn_end()
            self.ui.warn("interrupted")
            return None
        completion = 0
        if turn.usage:
            self.last_usage = turn.usage
            completion = turn.usage.get("completion_tokens", 0)
        continuations = 0
        while turn.finish_reason == "length" and not turn.repeated:
            # cut off at the token limit: continue the response where it stopped
            if turn.tool_calls:
                complete = [tc for tc in turn.tool_calls if _complete_call(tc)]
                partial = len(turn.tool_calls) - len(complete)
                turn.tool_calls = complete
                if complete:
                    note = f"running {len(complete)} complete tool call(s)"
                    if partial:
                        note += f", dropping {partial} incomplete"
                    self.ui.info(note)
                    break
                # only incomplete calls: drop them and continue the response
            if continuations >= CONTINUE_MAX:
                self.ui.warn(f"response was cut off at max_tokens ({fmt_tokens(completion)} tokens "
                             f"after {continuations} continuations)")
                break
            continuations += 1
            msg = self._partial_message(turn)
            room = self.context_window - max(self.tokens_used(), self.estimate_tokens()) - 2048
            limit = max(1024, min(cap, room))
            self.ui.info(f"continuing automatically ({continuations}/{CONTINUE_MAX})")
            if self.settings.backend in ("llama.cpp", "vllm"):
                messages = [*self.messages, msg]
                continue_final = True
            else:
                messages = [*self.messages, msg, {"role": "user", "content": CONTINUE_NOTE}]
                continue_final = False
            cont = self._stream_once(messages, tools, limit, continue_final=continue_final)
            if cont is None:
                self.ui.turn_end()
                self.ui.warn("interrupted")
                return None
            if cont.usage:
                self.last_usage = cont.usage
                completion += cont.usage.get("completion_tokens", 0)
            turn = _merge_turn(turn, cont)
        self.ui.turn_end()
        # Kept exactly as produced, <think> block included, so the server's prefix cache still matches.
        content = (turn.raw or turn.text) if self.settings.send_reasoning_back else turn.text
        msg: dict[str, Any] = {"role": "assistant", "content": content or None}
        if turn.tool_calls:
            msg["tool_calls"] = [tc.to_message_part() for tc in turn.tool_calls]
        inline = thinking.strip_think(turn.raw) != turn.raw  # the reasoning is already in the content
        if turn.tool_calls and turn.reasoning and self.settings.send_reasoning_back and not inline:
            msg["reasoning_content"] = turn.reasoning
        # Reasoning the message does not carry is kept beside it in the session file, for the web page.
        carried = msg.get("reasoning_content") or (content and thinking.strip_think(content) != content)
        self._record(msg, reasoning=None if carried else turn.reasoning)
        return turn

    def _stream_once(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, max_tokens: int, *, continue_final: bool = False) -> Turn | None:
        """One streamed request. None when the user interrupted the stream.

        The stream is cut short near 90% of max_tokens (estimated from what was
        streamed), and the partial turn comes back with finish_reason "length",
        so the response is continued before the server cuts it at the cap."""
        turn: Turn | None = None
        chars = 0
        budget = int(0.9 * max_tokens * CHARS_PER_TOKEN) if max_tokens else 0

        def stop() -> bool:
            return self.interrupt.is_set() or (budget and chars >= budget)

        self.ui.phase("continuing" if continue_final else "waiting for the model")
        for kind, payload in self.client.stream(messages, tools, max_tokens=max_tokens, stop=stop, continue_final=continue_final):
            if kind == "text":
                chars += len(payload)
                self.ui.text(payload)
            elif kind == "reasoning":
                chars += len(payload)
                self.ui.reasoning(payload)
            elif kind == "tool":
                self.ui.tool_progress(payload)
            elif kind == "progress":
                self.ui.progress(int(payload.get("processed") or 0), int(payload.get("total") or 0),
                                 int(payload.get("cache") or 0), int(payload.get("time_ms") or 0))
            elif kind == "done":
                turn = payload
        if self.interrupt.is_set():
            return None
        if turn is None:
            return None
        used = (turn.usage or {}).get("completion_tokens", 0)
        if budget and chars >= budget and not turn.finish_reason and not turn.repeated:
            turn.finish_reason = "length"  # cut for the continuation, as if at the cap
            est = int(chars / CHARS_PER_TOKEN)
            # no usage chunk came: count the partial response so the next room is right
            turn.usage = {"prompt_tokens": max(self.tokens_used(), self.estimate_tokens()), "completion_tokens": est}
            self.ui.info(f"response reached 90% of max_tokens (about {fmt_tokens(est)} of {fmt_tokens(max_tokens)} tokens)")
        elif turn.finish_reason == "length" and used:
            self.ui.info(f"response hit max_tokens ({fmt_tokens(used)} of {fmt_tokens(max_tokens)} tokens)")
        elif max_tokens and used >= 0.9 * max_tokens and turn.finish_reason != "length":
            self.ui.info(f"response reached {100 * used / max_tokens:.0f}% of max_tokens "
                         f"({fmt_tokens(used)} of {fmt_tokens(max_tokens)} tokens)")
        return turn

    def _partial_message(self, turn: Turn) -> dict[str, Any]:
        """The assistant message so far, for continuing it where it stopped."""
        inline = thinking.strip_think(turn.raw) != turn.raw  # the reasoning is inside the content
        content = turn.raw or turn.text
        msg: dict[str, Any] = {"role": "assistant", "content": content or None}
        if turn.reasoning and not inline:
            msg["reasoning_content"] = turn.reasoning
        return msg

    def _execute_tool(self, tc: ToolCall) -> None:
        tool = self.registry.get(tc.name)
        if tool is None:
            self.ui.tool_call(tc.name, "(unknown tool)")
            self._tool_message(tc, ToolResult(f"unknown tool {tc.name!r}; available: {', '.join(self.registry.names())}", is_error=True))
            return
        try:
            args = tc.parsed()
        except (ValueError, json.JSONDecodeError) as e:
            self.ui.tool_call(tc.name, "(bad arguments)")
            self._tool_message(tc, ToolResult(f"arguments are not a JSON object: {e}", is_error=True))
            return
        self.ui.tool_call(tc.name, tool.summary(args))
        allowed, reason = self.permissions.check(tool, args, self.ctx)
        if not allowed:
            result = ToolResult(f"permission denied ({reason}). Do not retry the same call; ask the user or take another approach.", is_error=True)
        else:
            t0 = time.time()
            try:
                result = tool.run(args, self.ctx)
            except Exception as e:  # a tool crash is information for the model, not a crash of the agent
                result = ToolResult(f"{tc.name} failed: {type(e).__name__}: {e}", is_error=True)
            result.content = truncate_middle(result.content, self.tool_output_limit)
            if time.time() - t0 > 30:
                self.ui.info(f"{tc.name} took {time.time() - t0:.0f}s")
        self.ui.tool_result(tc.name, result)
        self._tool_message(tc, result)

    def _tool_message(self, tc: ToolCall, result: ToolResult) -> None:
        content = f"error: {result.content}" if result.is_error and not result.content.startswith("error") else result.content
        self._record({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": content or "(empty)"})

    # ---- context management -------------------------------------------------
    def fit_tools(self) -> list[dict[str, Any]] | None:
        """The tool schemas this request carries, trimmed when they alone would
        not fit under the window.

        Compaction shrinks the conversation but never the tools, so a wide tool
        surface on a narrow window (frank switch to a small model) overflows no
        matter what the history does: the request stays oversized after every
        compaction. Kept smallest first, deterministically, so the big niche
        schemas are the first to go. Cached, so the compaction summary request
        carries the same surface the serving request does (the server has that
        prefix cached)."""
        schemas = self.registry.schemas()
        if not schemas:
            self._schemas = None
            self._tool_chars = 0
            return None
        sizes = [len(json.dumps(s, ensure_ascii=False)) for s in schemas]
        # budget in characters: what is left for the tools after a hard compaction
        # (the floor) and under the compaction threshold, with the JSON slack the
        # tokenizer adds over CHARS_PER_TOKEN
        budget = int((self.settings.compact_threshold * self.context_window - COMPACT_FLOOR_TOKENS)
                     * CHARS_PER_TOKEN / JSON_SLACK)
        keep: list[dict[str, Any]] = []
        chars = 0
        for i in sorted(range(len(sizes)), key=lambda i: (sizes[i], i)):
            if keep and chars + sizes[i] > budget:
                break
            keep.append(schemas[i])
            chars += sizes[i]
        self._schemas = keep
        self._tool_chars = chars
        dropped = len(schemas) - len(keep)
        if dropped and dropped != self._tool_trimmed:
            self._tool_trimmed = dropped
            self.ui.warn(f"trimmed {dropped} of {len(schemas)} tool schemas to fit the {self.context_window}-token window")
        return keep or None

    def estimate_tokens(self) -> int:
        return int((sum(len(json.dumps(m, ensure_ascii=False)) for m in self.messages) + self._tool_chars) / CHARS_PER_TOKEN)

    def tokens_used(self) -> int:
        if self.last_usage:
            return self.last_usage.get("prompt_tokens", 0) + self.last_usage.get("completion_tokens", 0)
        return self.estimate_tokens()

    def maybe_compact(self) -> None:
        self.fit_tools()  # every request carries the tools; the estimate says so
        if len(self.messages) <= self._floor + 2:
            return  # nothing new since the last compaction (or the session just started)
        if self.tokens_used() > self.settings.compact_threshold * self.context_window:
            self.compact()

    def transcript(self, limit_chars: int) -> str:
        """Plain-text rendering of the conversation, most recent part kept within limit_chars."""
        parts: list[str] = []
        for m in self.messages[1:]:
            role = m.get("role")
            if role == "user":
                parts.append(f"[user]\n{m.get('content', '')}")
            elif role == "assistant":
                if text := thinking.strip_think(m.get("content") or "").strip():
                    parts.append(f"[assistant]\n{text}")
                for tc in m.get("tool_calls") or []:
                    parts.append(f"[tool call] {tc['function']['name']} {tc['function'].get('arguments', '')[:2000]}")
            elif role == "tool":
                parts.append(f"[tool result {m.get('name', '')}]\n{str(m.get('content', ''))[:4000]}")
        text = "\n\n".join(parts)
        if len(text) > limit_chars:
            text = "[... earlier part of the transcript dropped ...]\n\n" + text[-limit_chars:]
        return text

    def compact(self, hard: bool = False) -> None:
        self.fit_tools()
        used = self.tokens_used()
        pct = 100 * used / self.context_window if self.context_window else 0
        self.ui.info(f"compacting context at {pct:.0f}% of the window ({fmt_tokens(used)}/{fmt_tokens(self.context_window)} tokens)")
        self.ui.phase("compacting the conversation")
        # a longer window earns a longer summary: 800 words at 128k, 6400 at 1M
        out_tokens = max(2048, min(16384, self.context_window // 64))
        brief = prompts.load("compact").format(words=out_tokens * 800 // 2048)
        summary = ""
        if not hard:
            # Ask at the end of the real conversation, tools and all: the server has that
            # prefix cached, so the summary costs seconds instead of a refill of the window.
            try:
                summary = self.client.complete([*self.messages, {"role": "user", "content": brief}], max_tokens=out_tokens + 4096, tools=self._schemas or None)
            except ContextOverflow:
                pass
        if not summary:
            budget = int(self.context_window * CHARS_PER_TOKEN * (0.35 if hard else 0.6))
            request = [
                {"role": "system", "content": "You write continuation summaries for a coding agent."},
                {"role": "user", "content": f"Transcript:\n\n{self.transcript(budget)}\n\n{brief}"},
            ]
            try:
                summary = self.client.complete(request, max_tokens=out_tokens + 4096)
            except ContextOverflow:
                pass
        if not summary:
            summary = self.transcript(int(self.context_window * CHARS_PER_TOKEN * 0.25))
        last_role = self.messages[-1].get("role")
        pending = [self.messages[-1]] if last_role == "user" else []
        self.messages = [
            self.messages[0],
            {"role": "user", "content": COMPACT_NOTE + summary},
            {"role": "assistant", "content": "Understood. Continuing from the summary."},
            *pending,
        ]
        if last_role == "tool":  # compacted in the middle of a turn
            self.messages.append({"role": "user", "content": "Continue the task described in the summary from its next step."})
        # The server reads everything again after this anyway, so pick up any instruction file
        # edited during the session (CLAUDE.md and the rest) at no extra cost.
        self.refresh_system_prompt()
        if self.session:
            self.session.append({"type": "compacted"})
            for m in self.messages[1:]:
                self.session.add_message(m)
        self.last_usage = {}
        self._floor = len(self.messages)
        self.ui.info(f"compacted to about {self.estimate_tokens()} tokens")

    def reset(self) -> None:
        self.messages = [self.messages[0]]
        self.refresh_system_prompt()
        self.last_usage = {}
        self._floor = 1
        self.ctx.state.clear()

