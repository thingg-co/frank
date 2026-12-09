"""`frank start|stop|restart|switch|status|list|pull|logs|install|serve`.

The control plane, in one command. One model serves at a time on the Spark;
users reach it in a terminal (`frank` in a project folder) or through the
chat page. These commands run wherever the tree is, most often on the Spark
itself (`ssh omega.local frank status` from elsewhere).
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from . import server

CONTROL_CMDS = ("start", "stop", "restart", "switch", "status", "list", "pull", "logs", "install", "serve")
_PAGES = {"c": "chat", "chat": "chat"}


def _config():
    return server.config()


def _unit_of_current() -> str | None:
    prof = server.current()
    return server.unit_for(prof) if prof else None


def cmd_list() -> int:
    cfg = _config()
    profs = server.profiles(cfg)
    cur = server.current(cfg)
    if not profs:
        print("no profiles under config/models, config/vllm or config/comfy")
        return 0
    print(f"{'':<2} {'backend':<6} {'key':<32} {'kind':<6} {'weights':<9} title")
    for p in profs:
        mark = "→" if cur and cur["key"] == p["key"] and cur["backend"] == p["backend"] else " "
        state = "yes" if p["downloaded"] else "no"
        print(f"{mark}  {p['backend']:<6} {p['key']:<32} {p['kind']:<6} {state:<9} {p['title']}{' — ' + p['detail'] if p.get('detail') else ''}")
    print("\nfrank switch KEY  switches (stopping whatever serves now); frank pull KEY downloads weights")
    return 0


def cmd_status() -> int:
    server.print_status()
    return 0


def cmd_stop(args: list[str]) -> int:
    what = args[0] if args else "model"
    if what in ("all", "model", "chat"):
        units = []
        if what in ("all", "model"):
            unit = _unit_of_current()
            if unit:
                units.append(unit)
        if what in ("all", "chat"):
            units.append("frank-chat")
        for u in units:
            server.stop(u)
            print(f"stopped {u}")
        if not units:
            print("nothing is running")
        return 0
    print(f"usage: frank stop [model|chat|all]", file=sys.stderr)
    return 2


def cmd_restart() -> int:
    unit = _unit_of_current()
    if unit is None:
        print("no model is serving; frank start to pick one", file=sys.stderr)
        return 2
    server.restart(unit)
    prof = server.current()
    if prof and server.wait_healthy(prof, 1800, watch_unit=unit):
        print(f"healthy on :{server.port_for(prof)}")
        return 0
    print(f"not healthy after 30 min; check: frank logs {unit}", file=sys.stderr)
    return 1


def cmd_switch(args: list[str]) -> int:
    if not args:
        print("usage: frank switch KEY [long]", file=sys.stderr)
        return 2
    key, long = args[0], args[1] if len(args) > 1 else None
    try:
        prof = server.switch(key, long)
    except (RuntimeError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"{prof['backend']}/{prof['key']} serving on :{server.port_for(prof)}")
    return 0


def cmd_pull(args: list[str]) -> int:
    if not args:
        print("usage: frank pull KEY", file=sys.stderr)
        return 2
    try:
        server.pull(args[0])
    except (RuntimeError, subprocess.CalledProcessError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def cmd_logs(args: list[str]) -> int:
    unit = args[0] if args else (_unit_of_current() or "llama-server")
    known = ("llama-server", "vllm", "comfy", "frank-chat")
    if unit not in known:
        print(f"unit must be one of {', '.join(known)}", file=sys.stderr)
        return 2
    os.execvp("journalctl", ["journalctl", "--user", "-u", f"{unit}.service", "-f", "-n", "100"])


def cmd_install() -> int:
    server.install_units()
    print("frank install: units written; the model servers start by hand, the chat page at boot")
    return 0


def cmd_serve(args: list[str]) -> int:
    if not args:
        print("usage: frank serve llama|vllm|comfy [KEY]", file=sys.stderr)
        return 2
    return server.serve(args[0], args[1] if len(args) > 1 else None)


def _picker() -> int:
    """frank start with no arguments: choose what to run, from a numbered list."""
    cfg = _config()
    profs = [p for p in server.profiles(cfg) if p["downloaded"]]
    cur = server.current(cfg)
    chat_up = server.unit_state("frank-chat")
    mem = server.mem_available_gb()
    print(f"{mem} of {server.mem_total_gb()} GB free; a model must leave {cfg['SAFETY_GB']} GB free once loaded")
    rows = []
    for i, p in enumerate(sorted(profs, key=lambda p: p["title"].lower()), 1):
        mark = "  (running)" if cur and cur["key"] == p["key"] and cur["backend"] == p["backend"] else ""
        print(f"  {i:>2}  {p['title']:<38} {p['backend']:<6} {p['kind']:<6} {p['min_free_gb']} GB{mark}")
        rows.append(p)
    print(f"   c  chat page (frank --web), :8089{'  (running)' if chat_up == 'active' else ''}")
    if not rows and chat_up != "active":
        print("no model is downloaded; frank pull KEY first")
    reply = input("Start which? number, c, or nothing: ").strip().lower() if sys.stdin.isatty() else ""
    if not reply:
        return 0
    for token in reply.replace(",", " ").split():
        if token in _PAGES:
            server.start("frank-chat")
            print("started frank-chat (the chat page)")
        elif token.isdigit() and 1 <= int(token) <= len(rows):
            prof = rows[int(token) - 1]
            try:
                server.switch(prof["key"])
            except (RuntimeError, ValueError) as e:
                print(f"error: {e}", file=sys.stderr)
                return 1
            print(f"{prof['backend']}/{prof['key']} serving on :{server.port_for(prof)}")
        else:
            print(f"{token!r} is not on the list", file=sys.stderr)
            return 2
    return 0


def cmd_start(args: list[str]) -> int:
    cfg = _config()
    tokens = args
    if not tokens:
        return _picker()
    for token in tokens:
        if token in _PAGES:
            server.start("frank-chat")
            print("started frank-chat (the chat page)")
            continue
        prof = server.profile(token, cfg)
        if prof is None:
            print(f"unknown profile {token!r}; frank list shows them", file=sys.stderr)
            return 2
        try:
            server.switch(token)
        except (RuntimeError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(f"{prof['backend']}/{prof['key']} serving on :{server.port_for(prof, cfg)}")
    return 0


def run(argv: list[str]) -> int:
    cmd, args = argv[0], argv[1:]
    if cmd == "start":
        return cmd_start(args)
    if cmd == "stop":
        return cmd_stop(args)
    if cmd == "restart":
        return cmd_restart()
    if cmd == "switch":
        return cmd_switch(args)
    if cmd == "status":
        return cmd_status()
    if cmd == "list":
        return cmd_list()
    if cmd == "pull":
        return cmd_pull(args)
    if cmd == "logs":
        return cmd_logs(args)
    if cmd == "install":
        return cmd_install()
    if cmd == "serve":
        return cmd_serve(args)
    print(f"unknown command {cmd}", file=sys.stderr)
    return 2
