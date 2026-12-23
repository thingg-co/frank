"""`frank start|stop|restart|switch|status|list|pull|logs|install|serve`.

The control plane, in one command. One model serves at a time on the Spark;
users reach it in a terminal (`frank` in a project folder) or through the
chat page. These commands run wherever the tree is, most often on the Spark
itself (`ssh omega.local frank status` from elsewhere).
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import httpx

from . import comfy, server

CONTROL_CMDS = ("start", "stop", "restart", "switch", "status", "list", "pull", "image", "video", "3d", "logs", "install", "serve")
_PAGES = {"c": "chat", "chat": "chat"}


def _config():
    return server.config()


def _unit_of_current() -> str | None:
    prof = server.current()
    return server.unit_for(prof) if prof else None


def cmd_list() -> int:
    """Installed models only. A profile whose weights are not on disk is not a
    choice you can make; frank pull adds it to the list."""
    cfg = _config()
    profs = server.profiles(cfg)
    cur = server.current(cfg)
    if not profs:
        print("no profiles under config/models, config/vllm or config/comfy")
        return 0
    have = [p for p in profs if p["downloaded"]]
    missing = len(profs) - len(have)
    if not have:
        print("no profile has its weights on disk; frank pull KEY downloads them")
        return 0
    print(f"{'':<2} {'backend':<6} {'key':<32} {'kind':<6} title")
    for p in have:
        mark = "→" if cur and cur["key"] == p["key"] and cur["backend"] == p["backend"] else " "
        print(f"{mark}  {p['backend']:<6} {p['key']:<32} {p['kind']:<6} {p['title']}{' - ' + p['detail'] if p.get('detail') else ''}")
    if missing:
        print(f"\n{missing} profile{'' if missing == 1 else 's'} under config/ still need weights: frank pull KEY")
    print("frank switch KEY  switches (stopping whatever serves now)")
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


def _cmd_generate(kind: str, args: list[str]) -> int:
    """Switch to a comfy profile, generate, and put back whatever served before.
    A failed switch reverts inside server.switch; a failed generation still
    switches back here, so the session always gets its chat model again."""
    ap = argparse.ArgumentParser(prog=f"frank {kind}", description=f"generate a {kind}, then switch back to the chat model")
    ap.add_argument("prompt", nargs="*" if kind == "3d" else "+", help="what to generate")
    ap.add_argument("--profile", help=f"the comfy {kind} profile to use (default: the downloaded one)")
    ap.add_argument("--out", help="file to write (default: ./<kind>-<seed>.<ext>)")
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--frames", type=int, help="video: frame count, 4n+1 (default 81)")
    ap.add_argument("--fps", type=int, help="video: frames per second (default 16)")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--cfg", type=float, dest="cfg_scale")
    ap.add_argument("--shift", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--negative", default="", help="what to avoid")
    ap.add_argument("-i", "--input", help="3d: input image for image-to-3D")
    a = ap.parse_args(args)
    if kind == "3d" and not a.input:
        print("error: frank 3d needs an input image: --input PATH", file=sys.stderr)
        return 2

    cfg = server.config()
    profs = [p for p in server.profiles(cfg) if p["backend"] == "comfy" and p["kind"] == kind]
    prof = next((p for p in profs if p["key"] == a.profile), None) if a.profile else next((p for p in profs if p["downloaded"]), None)
    if prof is None:
        print(f"unknown {kind} profile {a.profile!r}; frank list shows them" if a.profile else
              f"no {kind} profile is downloaded yet; frank list shows them and frank pull fetches one", file=sys.stderr)
        return 2
    if not prof["downloaded"]:
        print(f"{prof['key']} is not downloaded yet; run: frank pull {prof['key']}", file=sys.stderr)
        return 2

    prompt, prev = " ".join(a.prompt), server.current(cfg)
    paths, code, switched_in = [], 0, False
    server.begin_generating(prof["key"], prev["key"] if prev and prev["backend"] != "comfy" else None, cfg)
    try:
        server.switch(prof["key"], cfg=cfg)
        switched_in = True
        print(f"switched to {prof['backend']}/{prof['key']} on :{server.port_for(prof, cfg)}", flush=True)
        paths = comfy.generate(prof, prompt, cfg=cfg, width=a.width, height=a.height, frames=a.frames, fps=a.fps,
                               steps=a.steps, cfg_scale=a.cfg_scale, shift=a.shift, negative=a.negative,
                               seed=a.seed, input_image=Path(a.input) if a.input else None,
                               out=Path(a.out) if a.out else None)
    except (RuntimeError, OSError, httpx.HTTPError) as e:
        print(f"error: {e}", file=sys.stderr)
        code = 1
    for p in paths:
        print(p)
    if switched_in and prev and prev["backend"] != "comfy":
        print(f"switching back to {prev['backend']}/{prev['key']}", flush=True)
        try:
            back = server.switch(prev["key"], cfg=cfg)
        except RuntimeError as e:
            print(f"error: the {kind} finished but the switch back failed: {e}", file=sys.stderr)
            server.end_generating(cfg)
            return 1
        print(f"{back['backend']}/{back['key']} is serving again on :{server.port_for(back, cfg)}")
    server.end_generating(cfg)
    return code


def cmd_image(args: list[str]) -> int:
    return _cmd_generate("image", args)


def cmd_video(args: list[str]) -> int:
    return _cmd_generate("video", args)


def cmd_3d(args: list[str]) -> int:
    return _cmd_generate("3d", args)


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
    if cmd == "image":
        return cmd_image(args)
    if cmd == "video":
        return cmd_video(args)
    if cmd == "3d":
        return cmd_3d(args)
    if cmd == "logs":
        return cmd_logs(args)
    if cmd == "install":
        return cmd_install()
    if cmd == "serve":
        return cmd_serve(args)
    print(f"unknown command {cmd}", file=sys.stderr)
    return 2
