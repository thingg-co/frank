"""The control surface, served by the chat app as its settings section.

What is running, switching profile and context length, starting and stopping
services, pulling weights, the checks, and the command that points Claude
Code or frank at this box. The chat app serves it at /control and
/api/control/*, and `frank switch` and the page's buttons end up at the same
functions.

No login. Anyone who can reach the port can use it, and it shows the API key.
Every action is one of the fixed commands in build_action; arguments are
checked against the profile files before anything runs.
"""

from __future__ import annotations

import fnmatch
import gzip
import hashlib
import io
import ipaddress
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

from . import __version__
from . import server

ROOT = server.root  # resolves the tree at call time
KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
LOG_UNITS = ("vllm", "llama-server", "comfy", "frank-chat")
HF_VALUE_FLAGS = ("--repo-type", "--token", "--revision", "--include", "--exclude", "--local-dir", "--cache-dir", "--download-mode", "--max-workers", "--exclude-from")


def cli(*args: str) -> list[str]:
    """Run a frank subcommand in this process's venv, for the job runner."""
    return [sys.executable, "-m", "frank_local.cli", *args]


# ---- the agent as an installable archive ------------------------------------

_archive = {"sig": None, "data": b"", "path": "", "version": ""}


def frank_archive() -> dict:
    """The agent as a source archive pip and uv can install from a URL. Rebuilt when a file changes.

    The path carries a hash of the content, so a client's cache is good until the code changes.
    """
    agent = ROOT() / "agent"
    files = [agent / "pyproject.toml", agent / "README.md", *sorted((agent / "frank_local").rglob("*"))]
    files = [f for f in files if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc"]
    if not files or not files[0].is_file():
        return {"path": "", "data": b"", "version": ""}
    sig = tuple((str(f), f.stat().st_mtime_ns, f.stat().st_size) for f in files)
    if sig != _archive["sig"]:
        m = re.search(r'^version\s*=\s*"([^"]+)"', files[0].read_text(), re.M)
        version = m.group(1) if m else "0"
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode="w") as tar:
            for f in files:
                data = f.read_bytes()
                info = tarfile.TarInfo(f"frank_local-{version}/{f.relative_to(agent)}")
                info.size, info.mode, info.mtime = len(data), 0o644, 0
                tar.addfile(info, io.BytesIO(data))
        data = gzip.compress(raw.getvalue(), mtime=0)
        _archive.update(sig=sig, data=data, version=version,
                        path=f"/dist/{hashlib.sha256(data).hexdigest()[:10]}/frank_local-{version}.tar.gz")
    return _archive


def hosts() -> list:
    """Names and addresses this machine answers to, for the commands on the page."""
    me = os.uname().nodename.split(".")[0]
    out = [{"host": f"{me}.local", "note": "LAN"}, {"host": me, "note": "Tailscale, or your own DNS"}]
    try:
        ips = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=5).stdout.split()
    except (OSError, subprocess.TimeoutExpired):
        ips = []
    for ip in ips:
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            continue
        if addr.version != 4 or ip.startswith("172.17."):  # skip IPv6 and the docker bridge
            continue
        out.append({"host": ip, "note": "Tailscale" if addr in ipaddress.ip_network("100.64.0.0/10") else "LAN"})
    return out


# ---- download progress -------------------------------------------------------

LISTINGS: dict = {}  # repo -> [(path, size, sha256 or None)], or (None, time of the failed lookup)
SAMPLES: dict = {}   # profile id -> [(time, bytes)], for the rate
LIVE: dict = {}      # profile id -> its entry as last shown while its pull ran
ENDED: dict = {}     # profile id -> the last entry of a pull that finished or stopped, until cleared
CLEARED: set = set()  # finished entries hidden by Clear while their script works on other pulls
_dl_lock = threading.Lock()
_listing: set = set()  # repos whose listing is being fetched


def run(cmd: list, timeout: float = 4) -> str:
    try:
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout).stdout.decode("utf-8", "replace")
    except (OSError, subprocess.TimeoutExpired):
        return ""


def fetch_listing(repo: str) -> None:
    """The repo's files as (path, size, sha256), from the HF tree listing. Fetched in the
    background because a download can slow the line enough to stall the page."""
    try:
        import urllib.request
        url = f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true"
        with urllib.request.urlopen(url, timeout=20) as r:
            items = json.load(r)
        files = [(i["path"], i.get("size", 0), i.get("sha256")) for i in items if i.get("type") == "file"]
        LISTINGS[repo] = files or []
    except Exception:
        LISTINGS[repo] = (None, time.time())
    finally:
        _listing.discard(repo)


def repo_files(repo: str):
    """The repo's files as (path, size, sha256). None until it is in."""
    hit = LISTINGS.get(repo)
    if isinstance(hit, list):
        return hit
    if repo and repo not in _listing and not (isinstance(hit, tuple) and time.time() - hit[1] < 120):
        _listing.add(repo)
        threading.Thread(target=fetch_listing, args=(repo,), daemon=True).start()
    return None


def picked(files: list, pats) -> list:
    if not pats:
        return files
    return [f for f in files if any(fnmatch.fnmatch(f[0].split("/")[-1], p) for p in pats)]


def hf_pulls(ps: str) -> list:
    """(repo, patterns) for every hf download running. No patterns means the whole repo."""
    out = []
    for m in re.finditer(r"\bhf download (\S+)(.*)$", ps, re.M):
        words, names, inc, i = m.group(2).split(), [], [], 0
        while i < len(words):
            w = words[i]
            if w == "--include":
                inc += words[i + 1:i + 2]
                i += 2
            elif w.startswith("--include="):
                inc.append(w.split("=", 1)[1])
                i += 1
            else:
                if not w.startswith("-"):
                    names.append(w)
                i += 2 if w in HF_VALUE_FLAGS else 1
        out.append((m.group(1), names or inc))  # given file names, hf ignores --include
    return out


def overlaps(repo: str, mine, theirs) -> bool:
    """Whether a pull of the patterns `theirs` fetches any file of `mine`. Empty means the whole repo."""
    if not mine or not theirs or set(mine) & set(theirs):
        return True
    files = repo_files(repo)
    return bool(files) and bool({f[0] for f in picked(files, mine)} & {f[0] for f in picked(files, theirs)})


NET: list = []  # [(time, bytes received on all interfaces but loopback)]


def net_rate():
    """Bytes per second arriving over the network, averaged over the last minute. None off Linux."""
    try:
        rows = Path("/proc/net/dev").read_text().splitlines()[2:]
        total = sum(int(r.split(":")[1].split()[0]) for r in rows if not r.strip().startswith("lo:"))
    except (OSError, ValueError, IndexError):
        return None
    now = time.time()
    if not NET or now - NET[-1][0] >= 2:
        NET.append((now, total))
    del NET[:-40]
    old = next((n for n in NET if now - n[0] <= 60), NET[0])
    return (total - old[1]) / (now - old[0]) if now - old[0] >= 4 else None


def bytes_on_disk(files) -> int:
    n, seen = 0, set()
    for f in files:
        try:
            st = f.stat()
        except OSError:
            continue
        if (st.st_dev, st.st_ino) in seen:
            continue
        seen.add((st.st_dev, st.st_ino))
        n += min(st.st_size, st.st_blocks * 512) if f.name.endswith(".incomplete") else st.st_size
    return n


def progress(p: dict, models: Path) -> tuple:
    """(bytes on disk, bytes in all) of the files a profile's pull fetches. The total is None if unknown."""
    if p["backend"] == "vllm" and p.get("own_dir"):  # a runner that downloads into models/<key>
        d, files = models / p["key"], repo_files(p["repo"])
        return (bytes_on_disk([*d.rglob("*.safetensors"), *d.rglob("*.incomplete")]) if d.is_dir() else 0,
                sum(f[1] for f in files if f[0].endswith(".safetensors")) if files else None)
    if p["backend"] == "vllm":
        done, total = 0, 0
        for repo in [p["repo"], *p["extra_repos"]]:
            blobs = models / "hf-cache" / "hub" / ("models--" + repo.replace("/", "--")) / "blobs"
            files = repo_files(repo)
            done += bytes_on_disk(blobs.iterdir()) if blobs.is_dir() else 0
            total = total + sum(f[1] for f in files) if files and total is not None else None
        return done, total
    if p["backend"] == "comfy":  # one file per subdir of models/comfy/<key>
        done, total = 0, 0
        for sub, repo, pat in p.get("comfy_files") or []:
            d = models / "comfy" / p["key"] / sub
            files = repo_files(repo)
            done += bytes_on_disk([*d.rglob("*.safetensors"), *d.rglob("*.gguf"), *d.rglob("*.incomplete")]) if d.is_dir() else 0
            total = total + sum(f[1] for f in picked(files, [pat])) if files else None
        return done, total
    # Profiles can share a folder (MODEL_DIR), so only this one's files count. hf writes a file as
    # .cache/huggingface/download/<name hash>.<sha256>.<n>.incomplete and moves it in when done.
    d, files = models / p["dir"], repo_files(p["repo"])
    if not d.is_dir():
        return 0, sum(f[1] for f in picked(files, p["include"])) if files else None
    parts = list((d / ".cache").rglob("*.incomplete"))
    if files is None:  # no listing yet: this profile's GGUFs, and every part-file in the folder
        return bytes_on_disk([g for g in d.rglob("*.gguf") if picked([(g.relative_to(d).as_posix(),)], p["include"])] + parts), None
    mine = picked(files, p["include"])
    todo = {f[2] for f in mine if f[2] and not (d / f[0]).exists()}
    newest: dict = {}
    for x in parts:
        oid = x.name.split(".")[1]
        try:
            t = x.stat().st_mtime
        except OSError:
            continue
        if oid in todo and t > newest.get(oid, (0, None))[0]:
            newest[oid] = (t, x)
    return bytes_on_disk([d / f[0] for f in mine] + [x for _, x in newest.values()]), sum(f[1] for f in mine)


def downloads(profs: list, env: dict) -> list:
    """One entry per pull that is running or waiting to run, then the ones that ended, until cleared."""
    with _dl_lock:
        ps = run(["ps", "-eo", "args"])
        models, now, net = Path(env["MODELS_DIR"]), time.time(), net_rate()
        pulls = hf_pulls(ps)

        def fetching(repo: str, pats=()) -> bool:
            return any(r == repo and overlaps(repo, pats, theirs) for r, theirs in pulls)

        def ident(p: dict) -> str:
            return p["backend"] + "/" + p["key"]

        for p in profs:
            if p["backend"] == "llama":
                p["downloading"] = fetching(p["repo"], p.get("include", []))
            elif p["backend"] == "comfy":
                p["downloading"] = any(fetching(r, [pat]) for _, r, pat in p.get("comfy_files", []))
            else:
                p["downloading"] = any(fetching(r) for r in [p["repo"], *p.get("extra_repos", [])])
        named = {ident(p) for p in profs if re.search(
            rf"\bfrank_local\.cli pull(?: [\w.-]+)* {re.escape(p['key'])}(?:\s|$)", ps, re.M)}
        scripted = {p["repo"] for p in profs if ident(p) in named}
        shown = [p for p in profs if ident(p) in named or (p["downloading"] and p["repo"] not in scripted)]
        busy = sum(1 for p in shown if p["downloading"])
        live = {}
        for p in shown:
            k = ident(p)
            done, total = progress(p, models)
            hist = SAMPLES.setdefault(k, [])
            if not hist or now - hist[-1][0] >= 5:
                hist.append((now, done))
            del hist[:-150]
            # Bytes land in bursts, so average over up to ten minutes or the finish time jumps around.
            old = next((h for h in hist if now - h[0] <= 600), hist[0])
            rate = (done - old[1]) / (now - old[0]) if now - old[0] >= 30 else None
            full = bool(total) and done >= total
            if p["downloading"]:
                state = "finishing" if full else "downloading"
            else:
                state = "done" if full or (total is None and p["downloaded"]) else "queued"
            # The downloader holds data in memory and writes files out in bursts, so bytes on disk
            # stand still for minutes and then jump. The network counter shows what is really
            # arriving, so it wins when there is one.
            if state == "downloading" and net:
                rate = net / max(1, busy)  # the link is shared
            if state != "downloading":
                rate = None
            live[k] = {
                "key": p["key"], "backend": p["backend"], "state": state, "done": done, "total": total, "rate": rate,
                "eta": now + (total - done) / rate if rate and rate > 1e5 and total else None,
                "moved": state == "downloading" or LIVE.get(k, {}).get("moved", False),
            }
        for k, e in LIVE.items():
            if k in live or not e["moved"] or k in CLEARED:
                continue
            p = next((q for q in profs if ident(q) == k), None)
            done, total = progress(p, models) if p else (e["done"], e["total"])
            ok = done >= total if total else bool(p and p["downloaded"])
            ENDED[k] = {**e, "state": "done" if ok else "stopped", "done": done, "total": total, "rate": None, "eta": None, "ended": now}
        for k in live:
            ENDED.pop(k, None)  # pulled again
        for k in [k for k in SAMPLES if k not in live]:
            del SAMPLES[k]
        LIVE.clear()
        LIVE.update(live)
        CLEARED.intersection_update(k for k, e in live.items() if e["state"] == "done")
        return [e for k, e in live.items() if k not in CLEARED] + list(ENDED.values())


def clear_downloads() -> None:
    """Forget the pulls that ended, and hide finished ones whose script is still busy with others."""
    with _dl_lock:
        ENDED.clear()
        CLEARED.update(k for k, e in LIVE.items() if e["state"] == "done")
    _snap["t"] = 0.0  # the next push shows it


# ---- measured results --------------------------------------------------------

def reach(recall: list, slack: int = 0) -> int:
    """The largest prompt that came back exact, with every smaller size exact as well. With
    slack, each size may miss that many codes."""
    best = 0
    for r in sorted(recall, key=lambda r: r.get("tokens", 0)):
        if not r.get("of") or r.get("right", 0) < r["of"] - slack:
            break
        best = r["tokens"]
    return best


def band(tokens: int) -> int:
    """A prompt size to the nearest 50k, for ranking."""
    return round(tokens / 50_000)


def results() -> dict:
    """Every measured model, best first, as the README's table. run/results.jsonl holds the runs."""
    base = {}
    try:
        base = json.loads((ROOT() / "docs" / "results.json").read_text())
    except (OSError, ValueError):
        pass
    by_label = {m["label"]: m for m in base.get("models", []) if m.get("label")}
    checkers = {m["label"]: m for m in base.get("checkers", []) if m.get("label")}
    try:
        lines = (ROOT() / "run" / "results.jsonl").read_text().splitlines()
    except OSError:
        lines = []
    for line in lines:
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if isinstance(m, dict) and m.get("kind") == "bench" and m.get("label"):
            if m.get("recall"):  # a run that measured no prompt size does not replace one that did
                by_label[m["label"]] = m
        elif isinstance(m, dict) and m.get("kind") == "checker" and m.get("label"):
            checkers[m["label"]] = m
    models = []
    for m in by_label.values():
        rec = [r for r in m.get("recall") or [] if isinstance(r, dict)]
        if not rec:
            continue
        right, of = sum(r.get("right", 0) for r in rec), sum(r.get("of", 0) for r in rec)
        models.append({**m, "recall": sorted(rec, key=lambda r: r.get("tokens", 0)), "reach": reach(rec), "near": reach(rec, 1),
                       "right": right, "of": of})
    models.sort(key=lambda m: (-band(m["reach"]), -band(m["near"]), -(m["right"] / m["of"] if m["of"] else 0),
                               -(m.get("decode_tps") or 0)))
    return {"updated": base.get("updated"), "machine": base.get("machine"), "test": base.get("test"), "models": models,
            "checkers": list(checkers.values())}


def bake_state():
    """What spark/bake.sh is measuring, from run/bake.state."""
    try:
        item, pos, since = (ROOT() / "run" / "bake.state").read_text().split()[:3]
        return {"item": item, "position": pos, "since": int(since)}
    except (OSError, ValueError):
        return None


# ---- jobs: one fixed command at a time, output to logs/control-job.log -------

class Jobs:
    def __init__(self):
        self.lock = threading.Lock()
        self.name = ""
        self.proc = None
        self.started = 0.0
        self.log = ROOT() / "logs" / "control-job.log"

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, name: str, argv: list[str], env: dict | None = None) -> None:
        with self.lock:
            if self.running():
                raise RuntimeError(f"busy: {self.name} is still running")
            self.log.parent.mkdir(parents=True, exist_ok=True)
            fh = open(self.log, "wb")
            fh.write(f"[{time.strftime('%H:%M:%S')}] {name}\n".encode())
            fh.flush()
            self.proc = subprocess.Popen(argv, cwd=ROOT(), stdin=subprocess.DEVNULL, stdout=fh,
                                         stderr=subprocess.STDOUT, start_new_session=True, env=env)
            fh.close()
            self.name, self.started = name, time.time()

    def cancel(self) -> None:
        if self.running():
            os.killpg(self.proc.pid, signal.SIGTERM)

    def state(self) -> dict:
        tail = ""
        if self.log.is_file():
            with open(self.log, "rb") as fh:
                fh.seek(max(0, self.log.stat().st_size - 12000))
                tail = re.sub(r"\x1b\[[0-9;]*m", "", fh.read().decode("utf-8", "replace"))
        return {
            "name": self.name, "running": self.running(), "started": self.started,
            "exit_code": None if self.proc is None or self.running() else self.proc.returncode, "log": tail,
        }


JOBS = Jobs()


def endpoint(port, key: str) -> dict:
    """What answers on a model port: the served ids and the context window."""
    info = {"port": int(port or 0), "up": False, "models": [], "context": None}
    if not info["port"]:
        return info
    base = f"http://127.0.0.1:{info['port']}"
    headers = {"Authorization": f"Bearer {key}"}
    try:
        import urllib.request
        with urllib.request.urlopen(urllib.request.Request(base + "/v1/models", headers=headers), timeout=1.5) as r:
            data = json.load(r).get("data", [])
        info["up"] = True
        info["models"] = [m.get("id") for m in data if m.get("id")]
        info["context"] = next((int(m.get("max_model_len") or m["context_length"]) for m in data
                                if m.get("max_model_len") or m.get("context_length")), None)
        if info["context"] is None:  # llama.cpp reports it elsewhere
            with urllib.request.urlopen(urllib.request.Request(base + "/props", headers=headers), timeout=1.5) as r:
                info["context"] = json.load(r).get("default_generation_settings", {}).get("n_ctx")
    except Exception:
        pass
    return info


def memory() -> dict:
    return {"total_gb": server.mem_total_gb(), "available_gb": server.mem_available_gb()}


def gpu() -> list:
    rows = run(["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name", "--format=csv,noheader"]).strip().splitlines()
    return [r.strip() for r in rows if "," in r]


def build_action(body: dict, env: dict) -> tuple:
    """(job name, argv) for a request, or ValueError. Every argument is checked here."""
    action = body.get("action")
    profs = server.profiles(env)
    known = {(p["backend"], p["key"]): p for p in profs}
    cur = server.current(env)

    if action in ("start", "stop", "restart"):
        target = body.get("target", "main")
        if target != "main":
            raise ValueError("one model serves at a time; there is no sidekick any more")
        unit = server.unit_for(cur) if cur else "llama-server"
        if action != "stop":
            return f"{action} {unit}", ["systemctl", "--user", action, f"{unit}.service"]
        return f"stop {unit}", ["systemctl", "--user", "stop", f"{unit}.service"]

    if action in ("switch", "pull"):
        backend, key = body.get("backend"), str(body.get("profile", ""))
        if not KEY_RE.match(key) or (backend, key) not in known:
            raise ValueError(f"unknown profile {backend}/{key}")
        prof = known[(backend, key)]
        if action == "pull":
            return f"pull {key}", cli("pull", key)
        if not prof["downloaded"]:
            raise ValueError(f"{key} is not downloaded yet; pull it first")
        long = to_int(body.get("long", 0))
        if long is None or long < 0:
            raise ValueError("long must be 0, 1 or a token count")
        if long and not prof.get("long_ctx"):
            raise ValueError(f"{key} has no extended context")
        if long > 1 and not (prof.get("ctx") and prof["ctx"] < long <= prof["long_ctx"]):
            raise ValueError(f"context for {key} must be between {prof.get('ctx')} and {prof.get('long_ctx')}")
        argv = cli("switch", key)
        env_v = dict(os.environ)
        if long:
            env_v["VLLM_LONG"] = str(long)
        return f"switch to {key}, long={long}", argv, env_v

    if action in ("smoke", "messages"):
        if cur is None or cur["backend"] == "comfy":
            raise ValueError("a chat model is not serving: switch to one first")
        port = env["PORT"]
        live = endpoint(port, env.get("API_KEY", ""))
        if not live["up"]:
            raise ValueError(f"the model is not serving on port {port} yet: its weights may still be downloading, or it has not been started")
        port = int(port)

    if action == "smoke":
        return f"tool-calling check", [sys.executable, "-I", str(ROOT() / "scripts" / "smoke-test.py"),
                                       "--base-url", f"http://127.0.0.1:{port}/v1", "--api-key", env.get("API_KEY", "")]

    if action == "messages":
        model = live["models"][0] if live["models"] else ""
        if not KEY_RE.match(model):
            raise ValueError("the server lists no usable model name")
        payload = json.dumps({"model": model, "max_tokens": 2048, "messages": [{"role": "user", "content": "Reply with the single word: ready"}]})
        return f"Claude endpoint check", [
            "curl", "-sS", "-m", "600", "-w", "\nHTTP %{http_code}\n", "-X", "POST",
            f"http://127.0.0.1:{port}/v1/messages", "-H", f"Authorization: Bearer {env.get('API_KEY', '')}",
            "-H", f"x-api-key: {env.get('API_KEY', '')}", "-H", "anthropic-version: 2023-06-01",
            "-H", "content-type: application/json", "-d", payload]

    raise ValueError(f"unknown action {action!r}")


def to_int(v, default=None):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def state() -> dict:
    env = server.config()
    key = env.get("API_KEY", "")
    profs = server.profiles(env)
    cur = server.current(env)
    unit = server.unit_for(cur) if cur else None
    main = None
    if cur and cur["backend"] == "comfy":
        port = int(env.get("COMFY_PORT") or 8188)
        main = {"unit": "comfy.service", "service": server.unit_state("comfy"),
                "up": server._fetch(f"http://127.0.0.1:{port}/system_stats"), "models": [f"comfy/{cur['key']}"], "context": None, "port": port}
    elif unit:
        main = {"unit": f"{unit}.service", "service": server.unit_state(unit), **endpoint(env["PORT"], key)}
    return {
        "host": os.uname().nodename,
        "downloads": downloads(profs, env),
        "hosts": hosts(),
        "frank": {"archive": frank_archive()["path"], "version": frank_archive()["version"]},
        "config": {
            "backend": env["BACKEND"], "vllm_profile": env.get("VLLM_PROFILE", ""), "vllm_long": to_int(env.get("VLLM_LONG"), 0),
            "model": env.get("MODEL", ""), "comfy_profile": env.get("COMFY_PROFILE", ""),
            "port": to_int(env.get("PORT"), 8080), "api_key": key,
        },
        "profiles": profs,
        "main": main,
        "current": {"backend": cur["backend"], "key": cur["key"], "title": cur["title"]} if cur else None,
        "memory": memory(),
        "gpu": gpu(),
        "job": JOBS.state(),
        "bake": bake_state(),
        "version": __version__,
    }


_snap = {"t": 0.0, "state": None}
_snap_lock = threading.Lock()


def snapshot() -> dict:
    """state(), computed at most once a second however many pages are open."""
    with _snap_lock:
        if time.time() - _snap["t"] >= 0.9:
            _snap["state"], _snap["t"] = state(), time.time()
        return _snap["state"]
