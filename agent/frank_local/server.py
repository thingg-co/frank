"""The control plane for the frank box: profiles, units, switching, pulls.

One model serves at a time on PORT. Everything the shell scripts used to do
lives here and `frank` exposes it:

    frank start|stop|restart|switch|status|list|pull|logs|install|serve

Three backends share the box, one at a time:

    llama   llama-server from GGUF profiles in config/models/
    vllm    NVIDIA's vLLM container, profiles in config/vllm/
    comfy   ComfyUI container for image and video generation, profiles in config/comfy/

The systemd user units exec `frank serve <backend>`; a switch stops the other
backends' units, writes config/spark.env, restarts the right unit and waits
until it answers. The panel imports this module and does the same.
"""

from __future__ import annotations

import fnmatch
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

# Path to the memory watcher script; the control plane sources it on start
MEMORY_WATCHER_PATH = "/home/alex/Development/frank/agent/frank_local/memory_watcher.sh"

_SPLIT = re.compile(r"(.*)-\d{5}-of-(\d{5})\.gguf$")
_UNITS = {
    "llama": "llama-server",
    "vllm": "vllm",
    "comfy": "comfy",
    "chat": "frank-chat",
}


def tree_root() -> Path | None:
    """The frank tree on this machine, if any."""
    if env := os.environ.get("FRANK_TREE"):
        p = Path(env).expanduser()
        if (p / "spark").is_dir() and (p / "config").is_dir():
            return p
        return None
    p = Path.home() / "Development" / "frank"
    return p if (p / "spark").is_dir() and (p / "config").is_dir() else None


def root() -> Path:
    """The frank tree, resolved at call time (FRANK_TREE or ~/Development/frank)."""
    r = tree_root()
    if r is None:
        raise RuntimeError("no frank tree (FRANK_TREE or ~/Development/frank)")
    return r


ROOT = tree_root()  # kept for imports that only read it; the functions below resolve the tree at call time


def read_env(path: Path) -> dict[str, str]:
    """KEY=VALUE lines of a profile or spark.env, without quotes and trailing comments."""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text().splitlines():
        m = re.match(r"^([A-Z_][A-Z0-9_]*)=(.*)$", line.strip())
        if not m:
            continue
        v = m.group(2).strip()
        if v[:1] in ("'", '"'):
            end = v.rfind(v[0])
            v = v[1:end] if end > 0 else v[1:]
        else:
            v = re.split(r"\s+#", v, maxsplit=1)[0].strip()
        out[m.group(1)] = v
    return out


def config() -> dict[str, str]:
    """config/spark.env with defaults, as a dict."""
    out = {
        "MODEL": "gpt-oss-120b",
        "PORT": "8080",
        "MODELS_DIR": str(root() / "models"),
        "LLAMA_DIR": str(root() / "llama.cpp"),
        "LOG_DIR": str(root() / "logs"),
        "RUN_DIR": str(root() / "run"),
        "SAFETY_GB": "10",
        "BACKEND": "llama",
        "COMFY_PORT": "8188",
    }
    if root() is not None:
        out.update(read_env(root() / "config" / "spark.env"))
    return out


def tools_path() -> str:
    """PATH with this tree's .tools first, the way common.sh set it."""
    parts = [str(root() / ".tools" / "bin"), "/usr/local/cuda/bin", os.path.expanduser("~/.local/bin"), os.environ.get("PATH", "")]
    return ":".join(p for p in parts if p)


def log(msg: str) -> None:
    print(f"\033[1;34m[{time.strftime('%H:%M:%S')}]\033[0m {msg}", file=sys.stderr, flush=True)


def warn(msg: str) -> None:
    print(f"\033[1;33mwarning:\033[0m {msg}", file=sys.stderr, flush=True)


# ---- memory -----------------------------------------------------------------

def mem_available_gb() -> int:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) // 1048576
    except OSError:
        pass
    return 0


def mem_total_gb() -> int:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                return int(line.split()[1]) // 1048576
    except OSError:
        pass
    return 0


def settled_mem_gb(want: int, secs: int = 300) -> int:
    """Available memory once it has stopped moving. A server that was just stopped gives its
    memory back over many seconds, and a model that started loading within seconds of the
    last one's exit stalled the Spark more than once. Waits until readings over 30 s stay
    within 1 GB of each other and reach `want` GB, for at most `secs` seconds. Returns the
    last reading; the caller checks it against what it asked for."""
    t, n = 0, 0
    lo = hi = now = mem_available_gb()
    while True:
        time.sleep(5)
        t += 5
        now = mem_available_gb()
        if (now - lo) > 1 or (hi - now) > 1:
            lo = hi = now
            n = 0
        else:
            lo = min(lo, now)
            hi = max(hi, now)
            n += 1
        if n >= 6 and now >= want:
            return now
        if t >= secs:
            return now


def check_margin(unit: str) -> bool:
    """Stop `unit` if, once it answers, less than SAFETY_GB stays free."""
    left = settled_mem_gb(0, 120)
    if left < int(config()["SAFETY_GB"]):
        stop(unit)
        warn(f"only {left} GB free with the model loaded, under the {config()['SAFETY_GB']} GB margin (SAFETY_GB); stopped {unit}")
        return False
    log(f"{left} GB free with the model loaded (margin {config()['SAFETY_GB']} GB)")
    return True


# ---- units ------------------------------------------------------------------

def unit_state(unit: str) -> str:
    try:
        out = subprocess.run(["systemctl", "--user", "is-active", f"{unit}.service"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip().splitlines()[-1] if out.stdout.strip() else "unknown"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def switching(cfg: dict | None = None) -> bool:
    """True while the selected profile's unit is starting or stopping. A dead
    endpoint then means a planned model switch, not an outage: sessions should
    wait for the server rather than fail the turn."""
    prof = current(cfg)
    if prof is None:
        return False
    return unit_state(unit_for(prof)) in ("activating", "deactivating", "reloading")


# While `frank image` / `frank video` occupies the box, the chat server is
# stopped on purpose and will return; a live marker says so. A switch alone is
# not enough to tell: while comfy itself is active, the chat port is simply gone.
def _gen_marker(cfg: dict) -> Path:
    return Path(cfg["RUN_DIR"]) / "generating.json"


def begin_generating(profile: str, return_to: str | None, cfg: dict | None = None) -> None:
    cfg = cfg or config()
    _gen_marker(cfg).parent.mkdir(parents=True, exist_ok=True)
    _gen_marker(cfg).write_text(json.dumps({"profile": profile, "return_to": return_to, "pid": os.getpid()}))


def generating(cfg: dict | None = None) -> dict | None:
    """The live generation marker: {profile, return_to, pid}, or None."""
    cfg = cfg or config()
    try:
        m = json.loads(_gen_marker(cfg).read_text())
    except (OSError, ValueError):
        return None
    try:
        os.kill(m.get("pid", -1), 0)
    except OSError:
        _gen_marker(cfg).unlink(missing_ok=True)  # the generator died; the marker is stale
        return None
    return m


def end_generating(cfg: dict | None = None) -> None:
    _gen_marker(cfg or config()).unlink(missing_ok=True)


def unit_log(unit: str, lines: int = 20) -> str:
    """The last lines of a unit's journal, so a failed start says why."""
    try:
        out = subprocess.run(["journalctl", "--user", "-u", f"{unit}.service", "--no-pager", "-n", str(lines), "-o", "cat"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "(nothing in the journal)"
    except (OSError, subprocess.TimeoutExpired):
        return "(no journal access)"


def start(unit: str) -> None:
    subprocess.run(["systemctl", "--user", "start", f"{unit}.service"], check=False)


def stop(unit: str) -> None:
    subprocess.run(["systemctl", "--user", "stop", f"{unit}.service"], check=False)


def restart(unit: str) -> None:
    subprocess.run(["systemctl", "--user", "restart", f"{unit}.service"], check=False)


def unit_file(name: str) -> str:
    return str(Path.home() / ".config" / "systemd" / "user" / f"{name}.service")


def install_units() -> None:
    """Write the user units, one per backend plus the chat page. The model servers
    start by hand and never restart themselves: one that died usually died of
    memory, and an automatic start after that stalled the machine. The chat page
    holds nothing and needs no model, and it is also how the model servers get
    started (the control page), so it is enabled and comes up at boot. The units
    exec `frank serve`, so a switch only rewrites spark.env and restarts."""
    if root() is None:
        raise RuntimeError("no frank tree")
    py = root() / "agent" / ".venv" / "bin" / "python"
    if not py.is_file():
        log("agent venv missing; creating it (uv sync)")
        subprocess.run(["uv", "sync", "--project", str(root() / "agent")], cwd=str(root()), env={**os.environ, "PATH": tools_path()}, check=True)
    (Path.home() / ".config" / "systemd" / "user").mkdir(parents=True, exist_ok=True)

    def exec_cmd(args: list[str]) -> str:
        return f"ExecStart={py} -m frank_local.cli {' '.join(shlex.quote(a) for a in args)}"

    units = {
        "llama-server": f"""# One model at a time on PORT. Installed but never enabled, and it
# never restarts itself: a server that died usually died of memory.
[Unit]
Description=llama-server main (frank)
After=network-online.target

[Service]
Type=simple
WorkingDirectory={root()}
{exec_cmd(["serve", "llama"])}
Restart=no
KillSignal=SIGINT
TimeoutStopSec=60
Environment=PATH={tools_path()}
""",
        "vllm": f"""[Unit]
Description=vLLM main (frank)
After=network-online.target docker.service

[Service]
Type=simple
WorkingDirectory={root()}
{exec_cmd(["serve", "vllm"])}
Restart=no
KillSignal=SIGINT
TimeoutStopSec=90
Environment=PATH={tools_path()}
""",
        "comfy": f"""[Unit]
Description=ComfyUI (frank, image and video generation)
After=network-online.target docker.service

[Service]
Type=simple
WorkingDirectory={root()}
{exec_cmd(["serve", "comfy"])}
Restart=no
KillSignal=SIGINT
TimeoutStopSec=90
Environment=PATH={tools_path()}
""",
        "frank-chat": f"""[Unit]
Description=frank chat page
After=network-online.target

[Service]
Type=simple
WorkingDirectory={root()}
{exec_cmd(["--web"])}
Restart=on-failure
Environment=PATH={tools_path()}

[Install]
WantedBy=default.target
""",
    }
    for name, text in units.items():
        Path(unit_file(name)).write_text(text)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "disable", *[f"{n}.service" for n in units if n != "frank-chat"]], check=False, capture_output=True)
    subprocess.run(["systemctl", "--user", "enable", "frank-chat.service"], check=False, capture_output=True)
    subprocess.run(["loginctl", "enable-linger", os.environ.get("USER", "")], check=False, capture_output=True)
    # the frank command in ~/.local/bin
    home_bin = Path.home() / ".local" / "bin"
    home_bin.mkdir(parents=True, exist_ok=True)
    link = home_bin / "frank"
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(root() / "bin" / "frank")
    subprocess.run(["systemctl", "--user", "disable", "--now", "frank-panel.service"], check=False, capture_output=True)
    try:
        (Path.home() / ".config" / "systemd" / "user" / "frank-panel.service").unlink()
    except OSError:
        pass
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    log("units installed: llama-server, vllm, comfy (start by hand), frank-chat (enabled, starts at boot)")


# ---- profiles ---------------------------------------------------------------

def _all_parts(names: list[str]) -> bool:
    have = set(names)
    for n in names:
        m = _SPLIT.match(n)
        if m and any(f"{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf" not in have for i in range(1, int(m.group(2)) + 1)):
            return False
    return True


def _hf_complete(repo_dir: Path) -> bool:
    """The HF cache layout is complete once every .incomplete file has a sibling."""
    if not repo_dir.is_dir():
        return False
    return not any(p.suffix == ".incomplete" for p in repo_dir.rglob("*"))


def profiles(cfg: dict | None = None) -> list[dict]:
    """Every profile the box knows, with what the panel and picker need. Three backends:
    vllm and llama serve chat models on PORT, comfy serves ComfyUI on COMFY_PORT."""
    cfg = cfg or config()
    models_dir = Path(cfg["MODELS_DIR"])
    out = []
    for f in sorted((root() / "config" / "vllm").glob("*.env")):
        p = read_env(f)
        repo, extra = p.get("HF_REPO", ""), p.get("EXTRA_REPOS", "").split()
        downloaded = False
        if p.get("PULL"):  # kept by its runner, not in the cache
            d = models_dir / f.stem
            downloaded = any(d.rglob("*.safetensors")) or any(d.glob("*.gguf"))
        elif repo:
            cache = models_dir / "hf-cache" / "hub" / f"models--{repo.replace('/', '--')}"
            downloaded = any(cache.rglob("*.safetensors")) or any(cache.rglob("*.gguf"))
        out.append({
            "backend": "vllm", "key": f.stem, "served": p.get("SERVED_NAME", f.stem), "repo": repo, "extra_repos": extra,
            "ctx": int(p.get("MAX_LEN") or 0), "long_ctx": int(p.get("LONG_MAX_LEN") or 0) or None,
            "native_ctx": int(p.get("ROPE_ORIG") or 0) or None, "runner": bool(p.get("RUNNER")), "own_dir": bool(p.get("PULL")),
            "thinking": p.get("THINKING") or ("native" if p.get("REASONING_PARSER") else "prompted"),
            "tools": p.get("TOOLS") or (f"vLLM parser {p['TOOL_PARSER']}" if p.get("TOOL_PARSER") else "none"),
            "min_free_gb": int(p.get("MIN_FREE_GB") or 0),
            "title": p.get("TITLE", f.stem), "detail": p.get("DETAIL", ""),
            "downloaded": downloaded,
            "kind": "chat",
        })
    for f in sorted((root() / "config" / "models").glob("*.env")):
        p = read_env(f)
        d = models_dir / (p.get("MODEL_DIR") or f.stem)
        pats = p.get("HF_INCLUDE", "").split()
        ggufs = [g.relative_to(d).as_posix() for g in d.rglob("*.gguf")] if d.is_dir() else []
        matched = [g for g in ggufs if any(fnmatch.fnmatch(g, q) for q in pats)] if pats else ggufs
        downloaded = bool(matched) and all(any(fnmatch.fnmatch(g, q) for g in ggufs) for q in pats) and _all_parts(matched)
        out.append({
            "backend": "llama", "key": f.stem, "dir": d.name, "served": p.get("ALIAS", f.stem), "repo": p.get("HF_REPO", ""),
            "include": pats, "ctx": int(p.get("CTX") or 0) if p.get("CTX", "0").isdigit() else 0, "ctx_fit": p.get("CTX") == "fit",
            "thinking": "native" if re.search(r"gpt-oss|glm", f.stem) or "--reasoning on" in p.get("EXTRA_ARGS", "") else "prompted",
            "tools": "set by the model's template", "min_free_gb": int(p.get("MIN_FREE_GB") or 0),
            "title": p.get("TITLE", f.stem), "detail": p.get("DETAIL", ""),
            "downloaded": downloaded, "kind": "chat",
        })
    for f in sorted((root() / "config" / "comfy").glob("*.env")):
        p = read_env(f)
        d = models_dir / "comfy" / f.stem
        files = _comfy_files(p)
        downloaded = bool(files) and all(
            any(fnmatch.fnmatch(x.name, pat) for x in (d / sub).rglob("*") if x.is_file())
            for sub, _, pat in files) if files else False
        out.append({
            "backend": "comfy", "key": f.stem, "served": f"comfy/{f.stem}",
            "repo": p.get("HF_REPO", files[0][1] if files else ""), "comfy_files": files,
            "ctx": None, "long_ctx": None, "native_ctx": None, "runner": False, "own_dir": True,
            "thinking": p.get("KIND", "image"),
            "tools": "ComfyUI", "min_free_gb": int(p.get("MIN_FREE_GB") or 0),
            "title": p.get("TITLE", f.stem), "detail": p.get("DETAIL", ""),
            "downloaded": downloaded, "kind": p.get("KIND", "image"),
        })
    return out


def _comfy_files(p: dict[str, str]) -> list[tuple[str, str, str]]:
    """COMFY_FILES entries "comfy-subdir|hf-repo|pattern" separated by semicolons."""
    out = []
    for entry in p.get("COMFY_FILES", "").split(";"):
        parts = entry.strip().split("|")
        if len(parts) == 3 and parts[0]:
            out.append((parts[0].strip(), parts[1].strip(), parts[2].strip()))
    return out


# ---- ComfyUI ----------------------------------------------------------------

_COMFY_TAG = "v0.47.4"
_COMFY_NODES = {
    "ComfyUI-VideoHelperSuite": "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git",
    "ComfyUI-KJNodes": "https://github.com/kijai/ComfyUI-KJNodes.git",
    "ComfyUI-Manager": "https://github.com/Comfy-Org/ComfyUI-Manager.git",
}


def _comfy_paths(cfg: dict | None = None) -> tuple[Path, Path]:
    """(the ComfyUI checkout, its venv); both live in this tree."""
    cfg = cfg or config()
    return root() / "third_party" / "ComfyUI", root() / ".tools" / "comfyui"


def _comfy_imports_ok(venv: Path, names: str) -> bool:
    """Whether the ComfyUI venv can import something; used to notice a venv
    left half-installed by an interrupted setup, rather than trusting that the
    venv directory merely exists."""
    try:
        return subprocess.run([str(venv / "bin" / "python"), "-c", f"import {names}"],
                              capture_output=True, timeout=180).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _ensure_comfy(cfg: dict | None = None) -> None:
    """Clone ComfyUI at a pinned tag, make its venv with CUDA-13 torch, and install the
    custom nodes Wan and friends need. Each step checks the thing it produces, so an
    attempt that died part way is picked up where it stopped; the model downloads are
    separate."""
    comfy, venv = _comfy_paths(cfg)
    py = venv / "bin" / "python"
    if not (comfy / "main.py").is_file():
        log(f"cloning ComfyUI {_COMFY_TAG} into {comfy}")
        comfy.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "--branch", _COMFY_TAG,
                        "https://github.com/comfyanonymous/ComfyUI.git", str(comfy)],
                       cwd=str(root()), env=_env(), check=True)
    if not py.is_file():
        log("creating the ComfyUI venv")
        subprocess.run(["python3", "-m", "venv", str(venv)], check=True)
    if not _comfy_imports_ok(venv, "torch"):
        log("installing torch (CUDA 13.0); this takes a while")
        subprocess.run([str(py), "-m", "pip", "install", "-q", "torch", "torchvision",
                        "--index-url", "https://download.pytorch.org/whl/cu130"],
                       env=_env(), check=True)
    if not _comfy_imports_ok(venv, "yaml"):
        # ComfyUI's own requirements went missing once: the venv existed, the install
        # behind it had not finished, and main.py died on "import yaml" seconds after
        # the unit started. A venv that imports yaml has them; re-check each start.
        log("installing ComfyUI's requirements")
        subprocess.run([str(py), "-m", "pip", "install", "-q", "-r", str(comfy / "requirements.txt")],
                       env=_env(), check=True)
    for name, url in _COMFY_NODES.items():
        d = comfy / "custom_nodes" / name
        if not d.is_dir():
            log(f"cloning custom node {name}")
            subprocess.run(["git", "clone", "--depth", "1", url, str(d)],
                           cwd=str(root()), env=_env(), check=True)
    # the checkout ships real models/ and output/ dirs; the serve step replaces them with links
    for name in ("models", "output"):
        stock = comfy / name
        if stock.is_dir() and not stock.is_symlink() and not (comfy / f"{name}-stock").exists():
            stock.rename(comfy / f"{name}-stock")
    log("ComfyUI ready")


def profile(key: str, cfg: dict | None = None) -> dict | None:
    return next((p for p in profiles(cfg) if p["key"] == key), None)


def current(cfg: dict | None = None) -> dict | None:
    """The profile whose unit is active, by what spark.env says."""
    cfg = cfg or config()
    backend, key = cfg.get("BACKEND", "llama"), None
    if backend == "vllm":
        key = cfg.get("VLLM_PROFILE") or cfg.get("VLLM_PROFILE")
    elif backend == "comfy":
        key = cfg.get("COMFY_PROFILE")
    else:
        key = cfg.get("MODEL")
    if not key:
        return None
    prof = profile(key)
    if prof and prof["backend"] == backend:
        return prof
    return None


def unit_for(prof: dict) -> str:
    return _UNITS[prof["backend"]]


def port_for(prof: dict, cfg: dict | None = None) -> int:
    cfg = cfg or config()
    return int(cfg.get("COMFY_PORT") or 8188) if prof["backend"] == "comfy" else int(cfg.get("PORT") or 8080)


# ---- GGUF -------------------------------------------------------------------

def resolve_gguf(key: str, cfg: dict | None = None) -> str:
    """The GGUF path for a llama profile: the first shard if split, or the single file."""
    cfg = cfg or config()
    p = read_env(root() / "config" / "models" / f"{key}.env")
    d = Path(cfg["MODELS_DIR"]) / (p.get("MODEL_DIR") or key)
    if not d.is_dir():
        raise RuntimeError(f"{d} does not exist; run: frank pull {key}")
    match = p.get("GGUF_MATCH", "")
    files = sorted(str(x) for x in d.rglob("*.gguf") if not match or match in str(x))
    if not files:
        raise RuntimeError(f"no .gguf matching '{match}' under {d}; run: frank pull {key}")
    for f in files:
        if "-00001-of-" in f:
            return f
    if len(files) == 1:
        return files[0]
    raise RuntimeError(f"several files match GGUF_MATCH='{match}'; make it more specific in config/models/{key}.env")


# ---- health -----------------------------------------------------------------

def _fetch(url: str, timeout: float = 2.0, headers: dict | None = None) -> bool:
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return 200 <= r.status < 400
    except Exception:
        return False


def wait_healthy(prof: dict, secs: int = 1800, cfg: dict | None = None, watch_unit: str | None = None) -> bool:
    """Wait until the profile answers. ComfyUI has no /v1/models; /system_stats is its health.
    With a unit to watch it gives up as soon as that unit has failed: a server that
    crashed at startup is never going to answer, and waiting for it left the box
    looking busy for half an hour after nothing was running any more."""
    port = port_for(prof, cfg)
    if prof["backend"] == "comfy":
        url = f"http://127.0.0.1:{port}/system_stats"
    else:
        url = f"http://127.0.0.1:{port}/health"
    t = 0
    while t < secs:
        if _fetch(url) or _fetch(f"http://127.0.0.1:{port}/v1/models"):
            return True
        if watch_unit and unit_state(watch_unit) == "failed":
            return False
        time.sleep(2)
        t += 2
    return False


# ---- serving ----------------------------------------------------------------

def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = tools_path()
    env["UV_INSTALL_DIR"] = str(root() / ".tools" / "bin")
    env["UV_TOOL_DIR"] = str(root() / ".tools" / "uv-tools")
    env["UV_TOOL_BIN_DIR"] = str(root() / ".tools" / "bin")
    env["UV_CACHE_DIR"] = str(root() / ".tools" / "uv-cache")
    env["UV_PYTHON_INSTALL_DIR"] = str(root() / ".tools" / "python")
    env.setdefault("DISPLAY", "")
    return env


def _hf_check(repo: str, key: str) -> None:
    try:
        with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=15) as r:
            code = r.status
    except Exception:
        raise RuntimeError(f"could not reach huggingface.co to check {repo}")
    if code != 200:
        raise RuntimeError(f"HF repo {repo} returned HTTP {code}; fix HF_REPO in the profile")


def _hf_download(repo: str, includes: list[str], dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    args = ["hf", "download", repo]
    for pat in includes:
        args += ["--include", pat]
    args += ["--local-dir", str(dest)]
    log(f"pulling {repo} ({' '.join(includes) or 'all'}) -> {dest}")
    subprocess.run(args, cwd=str(root()), env=_env(), check=True)


def serve_llama(key: str, cfg: dict | None = None) -> int:
    """Foreground llama-server for a llama profile. systemd and `frank start` end up here."""
    cfg = cfg or config()
    p = read_env(root() / "config" / "models" / f"{key}.env")
    gguf = resolve_gguf(key, cfg)
    server = Path(cfg["LLAMA_DIR"]) / "build" / "bin" / "llama-server"
    if not server.is_file():
        raise RuntimeError(f"llama-server not built at {server}; run spark/build-llama.sh")

    if os.environ.get("FORCE") != "1":
        have = settled_mem_gb(int(p.get("MIN_FREE_GB") or 0))
        if have < int(p.get("MIN_FREE_GB") or 0):
            raise RuntimeError(f"{key} wants {p.get('MIN_FREE_GB')} GB available and steady for 30 s; {have} GB is available. Stop whatever is using memory or set FORCE=1")

    slots = int(cfg.get("SLOTS") or 1)
    ctx = p.get("CTX", "32768")
    if ctx == "fit":
        margin = int(p.get("FIT_MARGIN_MB") or ((int(cfg["SAFETY_GB"]) + 6) * 1024))
        ctx_args = ["--fit", "on", "--fit-ctx", p.get("CTX_MIN", "65536"), "--fit-target", str(margin)]
    else:
        ctx_args = ["-c", str(int(ctx) * slots)]
    args = [
        str(server), "-m", gguf, "--alias", p.get("ALIAS", key),
        "--host", cfg.get("HOST", "0.0.0.0"), "--port", cfg["PORT"],
        "-ngl", "999", *ctx_args, "-np", str(slots),
        "-fa", "on", "-b", p.get("BATCH", "2048"), "-ub", p.get("UBATCH", "512"),
        "--cache-type-k", p.get("KV_TYPE", "f16"), "--cache-type-v", p.get("KV_TYPE", "f16"),
        "--jinja", "--cache-reuse", "256", "--metrics", "--slots",
    ]
    if cfg.get("API_KEY"):
        args += ["--api-key", cfg["API_KEY"]]
    if p.get("TEMPLATE_KWARGS"):
        args += ["--chat-template-kwargs", p["TEMPLATE_KWARGS"]]
    if p.get("PLE"):  # an extra table (e.g. the V4.1 engram) that stays on disk, streamed from NVMe
        args += ["--ple", str(Path(gguf).parent / p["PLE"])]
    if p.get("DRAFT"):
        args += ["-md", str(Path(gguf).parent / p["DRAFT"])]
    args += shlex.split(p.get("EXTRA_ARGS", "") + " " + cfg.get("LLAMA_EXTRA", ""))
    log(f"{key} on :{cfg['PORT']} ({key}, ctx {ctx} x {slots} slot(s), kv {p.get('KV_TYPE', 'f16')})")
    log("llama-server " + " ".join(args))

    os.execvpe(args[0], args, _env())
    # Source the memory watcher script after the llama-server starts
    log("memory_watch: sourcing memory watcher")
    os.system(f"source {MEMORY_WATCHER_PATH}")



def serve_vllm(key: str, cfg: dict | None = None) -> int:
    """Foreground vLLM container for a vllm profile. Runs the stock NVIDIA image unless the
    profile names a RUNNER that brings its own launcher (ds4, Flash-Next, DeepSeek-Spark)."""
    cfg = cfg or config()
    p = read_env(root() / "config" / "vllm" / f"{key}.env")
    if p.get("RUNNER"):
        runner = root() / p["RUNNER"]
        if not runner.is_file():
            raise RuntimeError(f"{key} is served by {runner}, which is missing")
        log(f"{key}: exec {runner} serve {key}")
        os.execvpe("bash", ["bash", str(runner), "serve", key], _env())

    image = _vllm_image(cfg)
    if os.environ.get("FORCE") != "1":
        have = settled_mem_gb(int(p.get("MIN_FREE_GB") or 0))
        if have < int(p.get("MIN_FREE_GB") or 0):
            raise RuntimeError(f"{key} wants {p.get('MIN_FREE_GB')} GB available and steady for 30 s; {have} GB is available (FORCE=1 to override)")

    max_len = int(p.get("MAX_LEN", "32768"))
    long = cfg.get("VLLM_LONG", "0")
    if long != "0" and not p.get("LONG_MAX_LEN"):
        log(f"{key} serves its full context natively; ignoring VLLM_LONG={long}")
        long = "0"
    if long != "0":
        max_len = int(p.get("LONG_MAX_LEN")) if long == "1" else int(long)
        if max_len > int(p.get("LONG_MAX_LEN")):
            raise RuntimeError(f"VLLM_LONG={long} is past LONG_MAX_LEN={p.get('LONG_MAX_LEN')} for {key}")
    # a window vLLM refused on an earlier start, with its own estimate of what fits
    fit = Path(cfg["RUN_DIR"]) / f"vllm-ctx-{key}"
    if fit.is_file() and int(fit.read_text().strip()) < max_len:
        max_len = int(fit.read_text().strip())
        log(f"{key}: using the {max_len}-token window that fit last time ({fit})")

    overrides: list[str] = []
    if max_len > int(p.get("MAX_LEN", "0")) and p.get("ROPE_ORIG"):
        factor = math.ceil(max_len / int(p["ROPE_ORIG"]))
        rope = f'{{"rope_type":"yarn","factor":{factor},"original_max_position_embeddings":{p["ROPE_ORIG"]}}}'
        if p.get("ROPE_STYLE") == "qwen35":
            overrides = ["--hf-overrides", json.dumps({"text_config": {
                "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "rope_type": "yarn",
                                    "rope_theta": 10000000, "partial_rotary_factor": 0.25, "factor": factor,
                                    "original_max_position_embeddings": int(p["ROPE_ORIG"])}}}),
                         ]
        elif cfg.get("VLLM_ROPE_FLAG", "hf-overrides") == "rope-scaling":
            overrides = ["--rope-scaling", rope]
        else:
            overrides = ["--hf-overrides", json.dumps({"rope_scaling": json.loads(rope)})]

    args = ["vllm", "serve", p["HF_REPO"],
            "--served-model-name", p.get("SERVED_NAME", key),
            "--host", "0.0.0.0", "--port", cfg["PORT"],
            "--max-model-len", str(max_len),
            "--gpu-memory-utilization", p["MEM_UTIL"],
            "--kv-cache-dtype", p.get("KV_DTYPE", "fp8"),
            "--max-num-seqs", cfg.get("VLLM_SEQS", "4"),
            "--enable-prefix-caching",
            "--enable-auto-tool-choice", "--tool-call-parser", p.get("TOOL_PARSER", "hermes")]
    hf_cache = Path(cfg["MODELS_DIR"]) / "hf-cache"
    if p.get("REASONING_PLUGIN"):
        plugin = next((str(x) for x in (hf_cache / "hub" / f"models--{p['HF_REPO'].replace('/', '--')}" / "snapshots").rglob(p["REASONING_PLUGIN"])), None) if (hf_cache / "hub" / f"models--{p['HF_REPO'].replace('/', '--')}" / "snapshots").exists() else None
        if not plugin:
            raise RuntimeError(f"{p['REASONING_PLUGIN']} not found in the {p['HF_REPO']} snapshot; pull the profile first")
        args += ["--reasoning-parser-plugin", f"/root/.cache/huggingface{plugin[len(str(hf_cache)):]}"]
    if p.get("REASONING_PARSER"):
        args += ["--reasoning-parser", p["REASONING_PARSER"]]
    envs = [kv for kv in shlex.split(p.get("DOCKER_ENV", ""))]
    mounts: list[str] = []
    if p.get("EFFORT_ALIAS") == "1":
        snap = hf_cache / "hub" / f"models--{p['HF_REPO'].replace('/', '--')}" / "snapshots"
        tpl = next((str(x) for x in snap.rglob("chat_template.jinja")), None) if snap.exists() else None
        alias = Path(cfg["RUN_DIR"]) / f"chat-template-{key}.jinja"
        if tpl:
            old = "{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}"
            new = "{%- set resolved_reasoning_effort = {'high': 'xhigh', 'max': 'xhigh', 'minimal': 'low'}.get(reasoning_effort|default('xhigh'), reasoning_effort|default('xhigh')) %}"
            text = Path(tpl).read_text(encoding="utf-8")
            if text.count(old) == 1:
                alias.write_text(text.replace(old, new))
                mounts += ["-v", f"{alias}:/frank/chat_template.jinja:ro"]
                args += ["--chat-template", "/frank/chat_template.jinja"]
            else:
                warn("EFFORT_ALIAS: the template's effort line is not the expected one; serving it unchanged")
    if cfg.get("API_KEY"):
        args += ["--api-key", cfg["API_KEY"]]
    args += overrides + shlex.split(p.get("EXTRA_ARGS", "") + " " + cfg.get("VLLM_EXTRA", ""))
    hf_cache.mkdir(parents=True, exist_ok=True)
    log(f"{key} on :{cfg['PORT']}, max_len {max_len}, image {image}")
    log("docker run " + " ".join(args))
    subprocess.run(["docker", "rm", "-f", "vllm-main"], capture_output=True, check=False)
    cmd = ["docker", "run", "--rm", "--name", "vllm-main", "--gpus", "all", "--ipc=host", "--network", "host",
           "-v", f"{hf_cache}:/root/.cache/huggingface", *mounts,
           "-e", "HF_HUB_OFFLINE=1", "-e", f"HF_TOKEN={cfg.get('HF_TOKEN', '')}", "-e", "VLLM_ALLOW_LONG_MAX_MODEL_LEN=1",
           *[e for e in envs], image, *args]
    with open(Path(cfg["LOG_DIR"]) / "vllm-start.log", "w") as fh:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert proc.stdout is not None
        for line in proc.stdout:
            fh.write(line.decode("utf-8", "replace"))
            fh.flush()
    code = proc.wait()
    time.sleep(1)
    # vLLM refuses a window its cache cannot hold and says what would fit; start again with it
    start_log = Path(cfg["LOG_DIR"]) / "vllm-start.log"
    ests = re.findall(r"estimated maximum model length is (\d+)", start_log.read_text(errors="replace"))
    if ests and int(ests[-1]) < max_len:
        est = int(ests[-1]) * 97 // 100 // 1000 * 1000
        fit.write_text(str(est))
        log(f"a {max_len}-token window does not fit; vLLM estimates {est}. Starting again with {est}")
        return serve_vllm(key, cfg)
    return code


def _vllm_image(cfg: dict | None = None) -> str:
    """Newest nvcr.io/nvidia/vllm:YY.MM-py3 that exists, cached in run/."""
    cfg = cfg or config()
    if env := cfg.get("VLLM_IMAGE"):
        return env
    cache = Path(cfg["RUN_DIR"]) / "vllm-image"
    if cache.is_file():
        import datetime
        age = datetime.datetime.now().timestamp() - cache.stat().st_mtime
        if age < 7 * 86400:
            return cache.read_text().strip()
    y, m = time.localtime().tm_year % 100, time.localtime().tm_mon
    for _ in range(18):
        tag = f"nvcr.io/nvidia/vllm:{y:02d}.{m:02d}-py3"
        if subprocess.run(["docker", "manifest", "inspect", tag], capture_output=True).returncode == 0:
            cache.write_text(tag)
            return tag
        m -= 1
        if m == 0:
            m = 12
            y -= 1
    raise RuntimeError("no nvcr.io/nvidia/vllm tag found in the last 18 months; set VLLM_IMAGE explicitly")


def serve_comfy(key: str, cfg: dict | None = None) -> int:
    """Foreground ComfyUI for a comfy profile. Weights live under models/comfy/<key>/,
    one subdir each (diffusion_models, text_encoders, vae, ...); the checkout's models/
    and output/ dirs are symlinked to them."""
    cfg = cfg or config()
    p = read_env(root() / "config" / "comfy" / f"{key}.env")
    _ensure_comfy(cfg)
    comfy, venv = _comfy_paths(cfg)
    weights = Path(cfg["MODELS_DIR"]) / "comfy" / key
    if not weights.is_dir():
        raise RuntimeError(f"no weights at {weights}; run: frank pull {key}")
    if os.environ.get("FORCE") != "1":
        have = settled_mem_gb(int(p.get("MIN_FREE_GB") or 0))
        if have < int(p.get("MIN_FREE_GB") or 0):
            raise RuntimeError(f"{key} wants {p.get('MIN_FREE_GB')} GB available and steady for 30 s; {have} GB is available (FORCE=1 to override)")
    port = int(cfg.get("COMFY_PORT") or 8188)
    (weights / "output").mkdir(parents=True, exist_ok=True)
    for name, target in (("models", weights), ("output", weights / "output")):
        link = comfy / name
        if link.is_symlink():
            if link.resolve() != target.resolve():
                link.unlink()
                link.symlink_to(target, target_is_directory=True)
        elif link.is_dir() and not any(not p.name.startswith(".") for p in link.iterdir()):
            # ComfyUI makes these dirs itself when they are missing, so one that holds
            # nothing but dotfiles is that, not somebody's data: replace it
            shutil.rmtree(link)
            link.symlink_to(target, target_is_directory=True)
        elif link.exists():
            raise RuntimeError(f"{link} exists and is not a symlink; move it out of the way")
        else:
            link.symlink_to(target, target_is_directory=True)
    log(f"{key} on :{port} (ComfyUI {_COMFY_TAG}, weights at {weights})")
    args = [str(venv / "bin" / "python"), str(comfy / "main.py"),
            "--listen", "0.0.0.0", "--port", str(port), "--disable-auto-launch"]

    os.execvpe(args[0], args, _env())
    # Source the memory watcher script after the llama-server starts
    log("memory_watch: sourcing memory watcher")
    os.system(f"source {MEMORY_WATCHER_PATH}")



# ---- pull -------------------------------------------------------------------

def pull(key: str, cfg: dict | None = None) -> None:
    """Download a profile's weights. llama: GGUFs into models/<dir>; vllm: HF cache and the
    container image; comfy: the container image and each COMFY_FILES repo."""
    cfg = cfg or config()
    prof = profile(key)
    if prof is None:
        raise RuntimeError(f"no profile {key!r}; frank list shows them")
    if prof["backend"] == "llama":
        p = read_env(root() / "config" / "models" / f"{key}.env")
        repo = p.get("HF_REPO")
        if not repo:
            raise RuntimeError(f"no HF_REPO in config/models/{key}.env")
        _hf_check(repo, key)
        dest = Path(cfg["MODELS_DIR"]) / (p.get("MODEL_DIR") or key)
        _hf_download(repo, p.get("HF_INCLUDE", "").split(), dest)
        for extra in p.get("EXTRA_REPOS", "").split():
            _hf_check(extra, key)
            _hf_download(extra, p.get("EXTRA_INCLUDE", "").split(), dest)
        log(f"{key} ready: {resolve_gguf(key, cfg)}")
    elif prof["backend"] == "vllm":
        p = read_env(root() / "config" / "vllm" / f"{key}.env")
        if p.get("PULL"):
            subprocess.run(["bash", str(root() / p["PULL"])], cwd=str(root()), env=_env(), check=True)
            return
        if p.get("HF_REPO"):
            _hf_check(p["HF_REPO"], key)
            _hf_download(p["HF_REPO"], [], Path(cfg["MODELS_DIR"]) / "hf-cache")
            for extra in p.get("EXTRA_REPOS", "").split():
                _hf_download(extra, [], Path(cfg["MODELS_DIR"]) / "hf-cache")
        log(f"pulling container image {_vllm_image(cfg)}")
        subprocess.run(["docker", "pull", _vllm_image(cfg)], cwd=str(root()), env=_env(), check=True)
    else:  # comfy
        p = read_env(root() / "config" / "comfy" / f"{key}.env")
        _ensure_comfy(cfg)
        base = Path(cfg["MODELS_DIR"]) / "comfy" / key
        for sub, repo, pat in _comfy_files(p):
            _hf_check(repo, key)
            _hf_download(repo, [pat], base / sub)
        # hf keeps the repo's paths, ComfyUI wants the file straight in the subdir
        for sub, _, _ in _comfy_files(p):
            d = base / sub
            for f in sorted(d.rglob("*")):
                if f.is_file() and f.parent != d:
                    tgt = d / f.name
                    if tgt.exists():
                        f.unlink()
                    else:
                        f.rename(tgt)
        log(f"{key} ready under {base}")


# ---- switching --------------------------------------------------------------

def write_spark_env(cfg: dict, kv: dict[str, str]) -> None:
    """Set KEY=VALUE lines in config/spark.env, adding or replacing each."""
    f = root() / "config" / "spark.env"
    lines = f.read_text().splitlines() if f.is_file() else []
    for k, v in kv.items():
        done = False
        for i, line in enumerate(lines):
            if re.match(rf"^{re.escape(k)}=", line):
                lines[i] = f"{k}={v}"
                done = True
                break
        if not done:
            lines.append(f"{k}={v}")
    f.write_text("\n".join(lines) + "\n")


def env_kv_for(prof: dict, key: str, long: str | None = None) -> dict[str, str]:
    """The spark.env lines that pick a profile."""
    kv = {"BACKEND": prof["backend"]}
    if prof["backend"] == "vllm":
        kv["VLLM_PROFILE"] = key
        if long is not None:
            kv["VLLM_LONG"] = long
    elif prof["backend"] == "comfy":
        kv["COMFY_PROFILE"] = key
    else:
        kv["MODEL"] = key
    return kv


def switch(key: str, long: str | None = None, cfg: dict | None = None) -> dict:
    """Stop whatever serves now, write spark.env, restart the profile's unit and wait until
    it answers. Returns the profile dict. Raises RuntimeError on failure, and when the new
    server never comes up it puts the old profile back and starts it again first: a failed
    switch used to leave the box with the old model stopped, the new one dead, and every
    session with nothing to talk to."""
    cfg = cfg or config()
    prof = profile(key, cfg)
    if prof is None:
        raise RuntimeError(f"unknown profile {key!r}; frank list shows them")
    if not prof["downloaded"]:
        raise RuntimeError(f"{key} is not downloaded yet; run: frank pull {key}")
    unit = unit_for(prof)
    prev = current(cfg)
    # only roll back to a profile that was actually serving before the switch began
    was_serving = prev is not None and prev["key"] != key and unit_state(unit_for(prev)) == "active"
    others = [u for u in _UNITS.values() if u in ("llama-server", "vllm", "comfy") and u != unit]
    for u in others:
        if unit_state(u) != "inactive":
            log(f"stopping {u}")
            stop(u)
    write_spark_env(cfg, env_kv_for(prof, key, long))
    log(f"restarting {unit} with {key} (loading the weights takes several minutes)")
    restart(unit)
    failure = None
    if not wait_healthy(prof, 1800, cfg, unit):
        if unit_state(unit) == "failed":
            failure = f"{key} did not start; the {unit} unit stopped. Last lines:\n{unit_log(unit)}"
        else:
            failure = f"{key} did not become healthy within 30 minutes; check: frank logs {unit}"
    elif not check_margin(unit):
        failure = f"{key} left under {cfg['SAFETY_GB']} GB free; stopped {unit}"
    if failure is None:
        log(f"healthy on :{port_for(prof, cfg)}")
        return prof
    if not was_serving:
        raise RuntimeError(failure)
    log(f"{failure}\nreverting to {prev['backend']}/{prev['key']}")
    write_spark_env(cfg, env_kv_for(prev, prev["key"]))
    restart(unit_for(prev))
    if wait_healthy(prev, 1800, cfg, unit_for(prev)):
        raise RuntimeError(f"{failure}; reverted to {prev['backend']}/{prev['key']}, which is serving again")
    raise RuntimeError(f"{failure}; {prev['backend']}/{prev['key']} was started again too but is not answering; check: frank logs {unit_for(prev)}")


# ---- status -----------------------------------------------------------------

def status(cfg: dict | None = None) -> dict:
    """What the box is doing: memory, GPU processes, units, endpoints."""
    cfg = cfg or config()
    prof = current(cfg)
    units = {}
    for name in _UNITS.values():
        units[name] = unit_state(name)
    endpoints = []
    auth = {"Authorization": f"Bearer {cfg.get('API_KEY', '')}"}
    if prof and prof["backend"] == "comfy":
        endpoints.append({"port": int(cfg.get("COMFY_PORT") or 8188), "what": prof["title"], "up": _fetch(f"http://127.0.0.1:{cfg.get('COMFY_PORT', '8188')}/system_stats")})
    else:
        port = int(cfg.get("PORT") or 8080)
        endpoints.append({"port": port, "what": prof["title"] if prof else "nothing",
                          "up": _fetch(f"http://127.0.0.1:{port}/health") or _fetch(f"http://127.0.0.1:{port}/v1/models", headers=auth)})
    gpu = []
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        gpu = [r.strip() for r in out.stdout.splitlines() if "," in r]
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {
        "memory": {"total_gb": mem_total_gb(), "available_gb": mem_available_gb()},
        "gpu": gpu, "units": units, "endpoints": endpoints,
        "current": prof, "safety_gb": int(cfg["SAFETY_GB"]),
    }


def print_status(cfg: dict | None = None) -> None:
    cfg = cfg or config()
    st = status(cfg)
    mem = st["memory"]
    print(f"memory   {mem['available_gb']} GB free of {mem['total_gb']} GB (a model must leave {st['safety_gb']} GB free)")
    for row in st["gpu"]:
        print(f"  gpu     {row}")
    for name, state in st["units"].items():
        print(f"  unit    {name:<14} {state}")
    for ep in st["endpoints"]:
        print(f"  :{ep['port']:<5} {ep['what']} {'up' if ep['up'] else 'not answering'}")
    prof = st["current"]
    if prof:
        unit = unit_for(prof)
        state = st["units"].get(unit, "unknown")
        if state == "active":
            print(f"serving  {prof['backend']}/{prof['key']}  ({prof['title']})")
        else:
            print(f"selected {prof['backend']}/{prof['key']}  ({prof['title']}), but {unit} is {state}; see: frank logs {unit}")
    else:
        print("serving  nothing (frank start to pick a model)")


# ---- the `frank serve` entry used by the units ------------------------------

def serve(backend: str, key: str | None = None) -> int:
    """The process the units run. `key` picks the profile; otherwise spark.env says."""
    cfg = config()
    if backend == "llama":
        return serve_llama(key or cfg.get("MODEL", ""), cfg)
    if backend == "vllm":
        return serve_vllm(key or cfg.get("VLLM_PROFILE", ""), cfg)
    if backend == "comfy":
        return serve_comfy(key or cfg.get("COMFY_PROFILE", ""), cfg)
    raise RuntimeError(f"unknown backend {backend!r}")
