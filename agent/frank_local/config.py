"""Settings: defaults, then config file, then FRANK_* environment, then CLI flags.

Ports live in one file: config/spark.env in the frank tree names the model port,
the comfy port and the page port (WEB_HOST, WEB_PORT), and bin/frank and the
control page read it from there. For the web page WEB_HOST
and WEB_PORT act as defaults: a config file's web_host and web_port, a
FRANK_WEB_HOST / FRANK_WEB_PORT environment variable, or --host and --port still
win.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
AGENT_DIR = PACKAGE_DIR.parent          # .../frank/agent when run from the repo
REPO_DIR = AGENT_DIR.parent

Backend = str  # "auto" | "llama.cpp" | "vllm" | "ollama" | "openai"


def default_home() -> Path:
    """Where sessions and history live. Inside the repo when running from it."""
    env = os.environ.get("FRANK_HOME")
    if env:
        return Path(env).expanduser()
    if (AGENT_DIR / "pyproject.toml").exists():
        return AGENT_DIR / ".frank"
    return Path.home() / ".frank"


@dataclass
class Settings:
    base_url: str = "http://localhost:8080/v1"
    api_key: str = "local"
    model: str = ""                       # empty: first model the server lists
    backend: Backend = "auto"            # auto: whatever the server turns out to be when probed
    max_tokens: int = 32768               # per response, thinking included; clamped to the room left in the window
    request_timeout: int = 300            # seconds without a byte from the server; llama.cpp streams progress while it fills a long prompt
    temperature: float | None = None     # None: server default
    context_window: int | None = None    # None: probe the server, else fall back to 32768
    min_context: int = 0                 # warn at startup (and fail --doctor) when the server's window is smaller
    compact_threshold: float = 0.75      # compact when prompt tokens exceed this share of the window
    reasoning_effort: str = "max"        # off | low | medium | high | max; max is the deepest each model has
    thinking: str = "auto"               # auto | native | prompted | off; auto picks by model name (see thinking.py)
    show_thinking: bool = True           # reasoning prints in grey, in finished lines, as it streams
    send_reasoning_back: bool = True     # keep the model's reasoning in the history it is sent back
    permission_mode: str = "ask"         # ask | auto | readonly
    allowed_commands: list[str] = field(default_factory=list)  # extra bash prefixes that never prompt
    max_tool_output_chars: int = 0        # 0: scale with the context window, about a tenth of it
    max_iterations: int = 0             # tool-call rounds per user turn; 0: no limit
    bash_timeout: int = 120
    web_host: str = ""                   # frank --web listens here; empty: WEB_HOST in config/spark.env, else 127.0.0.1
    web_port: int = 8089                 # or WEB_PORT in config/spark.env
    projects_dir: str = "~/Development"  # the web page offers the folders in it for a new chat
    name: str = "Frank"                  # how the agent refers to itself in the system prompt
    system_prompt_extra: str = ""        # appended to the system prompt (project rules, style)
    extra_body: dict[str, Any] = field(default_factory=dict)  # merged into every request
    # MCP servers to register as tools: name -> {command, args, env, timeout, startup_timeout}.
    # Each server is spawned at agent start and its tools arrive under "<name>__<tool>".
    mcp_servers: dict[str, Any] = field(default_factory=dict)
    home: Path = field(default_factory=default_home)

    @property
    def server_root(self) -> str:
        """http://host:port without the /v1 suffix (llama.cpp's own endpoints live there)."""
        return self.base_url.rstrip("/").removesuffix("/v1")


def _config_paths() -> list[Path]:
    paths: list[Path] = []
    if env := os.environ.get("FRANK_CONFIG"):
        paths.append(Path(env).expanduser())
    paths.append(Path.cwd() / ".frank.toml")
    paths.append(AGENT_DIR / "config.toml")
    xdg = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    paths.append(xdg / "frank" / "config.toml")
    return paths


def _coerce(f_type: Any, value: Any) -> Any:
    if f_type in ("int", int):
        return int(value)
    if f_type in ("float | None", "float"):
        return None if value in ("", None) else float(value)
    if f_type in ("int | None",):
        return None if value in ("", None) else int(value)
    if f_type in ("bool", bool):
        if isinstance(value, bool):
            return value
        return str(value).lower() in ("1", "true", "yes", "on")
    if f_type == "list[str]":
        if isinstance(value, str):
            return [v.strip() for v in value.split(",") if v.strip()]
        return list(value)
    if f_type == "Path":
        return Path(value).expanduser()
    if f_type == "dict[str, Any]":
        return dict(value)
    return value


def spark_env() -> dict[str, str]:
    """config/spark.env of this machine's frank tree, if there is one."""
    from .server import read_env  # server owns the KEY=VALUE reader
    return read_env(REPO_DIR / "config" / "spark.env")


def load_settings(overrides: dict[str, Any] | None = None) -> Settings:
    data: dict[str, Any] = {}
    for p in _config_paths():
        if p.is_file():
            with p.open("rb") as fh:
                data.update(tomllib.load(fh))
            break
    names = {f.name: f.type for f in fields(Settings)}
    for name, f_type in names.items():
        env = os.environ.get("FRANK_" + name.upper())
        if env is not None:
            data[name] = env
    spark = spark_env()
    for name, key in (("web_host", "WEB_HOST"), ("web_port", "WEB_PORT")):
        if name not in data and spark.get(key):
            data[name] = spark[key]
    for k, v in (overrides or {}).items():
        if v is not None:
            data[k] = v
    kwargs = {k: _coerce(names[k], v) for k, v in data.items() if k in names}
    return Settings(**kwargs)
