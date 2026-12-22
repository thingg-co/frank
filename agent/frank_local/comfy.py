"""ComfyUI client: run a generation profile's workflow end to end.

The workflow lives in config/comfy/<key>.workflow.json, the standard ComfyUI
prompt format with __TOKEN__ placeholders for prompt, shape, seed and steps.
frank fills the template in, posts it to ComfyUI's /prompt, waits for the
history entry, and downloads whatever the save node wrote.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import re
import time
import uuid
from pathlib import Path

import httpx

from . import server

DEFAULTS = {
    "image": {"width": 1024, "height": 1024, "steps": 20, "shift": 3.1},
    "video": {"width": 832, "height": 480, "frames": 81, "fps": 16, "steps": 40, "cfg": 3.5, "shift": 8.0},
    "3d": {"width": 1024, "height": 1024, "steps": 12, "shift": 5.0},
}

def _stage_input(path: str | Path, cfg: dict) -> str:
    """Copy an input image into ComfyUI's input dir under a content-hashed name;
    LoadImage validates against that directory's listing."""
    src = Path(path).expanduser()
    if not src.is_file():
        raise RuntimeError(f"input image not found: {src}")
    dest_dir = server._comfy_paths(cfg)[0] / "input"
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = f"frank-{hashlib.sha1(src.read_bytes()).hexdigest()[:12]}{src.suffix.lower()}"
    dest = dest_dir / name
    if not dest.exists():
        shutil.copyfile(src, dest)
    return name


def template_path(prof: dict) -> Path:
    return server.root() / "config" / "comfy" / f"{prof['key']}.workflow.json"


def render(prof: dict, values: dict[str, object]) -> dict:
    """Fill a profile's workflow template: string tokens go in JSON-escaped,
    numeric tokens raw, then the whole thing parses back to a graph."""
    path = template_path(prof)
    if not path.is_file():
        raise RuntimeError(f"no workflow template for {prof['key']}; add {path.relative_to(server.root())}")
    text = path.read_text()
    for key, val in values.items():
        token = f"__{key}__"
        if isinstance(val, str):
            text = text.replace(token, json.dumps(val)[1:-1])
        else:
            text = text.replace(token, json.dumps(val))
    if leftover := sorted(set(re.findall(r"__[A-Z0-9_]+__", text))):
        raise RuntimeError(f"{path.name} has unfilled placeholders: {', '.join(leftover)}")
    return json.loads(text)


def generate(prof: dict, prompt: str, cfg: dict | None = None, *,
             width: int | None = None, height: int | None = None, frames: int | None = None,
             fps: int | None = None, steps: int | None = None, cfg_scale: float | None = None,
             shift: float | None = None, negative: str = "", seed: int | None = None,
             input_image: str | Path | None = None,
             out: Path | None = None, timeout: int = 3600) -> list[Path]:
    """Run one generation on a comfy profile that is already serving. Returns
    the downloaded output files."""
    cfg = cfg or server.config()
    kind = prof.get("kind", "image")
    defaults = DEFAULTS.get(kind, DEFAULTS["image"])
    seed = seed if seed is not None else random.randrange(2**62)
    steps = steps if steps is not None else defaults["steps"]
    values = {
        "PROMPT": prompt, "NEGATIVE": negative, "SEED": seed, "STEPS": steps,
        "WIDTH": width if width is not None else defaults["width"],
        "HEIGHT": height if height is not None else defaults["height"],
        "SHIFT": shift if shift is not None else defaults["shift"],
    }
    if kind == "video":
        values.update(
            FRAMES=frames if frames is not None else defaults["frames"],
            FPS=fps if fps is not None else defaults["fps"],
            CFG=cfg_scale if cfg_scale is not None else defaults["cfg"],
            SPLIT=steps // 2,
        )
    elif kind == "3d":
        if not input_image:
            raise RuntimeError(f"{prof['key']} is image-to-3D; pass an input image")
        values["INPUT"] = _stage_input(input_image, cfg)
    graph = render(prof, values)
    base = f"http://127.0.0.1:{server.port_for(prof, cfg)}"

    r = httpx.post(f"{base}/prompt", json={"prompt": graph, "client_id": uuid.uuid4().hex}, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"comfyui rejected the workflow: {json.dumps(r.json())[:1500]}")
    pid = r.json()["prompt_id"]
    print(f"{prof['key']} generating ({kind}, {seed=}); this takes a while on the Spark", flush=True)

    # v0.47 writes the history entry only when the prompt finishes (execution.py
    # task_done): no entry while it runs, then completed True on success or
    # status_str error with the failure messages. A dead connection mid-wait is
    # a blip, not an answer: keep polling until the deadline.
    deadline = time.time() + timeout
    started = time.time()
    while True:
        try:
            entry = (httpx.get(f"{base}/history/{pid}", timeout=15).json() or {}).get(pid) or {}
        except (httpx.TransportError, ValueError):
            entry = {}
        status = entry.get("status", {})
        if status.get("completed") or status.get("status_str") == "error":
            break
        if time.time() > deadline:
            raise RuntimeError(f"{prof['key']} did not finish within {timeout // 60} minutes; see: frank logs comfy")
        time.sleep(3)
        if int(time.time() - started) % 60 < 4:
            print(f"  still generating... {int(time.time() - started)} s", flush=True)
    if entry.get("status", {}).get("status_str") != "success":
        messages = entry.get("status", {}).get("messages") or []
        raise RuntimeError(f"{prof['key']} generation failed: {json.dumps(messages)[:1500]}")

    # v0.47 keys a finished run's outputs by node id ({"10": {"images": [...]}},
    # execution.py collects each node's ui output); SaveImage and SaveVideo both
    # list their saved files under "images" with type "output".
    outputs = [(i["filename"], i.get("subfolder", ""))
               for node in entry.get("outputs", {}).values() if isinstance(node, dict)
               for key in ("images", "videos", "3d") for i in node.get(key, [])
               if isinstance(i, dict) and i.get("type") == "output"]
    if not outputs:
        raise RuntimeError(f"{prof['key']} finished but wrote no output")

    ext = Path(outputs[0][0]).suffix
    if out is None:
        out = Path.cwd() / f"{kind}-{seed}{ext}"
    elif out.is_dir():
        out = out / f"{kind}-{seed}{ext}"
    paths = []
    for n, (filename, subfolder) in enumerate(outputs):
        blob = httpx.get(f"{base}/view", params={"filename": filename, "subfolder": subfolder, "type": "output"}, timeout=120)
        blob.raise_for_status()
        dest = out if n == 0 else out.with_suffix(f"-{n}{ext}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(blob.content)
        paths.append(dest)
    return paths
