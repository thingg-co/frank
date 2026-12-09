"""Switch the model the agent talks to, across the profiles frank knows.

The server serves one model at a time, so switching means stopping and
restarting it with another profile. Everything goes through the control API
(the chat page's /api/control): on the Spark that is just localhost, anywhere
else it is the same calls over the network. Generation profiles (comfy) switch
too, but they leave no chat server behind: the session pauses until a chat
profile is switched back in.
"""

from __future__ import annotations

import time
import urllib.parse

import httpx

from .config import Settings

_WEB_PORT = 8089  # the chat page's own default (web_port); it serves the control API


class ModelSwitchError(Exception):
    """A model switch could not be done; the message says why."""


def panel_url(settings: Settings) -> str:
    """The chat page, which serves the control API: same host as the model server."""
    host = urllib.parse.urlsplit(settings.base_url).hostname or ""
    if not host:
        raise ModelSwitchError(f"cannot find the chat page from base_url {settings.base_url!r}")
    return f"http://{host}:{getattr(settings, 'web_port', _WEB_PORT)}"


def list_profiles(settings: Settings) -> list[dict]:
    """The control API's own view: it knows about pulls in progress too."""
    try:
        r = httpx.get(f"{panel_url(settings)}/api/control", timeout=5)
        r.raise_for_status()
        data = r.json()
    except (httpx.HTTPError, ValueError) as e:
        raise ModelSwitchError(
            f"could not reach the chat page at {panel_url(settings)}: {e};\n"
            "start it on the Spark (frank start c) or run the switch there"
        ) from e
    return [{
        "backend": p["backend"], "key": p["key"], "served": p["served"],
        "title": p["title"], "detail": p.get("detail", ""),
        "downloaded": p["downloaded"], "kind": p.get("kind", "chat"),
        "ctx": p.get("ctx") or 0, "min_free_gb": p.get("min_free_gb") or 0,
    } for p in data.get("profiles", [])]


def menu_profiles(settings: Settings) -> list[dict]:
    """Profiles in the order /model shows and numbers them: downloadable
    first, then the rest, each group by title. The numbers are how the menu
    is used, so the sort has to be the one place that decides it."""
    return sorted(list_profiles(settings),
                  key=lambda p: (not p["downloaded"], p["title"].lower()))


def _switch_via_panel(settings: Settings, prof: dict, key: str) -> None:
    url = panel_url(settings)
    body = {"action": "switch", "backend": prof["backend"], "profile": key}
    try:
        r = httpx.post(f"{url}/api/control/action", json=body, headers={"X-Frank-Panel": "1"}, timeout=10)
        if r.status_code != 200:
            try:
                why = r.json().get("error", f"the chat page said HTTP {r.status_code}")
            except ValueError:
                why = f"the chat page said HTTP {r.status_code}"
            raise ModelSwitchError(why)
    except httpx.HTTPError as e:
        raise ModelSwitchError(f"could not ask the chat page at {url}: {e}") from e
    # the page runs the switch as one job; wait for it to finish
    deadline = time.time() + 1800
    while time.time() < deadline:
        try:
            st = httpx.get(f"{url}/api/control", timeout=10).json()
        except (httpx.HTTPError, ValueError) as e:
            raise ModelSwitchError(f"lost the chat page while switching: {e}") from e
        job = st.get("job", {})
        if not job.get("running"):
            code = job.get("exit_code")
            if code not in (None, 0):
                tail = (job.get("log") or "").strip()[-800:]
                raise ModelSwitchError(f"the switch failed:\n{tail}")
            return
        time.sleep(5)
    raise ModelSwitchError("the switch is still running after 30 minutes; see the control page")


def wait_for_model(client, expected: str, timeout: int = 600) -> str:
    """The new model id as the server serves it, once it answers /v1/models."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        info = client.probe()
        models = info.get("models", [])
        if expected in models:
            return expected
        if models:
            return models[0]
        time.sleep(5)
    raise ModelSwitchError(
        f"{expected} did not come up within {timeout // 60} minutes; check the server logs"
    )


def switch_to(settings: Settings, key: str, client) -> str:
    """Restart the server with the profile `key` and return the model id it serves.

    A comfy profile leaves no chat server: the switch still happens, and the
    caller is told what serves now, but the session cannot talk until a chat
    profile is switched back in.
    """
    profs = list_profiles(settings)
    prof = next((p for p in profs if p["key"] == key), None)
    if prof is None:
        raise ModelSwitchError(f"unknown profile {key!r}; /model lists them")
    if not prof.get("downloaded"):
        raise ModelSwitchError(
            f"{key} is not downloaded yet; pull it first (frank pull {key}, or the control page)"
        )
    _switch_via_panel(settings, prof, key)
    if prof["backend"] == "comfy":
        return prof["served"]
    return wait_for_model(client, prof["served"])
