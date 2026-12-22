"""Client-side waiting through model switches and generations (client._await_returned)."""

import os

import pytest

from frank_local import server
from frank_local.client import Client
from frank_local.config import Settings


@pytest.fixture
def clock(monkeypatch):
    """client.py's time module, with sleep advancing a fake clock."""
    t = [1000.0]
    monkeypatch.setattr("frank_local.client.time.time", lambda: t[0])

    def sleep(secs):
        t[0] += secs

    monkeypatch.setattr("frank_local.client.time.sleep", sleep)
    return t


def make_client(probes, notes=None):
    c = Client(Settings(model="m", base_url="http://127.0.0.1:9/v1"))
    c.probe = lambda: next(probes)
    c.on_wait = notes.append if notes is not None else None
    return c


@pytest.fixture
def quiet_server(tmp_path, monkeypatch):
    """No switch running, no generation marker, so the wait is the short grace."""
    cfg = {"RUN_DIR": str(tmp_path), "MODELS_DIR": str(tmp_path)}
    monkeypatch.setattr(server, "config", lambda: cfg)
    monkeypatch.setattr(server, "current", lambda cfg=None: None)
    return cfg


def test_fails_fast_when_nothing_is_switching(quiet_server, clock):
    c = make_client(iter([{"models": []}, {"models": []}, {"models": []}, {"models": []}]))
    assert c._await_returned() is False


def test_waits_while_a_generation_is_marked(tmp_path, monkeypatch, clock):
    cfg = {"RUN_DIR": str(tmp_path), "MODELS_DIR": str(tmp_path)}
    monkeypatch.setattr(server, "config", lambda: cfg)
    server.begin_generating("qwen-image-2512", "qwen3.8-flash-next-abliterated", cfg)
    probes = iter([{"error": "conn refused", "models": []}, {"models": []}, {"models": ["qwen-image?"]}])
    notes = []
    c = make_client(probes, notes)
    assert c._await_returned() is True
    assert any("switching models" in n for n in notes), f"notes={notes}"
    assert any("back after" in n for n in notes), f"notes={notes}"
    server.end_generating(cfg)


def test_waits_while_a_unit_is_activating(tmp_path, monkeypatch, clock):
    cfg = {"RUN_DIR": str(tmp_path), "MODELS_DIR": str(tmp_path)}
    monkeypatch.setattr(server, "config", lambda: cfg)
    monkeypatch.setattr(server, "current", lambda cfg=None: {"backend": "llama", "key": "gpt-oss-20b"})
    monkeypatch.setattr(server, "unit_state", lambda unit: "activating")
    c = make_client(iter([{"models": ["m"]}]))
    assert c._await_returned() is True


def test_dead_generators_marker_is_cleaned_up(tmp_path, monkeypatch):
    cfg = {"RUN_DIR": str(tmp_path), "MODELS_DIR": str(tmp_path)}
    monkeypatch.setattr(server, "config", lambda: cfg)
    marker = tmp_path / "generating.json"
    marker.write_text('{"profile": "qwen-image-2512", "return_to": null, "pid": 2147483646}')
    assert server.generating() is None
    assert not marker.exists()  # stale marker removed, not left to rot


def test_marker_roundtrip(tmp_path, monkeypatch):
    cfg = {"RUN_DIR": str(tmp_path), "MODELS_DIR": str(tmp_path)}
    monkeypatch.setattr(server, "config", lambda: cfg)
    assert server.generating() is None
    server.begin_generating("wan-2.2-t2v", "coder-key", cfg)
    m = server.generating()
    assert m["profile"] == "wan-2.2-t2v" and m["return_to"] == "coder-key" and m["pid"] == os.getpid()
    server.end_generating(cfg)
    assert server.generating() is None
