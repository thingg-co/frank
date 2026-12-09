import os
from pathlib import Path

import pytest

from frank_local.config import Settings
from frank_local import server
from frank_local.models import ModelSwitchError, panel_url, switch_to


def write_env(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def make_tree(tmp_path) -> Path:
    """A tree the control plane accepts: spark/ and config/ directories."""
    (tmp_path / "spark").mkdir(parents=True, exist_ok=True)
    (tmp_path / "config").mkdir(parents=True, exist_ok=True)
    return tmp_path


def test_read_env_parses_quotes_and_comments(tmp_path):
    f = write_env(tmp_path / "m.env", (
        'TITLE="Qwen3.8-Flash-Next abliterated"\n'
        "HF_REPO=SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF\n"
        "CTX=500000                  # 262144 native\n"
        "DETAIL='125B, 6B active'\n"
        "# a comment line\n"
    ))
    assert server.read_env(f) == {
        "TITLE": "Qwen3.8-Flash-Next abliterated",
        "HF_REPO": "SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF",
        "CTX": "500000",
        "DETAIL": "125B, 6B active",
    }


def test_tree_root_honours_frank_tree(tmp_path, monkeypatch):
    make_tree(tmp_path)
    monkeypatch.setenv("FRANK_TREE", str(tmp_path))
    assert server.tree_root() == tmp_path
    monkeypatch.delenv("FRANK_TREE")
    # without the tree, and no ~/Development/frank, nothing
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "nonexistent-home")
    assert server.tree_root() is None


def test_profiles_parse_all_backends(tmp_path, monkeypatch):
    """server.profiles reads the tree at call time, so FRANK_TREE decides what it sees."""
    make_tree(tmp_path)
    write_env(tmp_path / "config" / "models" / "deepseek-v4-flash.env", (
        "ALIAS=deepseek-v4-flash\nHF_INCLUDE=\"UD-IQ3_XXS/*\"\nMODEL_DIR=deepseek-v4-flash\n"
    ))
    write_env(tmp_path / "config" / "models" / "qwen3.8-flash-next-abliterated.env", (
        "ALIAS=qwen3.8-flash-next-abliterated\nHF_INCLUDE=\"IQ3_S/*\"\n"
    ))
    write_env(tmp_path / "config" / "vllm" / "qwen3.8-27b.env", "SERVED_NAME=qwen3.8-27b\nPULL=1\n")
    write_env(tmp_path / "config" / "comfy" / "flux-2-dev.env", (
        'TITLE="FLUX.2 dev"\nKIND=image\nCOMFY_FILES="diffusion_models|black-forest-labs/FLUX.2-dev|*.safetensors"\n'
    ))
    ds = tmp_path / "models" / "deepseek-v4-flash" / "UD-IQ3_XXS"
    ds.mkdir(parents=True)
    (ds / "m-00001-of-00002.gguf").write_bytes(b"x")
    (ds / "m-00002-of-00002.gguf").write_bytes(b"x")
    ab = tmp_path / "models" / "qwen3.8-flash-next-abliterated" / "IQ3_S"
    ab.mkdir(parents=True)
    (ab / "q-00001-of-00002.gguf").write_bytes(b"x")
    (ab / "q-00002-of-00002.gguf").write_bytes(b"x")
    (tmp_path / "models" / "comfy" / "flux-2-dev" / "diffusion_models" / "flux2.safetensors").parent.mkdir(parents=True)
    (tmp_path / "models" / "comfy" / "flux-2-dev" / "diffusion_models" / "flux2.safetensors").write_bytes(b"x")
    monkeypatch.setenv("FRANK_TREE", str(tmp_path))

    profs = {p["key"]: p for p in server.profiles(server.config())}
    assert set(profs) == {"deepseek-v4-flash", "qwen3.8-flash-next-abliterated", "qwen3.8-27b", "flux-2-dev"}
    assert profs["deepseek-v4-flash"]["backend"] == "llama"
    assert profs["deepseek-v4-flash"]["downloaded"] is True
    assert profs["qwen3.8-flash-next-abliterated"]["downloaded"] is True
    assert profs["qwen3.8-27b"]["backend"] == "vllm"
    assert profs["qwen3.8-27b"]["downloaded"] is False
    assert profs["flux-2-dev"]["backend"] == "comfy"
    assert profs["flux-2-dev"]["kind"] == "image"
    assert profs["flux-2-dev"]["downloaded"] is True


def test_profiles_missing_part_is_not_downloaded(tmp_path, monkeypatch):
    make_tree(tmp_path)
    write_env(tmp_path / "config" / "models" / "m.env", 'HF_INCLUDE="Q/*"\n')
    d = tmp_path / "models" / "m" / "Q"
    d.mkdir(parents=True)
    (d / "m-00001-of-00003.gguf").write_bytes(b"x")  # two parts missing
    monkeypatch.setenv("FRANK_TREE", str(tmp_path))
    profs = server.profiles(server.config())
    assert profs[0]["downloaded"] is False


def test_panel_url_is_the_chat_pages_port():
    assert panel_url(Settings(base_url="http://omega.local:8080/v1")) == "http://omega.local:8089"
    assert panel_url(Settings(base_url="http://127.0.0.1:8080/v1")) == "http://127.0.0.1:8089"


def _mock_control(monkeypatch, profiles, job=None):
    """The chat page answers /api/control with these profiles and a finished job."""
    import frank_local.models as m

    class Resp:
        status_code = 200

        def json(self):
            return {"ok": True}

    class State:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"profiles": profiles, "job": job or {"running": False, "exit_code": 0, "log": ""}}

    monkeypatch.setattr(m.httpx, "post", lambda url, **kw: Resp())
    monkeypatch.setattr(m.httpx, "get", lambda url, **kw: State())
    return m


def test_switch_to_via_control_api(monkeypatch):
    settings = Settings(base_url="http://127.0.0.1:8080/v1")
    m = _mock_control(monkeypatch, [{
        "backend": "llama", "key": "m", "served": "m", "title": "m",
        "detail": "", "downloaded": True, "kind": "chat",
    }])
    monkeypatch.setattr("frank_local.models.wait_for_model", lambda client, expected, timeout=600: expected)
    assert switch_to(settings, "m", None) == "m"


def test_switch_to_unknown_profile(monkeypatch):
    settings = Settings(base_url="http://127.0.0.1:8080/v1")
    _mock_control(monkeypatch, [])
    with pytest.raises(ModelSwitchError, match="unknown profile"):
        switch_to(settings, "nope", None)


def test_switch_to_not_downloaded(monkeypatch):
    settings = Settings(base_url="http://127.0.0.1:8080/v1")
    _mock_control(monkeypatch, [{
        "backend": "llama", "key": "m", "served": "m", "title": "m",
        "detail": "", "downloaded": False, "kind": "chat",
    }])
    with pytest.raises(ModelSwitchError, match="not downloaded"):
        switch_to(settings, "m", None)


def test_menu_profiles_numbers_downloaded_first_by_title(monkeypatch):
    import frank_local.models as m
    rows = [
        {"backend": "llama", "key": "z", "served": "z", "title": "Zeta", "detail": "", "downloaded": True, "kind": "chat", "ctx": 0, "min_free_gb": 0},
        {"backend": "vllm", "key": "a", "served": "a", "title": "alpha", "detail": "", "downloaded": False, "kind": "chat", "ctx": 0, "min_free_gb": 0},
        {"backend": "comfy", "key": "c", "served": "comfy/c", "title": "Beta", "detail": "", "downloaded": True, "kind": "image", "ctx": 0, "min_free_gb": 0},
    ]
    monkeypatch.setattr(m, "list_profiles", lambda settings: rows)
    assert [p["key"] for p in m.menu_profiles(None)] == ["c", "z", "a"]


def _patch_switch(monkeypatch, a, b, healthy, unit_states, env_writes):
    monkeypatch.setattr(server, "profile", lambda key, cfg=None: b if key == "b" else a)
    monkeypatch.setattr(server, "current", lambda cfg=None: a)
    monkeypatch.setattr(server, "unit_state", unit_states)
    monkeypatch.setattr(server, "stop", lambda u: None)
    monkeypatch.setattr(server, "restart", lambda u: None)
    monkeypatch.setattr(server, "write_spark_env", lambda cfg, kv: env_writes.append(kv))
    monkeypatch.setattr(server, "wait_healthy", lambda prof, secs=1800, cfg=None, watch_unit=None: healthy(prof))
    monkeypatch.setattr(server, "check_margin", lambda unit: True)


def test_switch_failure_reverts_to_the_previous_profile(monkeypatch):
    a = {"backend": "llama", "key": "a", "served": "a", "title": "A", "downloaded": True, "kind": "chat"}
    b = {"backend": "llama", "key": "b", "served": "b", "title": "B", "downloaded": True, "kind": "chat"}
    env_writes = []
    _patch_switch(monkeypatch, a, b,
                  healthy=lambda prof: prof["key"] == "a",           # the new one never answers, the old one does again
                  unit_states=lambda u: "active",
                  env_writes=env_writes)
    with pytest.raises(RuntimeError) as e:
        server.switch("b", cfg={})
    assert "did not become healthy" in str(e.value) and "reverted to llama/a" in str(e.value)
    assert env_writes == [{"BACKEND": "llama", "MODEL": "b"}, {"BACKEND": "llama", "MODEL": "a"}]


def test_switch_failure_without_a_previous_server_does_not_revert(monkeypatch):
    a = {"backend": "llama", "key": "a", "served": "a", "title": "A", "downloaded": True, "kind": "chat"}
    b = {"backend": "llama", "key": "b", "served": "b", "title": "B", "downloaded": True, "kind": "chat"}
    env_writes = []
    _patch_switch(monkeypatch, a, b,
                  healthy=lambda prof: False,
                  unit_states=lambda u: "inactive",                   # nothing was serving before
                  env_writes=env_writes)
    with pytest.raises(RuntimeError) as e:
        server.switch("b", cfg={})
    assert "reverted" not in str(e.value)
    assert env_writes == [{"BACKEND": "llama", "MODEL": "b"}]


def test_switch_reports_a_dead_unit_from_the_journal(monkeypatch):
    a = {"backend": "llama", "key": "a", "served": "a", "title": "A", "downloaded": True, "kind": "chat"}
    b = {"backend": "llama", "key": "b", "served": "b", "title": "B", "downloaded": True, "kind": "chat"}
    llama = iter(["active", "failed"])                                # serving, then the new unit dies
    env_writes = []
    _patch_switch(monkeypatch, a, b,
                  healthy=lambda prof: prof["key"] == "a",
                  unit_states=lambda u: next(llama) if u == "llama-server" else "inactive",
                  env_writes=env_writes)
    monkeypatch.setattr(server, "unit_log", lambda u, lines=20: "ModuleNotFoundError: No module named 'yaml'")
    with pytest.raises(RuntimeError) as e:
        server.switch("b", cfg={})
    assert "did not start" in str(e.value) and "yaml" in str(e.value) and "reverted to llama/a" in str(e.value)
