"""The ComfyUI client and the frank image/video flow, against a mock ComfyUI."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from frank_local import comfy, commands, server

PNG = bytes.fromhex("89504e470d0a1a0a")

IMAGE_TEMPLATE = '''
{
  "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "m.safetensors", "weight_dtype": "default"}},
  "2": {"class_type": "EmptyLatentImage", "inputs": {"width": __WIDTH__, "height": __HEIGHT__, "batch_size": 1}},
  "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "__PROMPT__"}},
  "4": {"class_type": "KSampler", "inputs": {"seed": __SEED__, "steps": __STEPS__, "model": ["1", 0]}}
}
'''


def make_tree(tmp_path, template=IMAGE_TEMPLATE, key="tiny"):
    for d in ("spark", "config/models", "config/vllm", "config/comfy", "models"):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    (tmp_path / "config" / "spark.env").write_text(f"MODELS_DIR={tmp_path / 'models'}\nCOMFY_PORT=8188\n")
    (tmp_path / "config" / "comfy" / f"{key}.env").write_text("KIND=image\nMIN_FREE_GB=1\n")
    (tmp_path / "config" / "comfy" / f"{key}.workflow.json").write_text(template)
    return tmp_path


class MockComfy(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, obj, code=200):
        body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/prompt":
            return self._send({"error": "unknown path"}, 404)
        graph = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["prompt"]
        self.server.graphs.append(graph)
        self._send({"prompt_id": "pid-1"})

    def do_GET(self):
        if self.path.startswith("/history/"):
            self.server.polls += 1
            if self.server.polls <= self.server.blips:
                if self.server.polls == 1:
                    self.close()  # a dropped connection mid-wait: keep polling
                    self.close_connection = True
                    return
                return self._send({})  # v0.47 writes the entry only when the prompt finishes
            status = ({"status_str": "error", "completed": False, "messages": [["execution_error", {"exception_message": "CUDA out of memory"}]]}
                      if self.server.fail else
                      {"status_str": "success", "completed": True, "messages": []})
            # v0.47 keys a finished run's outputs by node id (execution.py task_done)
            key = self.server.output_key
            return self._send({"pid-1": {"status": status, "outputs": {"10": {key: [{"filename": self.server.output_name, "subfolder": "frank", "type": "output"}]}}}})
        if self.path.startswith("/view"):
            return self._send(self.server.body)
        self._send({}, 404)


@pytest.fixture
def mock_comfy():
    srv = HTTPServer(("127.0.0.1", 0), MockComfy)
    srv.graphs, srv.fail, srv.blips, srv.polls = [], False, 0, 0
    srv.output_key, srv.output_name, srv.body = "images", "frank-0001.png", PNG
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def prof(key="tiny", kind="image"):
    return {"backend": "comfy", "key": key, "kind": kind, "downloaded": True, "title": key}


def real_tree():
    """The tree this package was installed from: the templates ship with it."""
    return Path(server.__file__).resolve().parents[2]


def test_real_image_template_renders(monkeypatch):
    monkeypatch.setenv("FRANK_TREE", str(real_tree()))
    values = {"PROMPT": 'a fox\'s "poster", 1024-wide', "NEGATIVE": "", "SEED": 7, "STEPS": 20,
              "WIDTH": 1024, "HEIGHT": 1024, "SHIFT": 3.1}
    graph = comfy.render(prof("qwen-image-2512"), values)
    assert json.loads(json.dumps(graph))  # round-trips: valid structure
    assert graph["4"]["inputs"]["text"] == 'a fox\'s "poster", 1024-wide'
    assert graph["8"]["inputs"]["seed"] == 7 and graph["8"]["inputs"]["steps"] == 20
    assert not [n for n in json.dumps(graph).split() if "__" in n]


def test_real_3d_templates_render(monkeypatch):
    monkeypatch.setenv("FRANK_TREE", str(real_tree()))
    for key in ("hunyuan3d-2.1", "trellis2", "pixal3d"):
        values = {"PROMPT": "", "NEGATIVE": "", "SEED": 11, "STEPS": 12,
                  "WIDTH": 1024, "HEIGHT": 1024, "SHIFT": 5.0, "INPUT": "frank-abc.png"}
        graph = comfy.render(prof(key, "3d"), values)
        assert json.loads(json.dumps(graph))  # round-trips: valid structure
        assert any(n["class_type"] == "LoadImage" and n["inputs"]["image"] == "frank-abc.png"
                   for n in graph.values())
        assert any(n["class_type"] == "KSampler" and n["inputs"]["seed"] == 11
                   for n in graph.values())
        assert not [n for n in json.dumps(graph).split() if "__" in n]


def test_real_video_template_renders(monkeypatch):
    monkeypatch.setenv("FRANK_TREE", str(real_tree()))
    values = {"PROMPT": "waves", "NEGATIVE": "", "SEED": 3, "STEPS": 40, "WIDTH": 832, "HEIGHT": 480,
              "SHIFT": 8.0, "FRAMES": 49, "FPS": 16, "CFG": 3.5, "SPLIT": 20}
    graph = comfy.render(prof("wan-2.2-t2v", "video"), values)
    assert graph["7"]["inputs"]["length"] == 49
    assert graph["9"]["inputs"]["end_at_step"] == 20 and graph["11"]["inputs"]["start_at_step"] == 20


def test_render_rejects_unfilled_placeholders(tmp_path, monkeypatch):
    make_tree(tmp_path, template='{"1": {"class_type": "X", "inputs": {"w": __MYSTERY__}}}')
    monkeypatch.setenv("FRANK_TREE", str(tmp_path))
    with pytest.raises(RuntimeError, match="MYSTERY"):
        comfy.render(prof(), {"WIDTH": 8, "HEIGHT": 8, "PROMPT": "p", "SEED": 1, "STEPS": 4})


def test_generate_posts_polls_and_downloads(tmp_path, monkeypatch, mock_comfy):
    make_tree(tmp_path)
    monkeypatch.setenv("FRANK_TREE", str(tmp_path))
    port = mock_comfy.server_address[1]
    monkeypatch.setattr(server, "port_for", lambda p, cfg=None: port)
    monkeypatch.setattr(comfy.time, "sleep", lambda s: None)  # v0.47: no entry until done, blips happen
    mock_comfy.blips = 2  # one dropped connection, one poll before the entry exists
    out = tmp_path / "fox.png"
    paths = comfy.generate(prof(), "a red fox reading a book", cfg={"COMFY_PORT": "0"}, out=out, seed=42)
    assert paths == [out] and out.read_bytes() == PNG
    assert mock_comfy.polls >= 3
    sent = mock_comfy.graphs[0]
    assert any(n["inputs"].get("text") == "a red fox reading a book" for n in sent.values())
    assert any(n["inputs"].get("seed") == 42 for n in sent.values())


THREE_D_TEMPLATE = '''
{
  "1": {"class_type": "LoadImage", "inputs": {"image": "__INPUT__"}},
  "2": {"class_type": "KSampler", "inputs": {"seed": __SEED__, "steps": __STEPS__, "model": ["1", 0]}}
}
'''


def test_generate_3d_stages_input_and_downloads(tmp_path, monkeypatch, mock_comfy):
    make_tree(tmp_path, template=THREE_D_TEMPLATE, key="hunyuan3d-2.1")
    monkeypatch.setenv("FRANK_TREE", str(tmp_path))
    monkeypatch.setattr(server, "port_for", lambda p, cfg=None: mock_comfy.server_address[1])
    monkeypatch.setattr(comfy.time, "sleep", lambda s: None)
    mock_comfy.output_key, mock_comfy.output_name, mock_comfy.body = "3d", "frank-0001.glb", b"glTF"
    src = tmp_path / "fox.png"
    src.write_bytes(b"not-a-real-png")
    out = tmp_path / "fox.glb"
    paths = comfy.generate(prof("hunyuan3d-2.1", "3d"), "", cfg={"COMFY_PORT": "0"},
                           input_image=src, out=out, seed=42)
    assert paths == [out] and out.read_bytes() == b"glTF"
    staged = next((tmp_path / "third_party" / "ComfyUI" / "input").iterdir())
    assert staged.read_bytes() == b"not-a-real-png"
    sent = mock_comfy.graphs[0]
    assert any(n["inputs"].get("image") == staged.name for n in sent.values())
    assert any(n["inputs"].get("seed") == 42 for n in sent.values())


def test_generate_3d_needs_input(tmp_path, monkeypatch):
    make_tree(tmp_path, template=THREE_D_TEMPLATE, key="hunyuan3d-2.1")
    monkeypatch.setenv("FRANK_TREE", str(tmp_path))
    with pytest.raises(RuntimeError, match="input image"):
        comfy.generate(prof("hunyuan3d-2.1", "3d"), "", cfg={})


def test_generate_raises_on_failed_history(tmp_path, monkeypatch, mock_comfy):
    make_tree(tmp_path)
    monkeypatch.setenv("FRANK_TREE", str(tmp_path))
    mock_comfy.fail = True
    monkeypatch.setattr(server, "port_for", lambda p, cfg=None: mock_comfy.server_address[1])
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        comfy.generate(prof(), "big scene", cfg={}, out=tmp_path / "x.png")


LLAMA = {"backend": "llama", "key": "qwen3.8-flash-next-abliterated"}


@pytest.fixture
def wired_commands(monkeypatch, tmp_path):
    """frank image/video against a fake control plane: switch is recorded, generate is plugged in."""
    calls = []
    monkeypatch.setattr(server, "config", lambda: {"COMFY_PORT": "8188", "RUN_DIR": str(tmp_path / "run")})
    monkeypatch.setattr(server, "profiles", lambda cfg=None: [prof("qwen-image-2512")])
    monkeypatch.setattr(server, "current", lambda cfg=None: LLAMA)
    monkeypatch.setattr(server, "port_for", lambda p, cfg=None: 8188)
    monkeypatch.setattr(server, "switch", lambda key, long=None, cfg=None: calls.append(key) or prof(key))
    return calls


def test_cmd_image_generates_then_switches_back(monkeypatch, wired_commands, tmp_path):
    monkeypatch.chdir(tmp_path)
    seen = {}

    def spy(p, prompt, cfg=None, **kw):
        seen["marker"] = server.generating()
        return [tmp_path / "image-42.png"]

    monkeypatch.setattr(comfy, "generate", spy)
    assert commands.cmd_image(["a", "red", "fox", "--seed", "42"]) == 0
    assert wired_commands == ["qwen-image-2512", "qwen3.8-flash-next-abliterated"]
    assert seen["marker"] and seen["marker"]["return_to"] == "qwen3.8-flash-next-abliterated"
    assert server.generating() is None  # cleared after the switch back


def test_cmd_image_switches_back_after_a_failed_generation(monkeypatch, wired_commands, tmp_path):
    monkeypatch.chdir(tmp_path)

    def boom(p, prompt, cfg=None, **kw):
        raise RuntimeError("comfyui died")

    monkeypatch.setattr(comfy, "generate", boom)
    assert commands.cmd_image(["a fox"]) == 1
    assert wired_commands == ["qwen-image-2512", "qwen3.8-flash-next-abliterated"]


def test_cmd_image_leaves_comfy_alone_when_it_was_already_serving(monkeypatch, wired_commands, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(server, "current", lambda cfg=None: {"backend": "comfy", "key": "qwen-image-2512"})
    monkeypatch.setattr(comfy, "generate", lambda p, prompt, cfg=None, **kw: [tmp_path / "i.png"])
    assert commands.cmd_image(["a fox"]) == 0
    assert wired_commands == ["qwen-image-2512"]


def test_cmd_3d_needs_input(monkeypatch, wired_commands, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    assert commands.cmd_3d([]) == 2
    assert "--input" in capsys.readouterr().err
    assert wired_commands == []


def test_cmd_3d_passes_input_and_switches_back(monkeypatch, wired_commands, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(server, "profiles", lambda cfg=None: [prof("hunyuan3d-2.1", "3d")])
    seen = {}

    def spy(p, prompt, cfg=None, **kw):
        seen["input"] = kw.get("input_image")
        return [tmp_path / "3d-42.glb"]

    monkeypatch.setattr(comfy, "generate", spy)
    src = tmp_path / "fox.png"
    assert commands.cmd_3d(["--input", str(src), "--seed", "42"]) == 0
    assert seen["input"] == src
    assert wired_commands == ["hunyuan3d-2.1", "qwen3.8-flash-next-abliterated"]
