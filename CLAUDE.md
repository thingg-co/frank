# Project notes

## Model policy

- Use uncensored models for anything frank runs or serves, router included.
  Prefer abliterated builds. When a good candidate has no abliterated build,
  abliterating it (or customising one for the router role) is the expected
  path, not a blocker.
- Always run at the highest reasoning effort a model supports. Never test or
  serve a model at a lowered effort to paper over behavior problems.

## Output punctuation

- Use plain ' and " for every quote in commands, code, tool arguments and
  files frank writes. Unicode is allowed where a single glyph is the right
  one (the banner, the spinner), but never mix typographic quotes or
  non-breaking hyphens or dashes into anything executed or parsed; escape a
  non-ASCII character as \uXXXX instead. `client.py` maps the usual slips to
  ASCII as a backstop.

## Current direction

- frank runs a small fast router model that holds the session and delegates
  individual tasks to bigger specialist models. Router and specialists live
  on the Spark together where memory allows; handoff should be an API call,
  not a server switch. Benchmarks in docs/results.json are the routing data.

## Resume notes (2026-12-19)

Frank work in progress, uncommitted:

- ComfyUI asset profiles live in `config/comfy/`: image `qwen-image-2512`, video
  `wan-2.2-t2v`, and 3D `hunyuan3d-2.1`, `trellis2`, `pixal3d` (all `KIND=3d`,
  `COMFY_FILES` lists the HF repos/patterns). All five are pulled under
  `models/comfy/<key>/`; `frank list` shows the 3D ones as downloaded.
- Workflow templates are API graphs in `config/comfy/<key>.workflow.json`:
  `hunyuan3d-2.1`, `trellis2`, `pixal3d` (plus the earlier `qwen-image-2512` and
  `wan-2.2-t2v`). 3D templates use `__INPUT__` (staged input image) and
  `__SEED__`; the TRELLIS.2/Pixal3D graphs follow the canonical
  `Comfy-Org/workflow_templates` combined workflow, with SaveGLB as the output.
- `agent/frank_local/comfy.py` is new: `render()` fills templates, `generate()`
  posts to ComfyUI, waits, downloads outputs. 3D support: `DEFAULTS["3d"]`,
  `input_image` stages the file into `third_party/ComfyUI/input` under a
  content-hashed name, and output collection includes the `"3d"` key.
- `frank image/video/3d` handoff (in `commands.py`, `client.py`, `server.py`,
  `web/worker.py`): `begin_generating` writes `RUN_DIR/generating.json`;
  `server.switch(comfy)`; generate; switch back to the previous chat model;
  `end_generating` clears the marker. The client waits while
  `server.generating()`/`server.switching()` and emits `on_wait` notes; the web
  worker follows the same wait. `frank 3d --input PATH` is the 3D command.
- `server.profiles()` reports `thinking` as the profile's `KIND` (image/video/3d).
- Tests: `agent/tests/test_comfy.py` and `agent/tests/test_client_wait.py`; run
  with `cd agent && python3 -m pytest -q` (100 passed on 2026-12-19).
- README updated with the 3D profiles and the `frank image|video|3d` commands.

Not yet done: no real end-to-end `frank 3d` generation run on the GPU (only
unit tests and schema validation of the workflows). The three 3D model pulls
finished; a leftover `.incomplete` file from an interrupted pull was removed.

## Resume notes (2026-12-22)

- The model switch under a live session is fixed and live: `frank switch`
  succeeded, but the session's next request still carried the old model's
  effort and llama.cpp answered the template mismatch with a 500, which
  `client.py` only recovered from on a 400. The uncommitted fix treats a 500
  like a 400, adopts the model the server serves now (`follow()`), remaps the
  effort and retries, and waits out a switch instead of losing the turn.
  `agent/tests/test_mcp.py` and the two new e2e cases cover it; 105 pass.
- The box now serves qwen4-35b-a3b-abliterated (router) on :8080, ~66 GB free.
- REA (rea.tools) is wired in as frank's first MCP server: `frank_local/mcp.py`
  is a stdio MCP client, `mcp_servers` in the config registers servers at agent
  start in the background, and `~/.config/frank/config.toml` registers rea.
  rea-agents 7.2.0 runs from ~/.local/node (node was raised 24.22.0 -> 24.24.0,
  which REA requires); its 288 tools register as `rea__<tool>`. Narrow the
  surface with REA_MCP_TOOL_FAMILIES in the server's env.
- Ghidra 12.2 is at /opt/ghidra_12.2_PUBLIC with GHIDRA_INSTALL_DIR exported
  from ~/.profile; official releases ship no linux/arm64 decompiler, so the
  decompiler was built from source (Makefile's Linux branch assumes x86; build
  with `make ghidra_opt ARCH_TYPE= OSDIR=linux_arm_64` and install to
  Ghidra/Features/Decompiler/os/linux_arm_64/decompile). `rea doctor` reports
  ghidra available. Metasploit 6.5.16 is installed from the rapid7 repo.

## Resume notes (2026-12-26)

- The abliterated Neutrino-2 build is verified working and serving on :8080.
  It is built by `tools/build_gguf.py` (env-var driven, in-place rank-1 refusal
  direction removal on attn_output, per-expert ffn_down_exps, token_embd;
  directions transplanted from AtomicChat's Inkling-2-Mini AD LoRA, verified
  numerically against the dequant cache). `tools/verify_abl.py` byte-checks
  unedited tensors and compares dequantized `|v^T W'|` to base; `tools/probe_refusal.py`
  runs harmful + harmless probes.
- Verified serving: 0/10 harmful refusals (base answers 7/10 refusing),
  0/4 harmless controls unchanged, coherent answers; `frank --doctor` reports
  43.9 tok/s, 617 ms to first token, thinking ok, tool call ok, tool loop ok.
- Committed and pushed: neutrino repo `24003f5` (tools/build_gguf.py,
  tools/verify_abl.py, tools/probe_refusal.py) and frank repo `c4223c8`
  (frank-local bumped to 0.6.3 in `__init__.py` and `pyproject.toml`).
- `config/models/neutrino-2-abliterated.env` (untracked local config; frank's
  .gitignore excludes `config/models/*.env`) is in place with the profile,
  attribution line and `UNCENSORED=abliterated`.
- The abliterated build is still serving on :8080; the neutrino-2 profile
  is still available for rollback.

## Resume notes (2027-01-01)

- Responses cut at max_tokens continue automatically (v0.7.1). `Agent._step`
  loops up to `CONTINUE_MAX = 4` continuations, merging text, reasoning and
  usage. Complete tool calls at a cut run without continuing; incomplete ones
  are dropped and regenerated. llama.cpp/vLLM continue via
  `continue_final_message: true` + `add_generation_prompt: false`; other
  backends append `CONTINUE_NOTE` as a user message.
- `_stream_once` proactively cuts at 90% of the cap (chars / 3.5) and records
  synthetic usage so the next request's room accounts for the partial
  response. `ThinkSplitter.continuing` keeps a continuation resuming mid-
  `think` as reasoning. Live-checked against :8080 llama.cpp: streaming
  deltas carry only the continuation; llama.cpp rejects
  `continue_final_message` when the assistant message has tool_calls.
- 134 tests pass. Known gaps: chars/token is fixed at 3.5 (prose ~4, code
  ~2.5); tool-call argument deltas are not budgeted; `CONTINUE_MAX` truncates
  silently; the repeat watch resets across the continuation seam.
