
const $ = id => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
const tokens = n => !n ? "?" : n >= 1e6 ? (n / 1e6).toFixed(2).replace(/\.?0+$/, "") + "M" : Math.round(n / 1000) + "k";
let S = null, picked = null, pickedByUser = false;
$("chatlink").href = location.origin + "/";  // the chat page, same app

async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json", "X-Frank-Panel": "1" }, body: JSON.stringify(body) } : {});
  const data = await r.json().catch(() => ({ error: "HTTP " + r.status }));
  if (!r.ok) throw new Error(data.error || "HTTP " + r.status);
  return data;
}
async function act(body) {
  $("error").textContent = "";
  try { await api("/api/control/action", body); await refresh(); } catch (e) { $("error").textContent = e.message; }
}

function pill(text, cls) { return el("span", { className: "pill " + cls, textContent: text }); }
function serviceState(x) {
  if (x.up) return ["serving", "ok"];
  if (x.service === "active" || x.service === "activating") return ["loading", "warn"];
  if (x.service === "failed") return ["failed", "bad"];
  return [x.service === "unknown" ? "unknown" : "stopped", "muted"];
}
function currentProfile() {
  const c = S.config;
  return S.profiles.find(p => p.backend === c.backend && p.key === (c.backend === "vllm" ? c.vllm_profile : c.model));
}
function configuredContext() {
  const p = currentProfile(), long = S.config.vllm_long;
  if (!p) return null;
  return p.backend !== "vllm" || !long ? p.ctx : long === 1 ? p.long_ctx : long;
}

function renderStatus() {
  const m = S.main, [text, cls] = serviceState(m), mem = S.memory, box = $("status");
  const served = m.up ? m.models.join(", ") : (currentProfile() || {}).served || "?";
  const stat = (label, ...value) => el("div", { className: "stat" }, el("span", { textContent: label }), el("b", {}, ...value));
  box.replaceChildren(
    stat("main model, port " + m.port, served + " ", pill(text, cls)),
    stat(m.up ? "context window" : "context when it starts", tokens(m.up ? m.context : configuredContext()) + " tokens"),
  );
  if (mem.total_gb) {
    const used = mem.total_gb - mem.available_gb;
    const d = stat("memory", used.toFixed(0) + " of " + mem.total_gb.toFixed(0) + " GB in use");
    d.append(el("div", { className: "bar" }, el("i", { style: "width:" + Math.min(100, 100 * used / mem.total_gb) + "%" })));
    box.append(d);
  }
  $("host").textContent = S.host;
}

function renderDownloads() {
  const list = S.downloads || [], gb = n => (n / 1e9).toFixed(1);
  const at = t => new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
  $("downloads").hidden = !list.length;
  $("dl-clear").hidden = !list.some(d => d.state === "done" || d.state === "stopped");
  $("dl-note").hidden = !list.some(d => d.state === "downloading");
  $("dl").replaceChildren(...list.map(d => {
    const pct = d.total ? Math.min(100, 100 * d.done / d.total) : d.state === "done" ? 100 : 0;
    const size = gb(d.done) + (d.total ? " of " + gb(d.total) : "") + " GB on disk";
    let tag = "", right;
    if (d.state === "queued") {
      tag = pill("waiting", "muted");
      right = "waiting for the download ahead of it" + (d.done ? " · " + size : "");
    } else if (d.state === "downloading") {
      tag = d.total ? Math.floor(pct) + "%" : "";   // floor, so 100% only shows once it is all there
      right = size + (d.rate != null ? " · receiving " + (d.rate / 1e6).toFixed(0) + " MB/s" : "") + (d.eta ? " · done ~" + at(d.eta) : "");
    } else if (d.state === "finishing") {
      tag = pill("finishing", "ok");
      right = gb(d.done) + " GB on disk · the pull is wrapping up";
    } else if (d.state === "done") {
      tag = pill("downloaded", "ok");
      right = gb(d.done) + " GB on disk" + (d.ended ? " · finished " + at(d.ended) : "");
    } else {
      tag = pill("stopped at " + Math.floor(pct) + "%", "warn");
      right = size + (d.ended ? " · stopped " + at(d.ended) : "");
    }
    return el("div", { className: "dl " + d.state + (d.state === "downloading" && d.rate > 1e5 ? " active" : "") },
      el("div", { className: "line" }, el("b", {}, d.key + "  ", tag), el("span", { className: "muted", textContent: right })),
      el("div", { className: "bar" }, el("i", { style: "width:" + pct + "%" })));
  }));
}

let profilesKey = "";
function renderProfiles() {
  // Rebuild the table only when something in it changed, so a click is never lost to a redraw.
  const key = JSON.stringify([S.profiles, S.config, S.job.running]);
  if (key === profilesKey) return;
  profilesKey = key;
  const cur = currentProfile();
  if (!picked || !pickedByUser) picked = cur ? cur.backend + "/" + cur.key : picked;
  $("profiles").replaceChildren(...S.profiles.map(p => {
    const id = p.backend + "/" + p.key;
    const radio = el("input", { type: "radio", name: "profile", checked: id === picked, onchange: () => { picked = id; pickedByUser = true; renderContext(true); } });
    const ctx = p.ctx_fit ? "largest that fits" : p.long_ctx ? tokens(p.ctx) + " to " + tokens(p.long_ctx) : tokens(p.ctx);
    const tr = el("tr", { className: p === cur ? "current" : "" },
      el("td", {}, radio), el("td", { className: "name", textContent: p.key }), el("td", { textContent: p.backend === "vllm" ? "vLLM" : p.backend === "comfy" ? "ComfyUI" : "llama.cpp" }),
      el("td", { textContent: ctx }), el("td", { textContent: p.thinking === "native" ? "native" : "prompted by frank" }),
      el("td", { textContent: p.tools }), el("td", {}, p.downloading ? pill("downloading", "warn") : p.downloaded ? pill("on disk", "ok") : pill("not pulled", "muted")));
    tr.onclick = e => { if (e.target !== radio) radio.click(); };
    return tr;
  }));
  renderContext(false);
}

function renderContext(reset) {
  const p = S.profiles.find(x => x.backend + "/" + x.key === picked), sel = $("ctx");
  if (!p) return;
  const stretched = p.native_ctx && p.native_ctx !== p.ctx;   // its smallest window is already past the trained length
  const options = [[0, p.ctx_fit ? "the largest that fits in memory" : tokens(p.ctx) + (stretched ? " (default)" : " (native)")]];
  if (p.long_ctx) { if (!p.runner && p.ctx < 524288 && 524288 < p.long_ctx) options.push([524288, "524k (YaRN x2)"]); options.push([1, tokens(p.long_ctx) + " (the maximum)"]); }
  const before = sel.value, same = sel.dataset.for === picked;
  sel.replaceChildren(...options.map(([v, label]) => el("option", { value: v, textContent: label })));
  sel.dataset.for = picked;
  const isCurrent = p === currentProfile();
  if (same && !reset && before !== "") sel.value = before;
  else sel.value = isCurrent ? S.config.vllm_long : (p.long_ctx ? 1 : 0);
  if (sel.selectedIndex < 0) sel.selectedIndex = 0;
  sel.disabled = options.length < 2;
  const busy = S.job.running;
  $("switch").disabled = busy || !p.downloaded || p.downloading;
  $("pull").disabled = busy;
  $("pull").textContent = p.downloaded ? "Pull again" : "Pull weights";
  const chosen = +sel.value === 0 ? p.ctx : +sel.value === 1 ? p.long_ctx : +sel.value;
  const notes = [];
  if (p.downloading) notes.push("The weights are downloading; it can be switched to when that finishes.");
  else if (!p.downloaded) notes.push("Not on disk yet: pull the weights first.");
  if (p.ctx_fit) notes.push("llama.cpp starts from the model's trained window and shrinks it until it fits beside the weights.");
  else if (chosen < 500000) notes.push("This is under the 500k floor.");
  if (p.thinking !== "native") notes.push("No reasoning mode of its own: frank asks it to think in a <think> block; Claude Code gets no thinking from it.");
  if (p.min_free_gb) notes.push("Needs " + p.min_free_gb + " GB free to start.");
  $("profile-note").textContent = notes.join(" ");
}

function renderConnect() {
  const via = $("via");
  if (!via.childElementCount) {
    // however this page was reached comes first, then every name the Spark says it answers to
    const known = new Map((S.hosts || []).map(h => [h.host, h.note]));
    known.set("localhost", "this machine");
    const hosts = [...new Set([location.hostname, ...known.keys()])];
    via.replaceChildren(...hosts.map(h => el("option", { value: h, textContent: known.has(h) ? h + "  (" + known.get(h) + ")" : h })));
    via.onchange = renderConnect;
    $("viaother").oninput = renderConnect;
  }
  const which = $("which");
  if (!which.childElementCount) {
    which.append(el("option", { value: "main", textContent: "main, port " + S.config.port }));
    which.onchange = () => { renderConnect(); renderJob(); };
  }
  const typed = $("viaother").value.trim().replace(/^https?:\/\//, "").replace(/[\/:].*$/, "");
  const c = S.config, host = typed || via.value, live = S.main;
  const model = (live.up && live.models[0]) || (currentProfile() || {}).served || "MODEL";
  const base = "http://" + host + ":" + live.port;
  $("connect-note").textContent = live.up ? "" : "The model is not serving yet, so these commands and tests will not work until it is.";
  const vars = [
    ["ANTHROPIC_BASE_URL", base], ["ANTHROPIC_AUTH_TOKEN", c.api_key], ["ANTHROPIC_MODEL", model],
    ["ANTHROPIC_SMALL_FAST_MODEL", model], ["ANTHROPIC_DEFAULT_OPUS_MODEL", model], ["ANTHROPIC_DEFAULT_SONNET_MODEL", model],
    ["ANTHROPIC_DEFAULT_HAIKU_MODEL", model], ["CLAUDE_CODE_SUBAGENT_MODEL", model], ["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"],
    ["DISABLE_PROMPT_CACHING", "1"], ["DISABLE_TELEMETRY", "1"], ["API_TIMEOUT_MS", "3600000"], ["CLAUDE_CODE_MAX_OUTPUT_TOKENS", "16384"],
  ];
  const put = (id, text) => { if ($(id).textContent !== text) $(id).textContent = text; };  // leave a selection alone
  put("claude", vars.map(([k, v]) => k + "=" + v + " \\").join("\n") + "\nclaude");
  // frank installs itself from this page, so the command works on any machine that can reach the Spark
  const panel = "http://" + host + (location.port ? ":" + location.port : "");
  const frankCmd = "FRANK_BASE_URL=" + base + "/v1 \\\nFRANK_API_KEY=" + c.api_key + " \\\n" +
    (S.frank && S.frank.archive ? 'uvx --from "frank-local @ ' + panel + S.frank.archive + '" frank' : "uv run --project agent frank");
  put("frank", frankCmd);
  for (const b of document.querySelectorAll('[data-act="messages"], [data-act="smoke"]')) { b.dataset.target = which.value; b.dataset.needs = which.value; }
}

let R = null, resultsKey = "", bakeItem = null;
async function loadResults() {
  try { R = await api("/api/control/results"); resultsKey = ""; renderResults(); } catch (e) { /* the state stream already reports a dead panel */ }
}
function renderResults() {
  if (!R || !S) return;
  const cur = currentProfile(), served = cur ? cur.key : "", b = S.bake;
  if ((b && b.item) !== bakeItem) { bakeItem = b && b.item; loadResults(); }   // a model finished: there is a new row
  const key = JSON.stringify([R, b, served]);
  if (key === resultsKey) return;
  resultsKey = key;
  const rate = n => n == null ? "?" : Math.round(n).toLocaleString() + " tok/s";
  const yes = v => el("td", { className: v ? "ok" : "bad", textContent: v ? "yes" : "no" });
  $("results").replaceChildren(...R.models.map((m, i) => el("tr", { className: m.label === served ? "current" : "" },
    el("td", { className: "muted", textContent: i + 1 }),
    el("td", { className: "name" }, m.title || m.label, el("small", { textContent: m.detail || "" })),
    el("td", {}, tokens(m.window), el("small", { textContent: m.note || "" })),
    el("td", { className: m.reach ? "ok" : "bad", textContent: m.reach ? tokens(m.reach) : "none" }),
    el("td", { className: "steps" }, ...m.recall.map(r => el("span", { className: r.right === r.of ? "ok" : r.right ? "warn" : "bad", textContent: tokens(r.tokens) + " " + r.right + "/" + r.of }))),
    yes(m.thinking), yes(m.tool_loop), el("td", { textContent: rate(m.decode_tps) }), el("td", { textContent: rate(m.prefill_tps) }))));
  $("results-note").textContent = (R.test ? R.test + " " : "") + "Ranked by the largest prompt answered exactly with every smaller one exact too, then by the largest with at most one code wrong at each size, then by the share of codes right, then by decode speed. Sizes count to the nearest 50k. Read-in is the speed of the first recall prompt.";
  const ch = R.checkers || [];
  $("checkers").hidden = !ch.length;
  $("checker-rows").replaceChildren(...ch.map(c => el("tr", {},
    el("td", { className: "name" }, c.title || c.label, el("small", { textContent: c.detail || "" })),
    el("td", { className: "steps" }, ...(c.steps || []).map(s => el("span", {
      className: s.picks_right === s.picks_of && s.claims_right === s.claims_of ? "ok" : s.picks_right + s.claims_right ? "warn" : "bad",
      textContent: tokens(s.tokens) + ": " + s.picks_right + "/" + s.picks_of + ", " + s.claims_right + "/" + s.claims_of + (s.error ? " (failed)" : "") }))))));
  $("bake").hidden = !b;
  if (b) {
    const since = new Date(b.since * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
    $("bake").textContent = b.position === "final" ? "Bake-off done; switching to " + b.item + "." :
      "Bake-off running since " + since + ": measuring " + b.item + ", " + b.position.replace("/", " of ") + ". Switching models here interrupts it.";
  }
}

function renderJob() {
  const j = S.job, log = $("joblog");
  const label = !j.name ? "idle" : j.running ? j.name + ": running" : j.name + (j.exit_code === 0 ? ": done" : ": failed (exit " + j.exit_code + ")");
  $("job").replaceChildren(pill(label, !j.name ? "muted" : j.running ? "warn" : j.exit_code === 0 ? "ok" : "bad"));
  $("cancel").hidden = !j.running;
  if (j.log && log.textContent !== j.log) { log.textContent = j.log; log.scrollTop = log.scrollHeight; }
  for (const b of document.querySelectorAll("[data-act]")) b.disabled = j.running || (b.dataset.needs && !S.main.up);
  $("gpu").textContent = S.gpu.length ? S.gpu.join("\n") : "(none)";
}

let lastUpdate = 0;
function apply(state) {
  S = state; lastUpdate = Date.now();
  renderDownloads(); renderStatus(); renderProfiles(); renderConnect(); renderJob(); renderResults();
  $("live").textContent = "live · " + new Date().toLocaleTimeString([], { hour12: false });
  if ($("error").textContent === "panel is not answering") $("error").textContent = "";
}
async function refresh() {
  try { apply(await api("/api/control")); } catch (e) { $("error").textContent = "panel is not answering"; $("live").textContent = "not connected"; }
}
// The server pushes a fresh state every second. EventSource reconnects by itself;
// the timer below only polls when the stream has gone quiet.
function listen() {
  const es = new EventSource("/api/control/events");
  es.onmessage = e => apply(JSON.parse(e.data));
}

for (const b of document.querySelectorAll("[data-act]")) b.onclick = () => act({ action: b.dataset.act, target: b.dataset.target });
for (const b of document.querySelectorAll("[data-copy]")) b.onclick = async () => {
  const text = $(b.dataset.copy).textContent;
  try { await navigator.clipboard.writeText(text); } catch { const r = document.createRange(); r.selectNodeContents($(b.dataset.copy)); getSelection().removeAllRanges(); getSelection().addRange(r); document.execCommand("copy"); }
  b.textContent = "Copied"; setTimeout(() => b.textContent = "Copy", 1200);
};
$("ctx").onchange = () => renderContext(false);
$("switch").onclick = () => { const [backend, profile] = picked.split("/"); pickedByUser = false; act({ action: "switch", backend, profile, long: +$("ctx").value }); };
$("pull").onclick = () => { const [backend, profile] = picked.split("/"); act({ action: "pull", backend, profile }); };
$("cancel").onclick = async () => { await api("/api/control/cancel", {}); refresh(); };
$("dl-clear").onclick = async () => { try { await api("/api/control/downloads/clear", {}); } catch (e) { $("error").textContent = e.message; } refresh(); };
$("showlog").onclick = async () => {
  const out = $("unitlog"); out.hidden = false;
  try { out.textContent = (await api("/api/control/logs?unit=" + $("unit").value)).log; out.scrollTop = out.scrollHeight; } catch (e) { out.textContent = e.message; }
};
refresh(); if (!location.search.includes("poll")) listen(); setInterval(() => { if (Date.now() - lastUpdate > 6000) refresh(); }, 3000);
loadResults(); setInterval(loadResults, 60000);
