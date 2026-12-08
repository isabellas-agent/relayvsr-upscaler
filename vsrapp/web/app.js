// Relay-VSR Upscaler UI - plain ES module, no build step.
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const bytes = (n) => { const u = ["B", "KB", "MB", "GB", "TB"]; let i = 0; while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; } return `${n.toFixed(i ? 1 : 0)} ${u[i]}`; };
const dur = (s) => { if (s == null) return ""; s = Math.round(s); const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60); return h ? `${h}h ${m}m` : `${m}m ${s % 60}s`; };
const date = (t) => new Date(t * 1000).toLocaleString();

async function api(path, opts = {}) {
  const res = await fetch(path, { headers: opts.body && !(opts.body instanceof Blob) ? { "Content-Type": "application/json" } : {}, ...opts });
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch { /* not json */ }
    throw new Error(msg);
  }
  const type = res.headers.get("content-type") || "";
  return type.includes("json") ? res.json() : res.text();
}

// Clipboard: navigator.clipboard needs https/localhost; fall back to a hidden textarea.
async function copyText(text) {
  try {
    if (navigator.clipboard && window.isSecureContext) { await navigator.clipboard.writeText(text); return true; }
  } catch { /* fall back */ }
  const ta = document.createElement("textarea");
  ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0";
  document.body.appendChild(ta); ta.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch { ok = false; }
  ta.remove();
  return ok;
}
function flash(btn, text) {
  const old = btn.dataset.label || btn.textContent;
  btn.dataset.label = old; btn.textContent = text;
  setTimeout(() => { btn.textContent = old; }, 1500);
}
// Buttons with data-copy-url copy the text behind that URL; data-copy-text copies an element's text.
document.addEventListener("click", async (ev) => {
  const btn = ev.target.closest("button[data-copy-url], button[data-copy-el]");
  if (!btn) return;
  try {
    const text = btn.dataset.copyUrl ? await api(btn.dataset.copyUrl) : ($(btn.dataset.copyEl)?.textContent || "");
    flash(btn, (await copyText(text)) ? "Copied" : "Copy failed");
  } catch (err) { flash(btn, "Copy failed"); console.error(err); }
});

let system = null;
let jobs = [];
let currentId = null;
let tasks = [];

// ------------------------------------------------------------------ tabs
$$("nav button").forEach((btn) => btn.addEventListener("click", () => {
  $$("nav button").forEach((b) => b.classList.toggle("active", b === btn));
  $$(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${btn.dataset.tab}`));
  if (btn.dataset.tab === "files") loadFiles();
  if (btn.dataset.tab === "new") loadSystem();
  if (btn.dataset.tab === "bench") loadBench();
  if (btn.dataset.tab === "logs") loadAppLog();
  if (btn.dataset.tab === "gpus") loadUsage();
}));

// ------------------------------------------------------------------ live jobs (WebSocket)
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}${location.pathname.replace(/[^/]*$/, "")}api/ws`);
  ws.onopen = () => { $("#conn").textContent = "live"; $("#conn").className = "badge ok"; };
  ws.onclose = () => { $("#conn").textContent = "reconnecting…"; $("#conn").className = "badge warn"; setTimeout(connect, 2000); };
  ws.onmessage = (ev) => {
    const data = JSON.parse(ev.data);
    jobs = data.jobs; currentId = data.current; renderJobs();
    const wasRunning = tasks.some((t) => t.status === "running");
    tasks = data.tasks || []; renderTasks();
    if (wasRunning && !tasks.some((t) => t.status === "running") && $("#tab-bench").classList.contains("active")) loadBench();
  };
}

function progressOf(job) {
  const p = job.progress || {};
  const total = p.frames_total || job.resolved?.src?.frames || 0;
  // frames_done includes frames the GPUs have upscaled but that are not encoded yet (chunk still running)
  const raw = job.status === "done" ? total : (p.frames_done ?? p.frames_written ?? job.state?.frames_written ?? 0);
  const done = Math.floor(raw);
  return { total, done, pct: total ? Math.min(100, (100 * done) / total) : 0, p };
}

const MODE = { "2d": "2D", sbs: "VR SBS", ar_roi: "AR ROI" };

const openErrors = new Set();
document.addEventListener("toggle", (ev) => {
  const id = ev.target.dataset?.err;
  if (id) ev.target.open ? openErrors.add(id) : openErrors.delete(id);
}, true);

function renderJobs() {
  const tbody = $("#jobs-table tbody");
  const visible = jobs.slice().sort((a, b) => a.position - b.position);
  tbody.innerHTML = visible.map((job) => {
    const { total, done, pct, p } = progressOf(job);
    const actions = [];
    if (job.status === "running") actions.push(`<button data-act="pause" data-id="${job.id}">Pause</button>`);
    if (["paused", "failed"].includes(job.status)) actions.push(`<button data-act="resume" data-id="${job.id}">${job.status === "failed" ? "Retry" : "Resume"}</button>`);
    if (["queued", "running", "paused", "failed", "pausing"].includes(job.status)) actions.push(`<button data-act="abort" data-id="${job.id}" class="danger">Abort</button>`);
    if (job.status === "queued") actions.push(`<button data-act="up" data-id="${job.id}" title="Move up">↑</button><button data-act="down" data-id="${job.id}" title="Move down">↓</button>`);
    if (["done", "aborted", "failed", "paused"].includes(job.status) && job.id !== currentId) actions.push(`<button data-act="delete" data-id="${job.id}">Remove</button>`);
    if (job.output_name) actions.push(`<a class="button" href="api/files/outputs/${encodeURIComponent(job.output_name)}">Download</a>`);
    if (job.status !== "queued") actions.push(`<a class="button" href="api/jobs/${job.id}/log?download=true" title="Download the job's full log">Log</a>`);
    const speed = job.status === "running" && p.fps ? `${p.fps.toFixed(2)} fps · ${dur(p.eta_s)}` : "";
    return `<tr class="st-${job.status}">
      <td title="${esc(job.input_name)}">${esc(job.input_name)}</td>
      <td>${MODE[job.settings.mode]} · ${esc(job.settings.model.replace("RelayVSR_", ""))} · GPU ${job.settings.gpus.join(",")}</td>
      <td><span class="status">${job.status}</span>${job.status === "running" && p.phase ? ` <small>${esc(p.phase)}</small>` : ""}
          ${job.error ? `<br><small class="bad">${esc(job.error.split("\n")[0].slice(0, 90))}${job.error.length > 90 ? "…" : ""}</small>` : ""}</td>
      <td><progress max="100" value="${pct}"></progress> <small>${done}/${total || "?"}</small></td>
      <td><small>${speed}</small></td>
      <td class="actions">${actions.join(" ")}</td></tr>
      ${job.error ? `<tr class="detail st-${job.status}"><td colspan="6">
        <details data-err="${job.id}" ${openErrors.has(job.id) ? "open" : ""}><summary>error details</summary>
          <div class="toolbar"><button type="button" data-copy-el="#err-${job.id}">Copy error</button>
            <button type="button" data-copy-url="api/jobs/${job.id}/log?tail=0">Copy job log</button>
            <a class="button" href="api/jobs/${job.id}/log?download=true">Download job log</a></div>
          <pre id="err-${job.id}">${esc(job.error)}</pre></details></td></tr>` : ""}`;
  }).join("") || `<tr><td colspan="6" class="hint">No jobs yet.</td></tr>`;
  renderCurrent();
}

function renderCurrent() {
  const box = $("#current");
  const job = jobs.find((j) => j.id === currentId);
  if (!job) { box.classList.add("hidden"); return; }
  box.classList.remove("hidden");
  const { total, done, pct, p } = progressOf(job);
  const r = job.resolved || {};
  const gpus = Object.entries(p.gpus || {}).map(([idx, g]) =>
    `<li>GPU ${idx} ${esc(g.name || "")}: ${esc(g.state || "")}${g.unit ? ` (unit ${esc(g.unit)} ${g.unit_pct} %)` : ""}, ${g.units || 0} units done${g.last_unit_s ? `, last ${g.last_unit_s}s` : ""}</li>`).join("");
  const regions = (p.regions || []).map((rg) =>
    `<li>${esc(rg.name)}: src ${rg.src.join(",")} → model ${rg.model_input.join("×")} → out ${rg.out[2] - rg.out[0]}×${rg.out[3] - rg.out[1]} (${rg.tiles} tile${rg.tiles > 1 ? "s" : ""})</li>`).join("");
  box.innerHTML = `
    <h2>Running: ${esc(job.input_name)}</h2>
    <div class="current-grid">
      <div>
        <p><progress max="100" value="${pct}" class="big"></progress> ${pct.toFixed(1)} %</p>
        <p>${esc(p.phase || "")} · frame ${done}/${total || "?"}${p.frames_written !== undefined && p.frames_written < done ? ` (${p.frames_written} encoded)` : ""} · ${p.fps ? p.fps.toFixed(2) + " fps" : "–"} · ETA ${dur(p.eta_s) || "–"}</p>
        <p class="hint">${r.src ? `${r.src.width}×${r.src.height} @ ${r.src.fps.toFixed(2)} fps → ${r.out_w}×${r.out_h}` : ""}
          ${r.chunk_len ? ` · chunk ${r.chunk_len} (overlap ${r.overlap})` : ""} ${r.encoder ? ` · ${esc(r.encoder)}` : ""}</p>
        ${(r.notes || []).length ? `<ul class="notes">${r.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>` : ""}
        ${p.oom_retries ? `<p class="hint">Out-of-VRAM recoveries: ${p.oom_retries} (tile now ≤ ${Math.floor(Math.sqrt(r.max_tile_pixels || 0))}² px)</p>` : ""}
        <ul>${gpus}</ul>
        <ul>${regions}</ul>
        <div class="row">
          ${job.status === "running" ? `<button data-act="pause" data-id="${job.id}">Pause (frees VRAM)</button>` : ""}
          <button data-act="abort" data-id="${job.id}" class="danger">Abort</button>
          <button id="log-btn" type="button">${logOpen ? "Hide log" : "Show log"}</button>
          <button type="button" data-copy-url="api/jobs/${job.id}/log?tail=0">Copy job log</button>
          <a class="button" href="api/jobs/${job.id}/log?download=true">Download job log</a>
        </div>
        <pre id="log" class="log-view ${logOpen ? "" : "hidden"}">${esc(logText)}</pre>
      </div>
      <div class="preview-box" style="aspect-ratio: ${r.out_w && r.out_h ? `${r.out_w} / ${r.out_h}` : "16 / 9"}">
        <img id="preview" src="api/jobs/${job.id}/preview.jpg?t=${Math.floor(Date.now() / 5000)}" onerror="this.style.visibility='hidden'" onload="this.style.visibility='visible'" alt="">
        <span>preview after the first chunk</span>
      </div>
    </div>`;
  $("#log-btn").onclick = () => { logOpen = !logOpen; logFetched = 0; renderCurrent(); };
  if (logOpen && Date.now() - logFetched > 3000) {
    logFetched = Date.now();
    api(`api/jobs/${job.id}/log?tail=300`).then((text) => {
      logText = text;
      const pre = $("#log");
      if (pre) { const atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 20; pre.textContent = text; if (atEnd) pre.scrollTop = pre.scrollHeight; }
    }).catch(() => {});
  }
}
let logOpen = false, logFetched = 0, logText = "";

document.addEventListener("click", async (ev) => {
  const btn = ev.target.closest("button[data-act]");
  if (!btn) return;
  const { act, id } = btn.dataset;
  if (act === "abort" && !confirm("Abort this job? Its partial output is deleted.")) return;
  try {
    if (act === "delete") await api(`api/jobs/${id}`, { method: "DELETE" });
    else await api(`api/jobs/${id}/${act}`, { method: "POST" });
  } catch (err) { alert(err.message); }
});

// ------------------------------------------------------------------ new job form
const form = $("#job-form");

async function loadSystem() {
  system = await api("api/system");
  // models
  const model = $("#model");
  const prev = model.value;
  model.innerHTML = system.models.map((m) => `<option value="${m.name}">${m.name} (×${m.scale}${m.quant === "int8" ? ", INT8" : ""})${m.installed ? "" : " – not installed"}</option>`).join("");
  if (prev) model.value = prev;
  updateModelState();
  // gpus (none preselected)
  const checked = new Set($$("#gpu-list input:checked").map((c) => c.value));
  $("#gpu-list").innerHTML = system.gpus.map((g) => `
    <label class="gpu"><input type="checkbox" name="gpus" value="${g.index}" ${checked.has(String(g.index)) ? "checked" : ""}>
      GPU ${g.index}: ${esc(g.name)} – ${(g.memory_total_mb / 1024).toFixed(0)} GB, ${g.utilization}% busy${g.nvenc ? " · NVENC" : ""}</label>`).join("")
    || `<p class="hint">No GPUs found (nvidia-smi).</p>`;
  // encoders
  const enc = $("#encoder");
  const encPrev = enc.value || "auto";
  enc.innerHTML = `<option value="auto">auto (NVENC if any GPU has it, else CPU)</option>` +
    system.gpus.filter((g) => g.nvenc).map((g) => `<option value="nvenc:${g.index}">nvenc:${g.index} (${esc(g.name)})</option>`).join("") +
    `<option value="libx265">libx265 (CPU, HEVC)</option><option value="libx264">libx264 (CPU, H.264)</option>`;
  enc.value = encPrev;
  // presets
  const preset = $("#preset");
  if (!preset.options.length) {
    preset.innerHTML = Object.entries(system.presets).map(([k, p]) => `<option value="${k}">${esc(p.label)}</option>`).join("");
    preset.value = "quest3_8k";
    applyPreset();
  }
  await loadInputs();
}

function updateModelState() {
  const m = system?.models.find((x) => x.name === $("#model").value);
  const btn = $("#model-download");
  if (!m) return;
  btn.classList.toggle("hidden", m.installed || m.download === "downloading");
  $("#model-state").textContent = m.installed ? (m.fake ? "fake engine (dev mode)" : "installed")
    : m.download === "downloading" ? "downloading…" : m.download === "failed" ? `download failed: ${m.error}` : "will be downloaded when the job starts";
}
$("#model").addEventListener("change", updateModelState);
$("#model-download").addEventListener("click", async () => {
  await api(`api/models/${$("#model").value}/download`, { method: "POST" });
  setTimeout(loadSystem, 1000);
});

function applyPreset() {
  const p = system.presets[$("#preset").value];
  const mode = $("#mode").value;
  if (!byHeight()) $("#output_width").value = p.output_width[mode];
  $("#codec").value = p.codec;
  $("#crf").value = p.crf;
  $("#maxrate_mbps").value = p.maxrate_mbps;
  $("#level").value = p.level;
  $("#preset-desc").textContent = p.description;
  updateSizeInfo();
}
$("#preset").addEventListener("change", applyPreset);
$("#mode").addEventListener("change", () => {
  $("#ar-options").classList.toggle("hidden", $("#mode").value !== "ar_roi");
  applyPreset();
});

let probeInfo = null;
// The input is chosen by uploading (or Files tab → New job); no dropdown of all uploads.
async function loadInputs(select) {
  const input = $("#input-select");
  if (select !== undefined) input.value = select;
  $("#input-name").textContent = input.value || "no video chosen";
  $("#input-name").classList.toggle("hint", !input.value);
  await probeInput();
}
async function probeInput() {
  const name = $("#input-select").value;
  probeInfo = null;
  $("#input-info").textContent = "";
  if (!name) return updateSizeInfo();
  try {
    probeInfo = await api(`api/probe?input=${encodeURIComponent(name)}`);
    const pi = probeInfo;
    $("#input-info").textContent = `${pi.width}×${pi.height} · ${pi.fps.toFixed(2)} fps · ${pi.frames} frames · ${pi.codec}${pi.audio ? " · audio " + pi.audio : ""}`;
    if (isSbs(pi) && $("#mode").value === "2d") { $("#mode").value = "sbs"; $("#mode").dispatchEvent(new Event("change")); }
  } catch (err) { $("#input-info").textContent = `probe failed: ${err.message}`; }
  updateModeOptions();
  updateSizeInfo();
}
// Full side-by-side: width = 2 × height (same 1 % tolerance as settings.check_input).
const isSbs = (pi) => Math.abs(pi.width - 2 * pi.height) <= 0.02 * pi.height;
// VR SBS / AR ROI are only offered for side-by-side input, unless "Accept any aspect ratio" is ticked.
function updateModeOptions() {
  const offer = !probeInfo || isSbs(probeInfo) || form.allow_any_aspect.checked;
  for (const value of ["sbs", "ar_roi"]) {
    const option = $(`#mode option[value="${value}"]`);
    option.hidden = option.disabled = !offer;
  }
  if (!offer && $("#mode").value !== "2d") { $("#mode").value = "2d"; $("#mode").dispatchEvent(new Event("change")); }
  $("#mode-hint").textContent = offer ? "" : `VR modes hidden: ${probeInfo.width}×${probeInfo.height} is not side-by-side (width ≠ 2 × height)`;
}
form.allow_any_aspect.addEventListener("change", updateModeOptions);
// Files tab → "New job" on an earlier upload
document.addEventListener("click", async (ev) => {
  const name = ev.target.dataset?.useInput;
  if (name === undefined) return;
  $("nav button[data-tab=new]").click();
  await loadInputs(name);
});

// Same tables as video_io.py: max luma samples per picture / per second per level; side <=
// sqrt(8 * max); the encoder checks the frame padded to 16-pixel blocks.
const LEVEL_PIXELS = {
  hevc: { "4": 2228224, "4.1": 2228224, "5": 8912896, "5.1": 8912896, "5.2": 8912896, "6": 35651584, "6.1": 35651584, "6.2": 35651584 },
  h264: { "4": 2097152, "4.1": 2097152, "4.2": 2228224, "5": 5652480, "5.1": 9437184, "5.2": 9437184, "6": 35651584, "6.1": 35651584, "6.2": 35651584 },
};
const LEVEL_RATE = {
  hevc: { "4": 66846720, "4.1": 133693440, "5": 267386880, "5.1": 534773760, "5.2": 1069547520, "6": 1069547520, "6.1": 2139095040, "6.2": 4278190080 },
  h264: { "4": 62914560, "4.1": 62914560, "4.2": 133693440, "5": 150994944, "5.1": 251658240, "5.2": 530841600, "6": 1069547520, "6.1": 2139095040, "6.2": 4278190080 },
};
const pad16 = (n) => Math.ceil(n / 16) * 16;
function fitLevel(codec, level, w, h, fps) {
  const key = String(level || "").replace(/\.0$/, "");
  let max = (LEVEL_PIXELS[codec] || {})[key];
  if (!max) return null;
  const side = Math.floor(Math.sqrt(8 * max));
  const rate = (LEVEL_RATE[codec] || {})[key];
  if (fps && rate) max = Math.min(max, Math.floor(rate / fps));
  const fits = (a, b) => pad16(a) * pad16(b) <= max && Math.max(pad16(a), pad16(b)) <= side;
  if (fits(w, h)) return null;
  const aspect = h / w;
  let nw = Math.min(w, Math.floor(Math.sqrt(max / aspect)), side, Math.floor(side / aspect));
  nw -= nw % 16;
  while (nw >= 16) {
    const nh = Math.max(2, Math.round((nw * aspect) / 2) * 2);
    if (fits(nw, nh)) return [nw, nh];
    nw -= 16;
  }
  return null;
}

// "Size by": either the input downscale or the wanted output height (downscale follows), never both
const byHeight = () => $("#size-by").value === "height";
$("#size-by").addEventListener("change", () => {
  $("#downscale-field").classList.toggle("hidden", byHeight());
  $("#height-field").classList.toggle("hidden", !byHeight());
  $("#output_width").disabled = byHeight();
  $("#width-by-height").classList.toggle("hidden", !byHeight());
  if (byHeight() || !system) updateSizeInfo(); else applyPreset();  // back to the preset's width
});
// same as layout.size_for_height
function sizeForHeight(srcW, srcH, targetH, scale) {
  const d = Math.min(16, Math.max(1, (srcH * scale) / targetH));
  return [Math.round(d * 10000) / 10000, Math.round((targetH * srcW) / srcH / 2) * 2];
}

function updateSizeInfo() {
  const dv = parseFloat(form.input_downscale.value) || 1;
  $("#downscale-hint").textContent = dv === 1 ? "1 = original size" : `${(100 / dv).toFixed(dv % 1 ? 1 : 0)} % of width and height`;
  if (!probeInfo || !system) { $("#size-info").textContent = ""; $("#height-hint").textContent = "downscale is calculated from this"; return; }
  const m = system.models.find((x) => x.name === $("#model").value);
  const scale = m ? m.scale : 4;
  let d = parseFloat(form.input_downscale.value) || 1;
  let ow = parseInt($("#output_width").value, 10) || 0;
  if (byHeight()) {
    const th = parseInt(form.output_height.value, 10) || 0;
    if (th >= 64) {
      [d, ow] = sizeForHeight(probeInfo.width, probeInfo.height, th, scale);
      const native = probeInfo.height * scale;
      $("#height-hint").textContent = `→ downscale ÷ ${+d.toFixed(3)} (${(100 / d).toFixed(1)} %)` +
        (th > native ? ` · above the model's native ${native} px: resized up at the end` : "");
      $("#output_width").value = ow;
    } else $("#height-hint").textContent = "64 … 16384 px";
  }
  const mode = $("#mode").value;
  ow = ow || Math.round(probeInfo.width / d * scale / 2) * 2;
  const oh = Math.round(ow * probeInfo.height / probeInfo.width / 2) * 2;
  const eyes = mode === "2d" ? 1 : 2;
  const mw = Math.round(probeInfo.width / eyes / d), mh = Math.round(probeInfo.height / d);
  const modelOut = `${mw * scale}×${mh * scale}`;
  const fit = fitLevel($("#codec").value, $("#level").value, ow, oh, probeInfo.fps);
  if (!byHeight()) $("#downscale-hint").textContent = d === 1 ? "1 = original size" : `${(100 / d).toFixed(d % 1 ? 1 : 0)} % = ${mw * eyes}×${mh} before upscaling`;
  const vrMismatch = mode !== "2d" && !form.allow_any_aspect.checked && Math.abs(probeInfo.width - 2 * probeInfo.height) > 0.02 * probeInfo.height;
  $("#size-info").textContent = (vrMismatch ? `⚠ ${probeInfo.width}×${probeInfo.height} is not full side-by-side (width ≠ 2 × height = ${2 * probeInfo.height}): VR modes will refuse it. ` : "") + `Model input ${eyes === 2 ? "per eye " : ""}${mode === "ar_roi" ? "≤ " : ""}${mw}×${mh} → model output ${modelOut} → final ${ow}×${oh}` +
    (fit ? ` ⚠ too large for level ${$("#level").value} at ${probeInfo.fps.toFixed(2)} fps: will be scaled to ${fit[0]}×${fit[1]}` : "") +
    (fit ? "" : ow > 8192 && $("#codec").value === "hevc" ? " ⚠ wider than 8192: not playable on Quest / NVENC" : "");
}
["input", "change"].forEach((evt) => form.addEventListener(evt, (e) => { if (["input_downscale", "output_height", "output_width", "model", "codec", "level", "allow_any_aspect", "mode"].includes(e.target.name)) updateSizeInfo(); }));

$("#roi-preview-btn").addEventListener("click", async () => {
  const name = $("#input-select").value;
  if (!name) return alert("choose an input first");
  const img = $("#roi-preview");
  img.classList.remove("hidden");
  img.src = `api/roi-preview?input=${encodeURIComponent(name)}&border=${encodeURIComponent(form.roi_border.value)}&t=${Date.now()}`;
});

form.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const fd = new FormData(form);
  const body = {};
  for (const [k, v] of fd.entries()) if (k !== "gpus") body[k] = v;
  body.gpus = fd.getAll("gpus").map(Number);
  if (!body.input) { $("#form-msg").textContent = "Upload a video first (or Files tab → New job)."; return; }
  body.roi_per_chunk = form.roi_per_chunk.checked;
  body.allow_any_aspect = form.allow_any_aspect.checked;
  if (byHeight()) { body.input_downscale = 1; body.output_height = Number(form.output_height.value); delete body.output_width; }
  else body.output_height = 0;
  for (const k of ["input_downscale", "output_height", "output_width", "crf", "maxrate_mbps", "chunk_len", "chunk_overlap", "grid_cols", "grid_rows", "spatial_overlap", "seed", "roi_step"]) body[k] = Number(body[k]);
  if (!body.gpus.length) { $("#form-msg").textContent = "Select at least one GPU."; return; }
  try {
    await api("api/jobs", { method: "POST", body: JSON.stringify(body) });
    $("#form-msg").textContent = "Queued.";
    $("nav button[data-tab=jobs]").click();
  } catch (err) { $("#form-msg").textContent = `Error: ${err.message}`; }
});

// ------------------------------------------------------------------ resumable upload
const CHUNK = 32 * 1024 * 1024;
$("#upload-file").addEventListener("change", async (ev) => {
  const file = ev.target.files[0];
  if (!file) return;
  const box = $("#upload-progress");
  box.classList.remove("hidden");
  const bar = $("progress", box), label = $("span", box);
  // resume a partial upload of the same name/size if there is one
  const files = await api("api/files");
  let up = files.partial_uploads.find((p) => p.filename === file.name.replace(/[^A-Za-z0-9._ -]+/g, "_") && p.size === file.size);
  if (!up) up = await api("api/uploads", { method: "POST", body: JSON.stringify({ filename: file.name, size: file.size }) });
  if (up.existing) {  // same name and size already on the server: nothing to transfer
    bar.value = 100;
    label.textContent = `already on the server as ${up.name} – not uploaded again`;
    await loadInputs(up.name);
    ev.target.value = "";
    return;
  }
  let offset = up.offset || 0;
  const started = Date.now(), startOffset = offset;
  try {
    while (offset < file.size) {
      const blob = file.slice(offset, offset + CHUNK);
      let res;
      for (let attempt = 0; ; attempt++) {
        try {
          res = await api(`api/uploads/${up.id}?offset=${offset}`, { method: "PUT", body: blob });
          break;
        } catch (err) {
          if (attempt >= 5) throw err;
          await new Promise((r) => setTimeout(r, 2000 * (attempt + 1)));
          const status = await api(`api/uploads/${up.id}`);
          if (status.offset !== offset) { offset = status.offset; res = null; break; }
        }
      }
      if (res) offset = res.offset;
      const rate = (offset - startOffset) / Math.max(1, (Date.now() - started) / 1000);
      bar.value = (100 * offset) / file.size;
      label.textContent = `${bytes(offset)} / ${bytes(file.size)} · ${bytes(rate)}/s`;
      if (res && res.done) {
        label.textContent = res.existing ? `already on the server as ${res.name} – kept one copy`
          : `uploaded as ${res.name}${res.name !== file.name.replace(/[^A-Za-z0-9._ -]+/g, "_") ? " (renamed: a different file with this name exists)" : ""}`;
        await loadInputs(res.name);
        break;
      }
    }
  } catch (err) { label.textContent = `upload failed (${err.message}) – choose the same file again to resume`; }
  ev.target.value = "";
});

// ------------------------------------------------------------------ files tab
async function loadFiles() {
  const files = await api("api/files");
  $("#disk").textContent = `· ${bytes(files.disk.free)} free of ${bytes(files.disk.total)}`;
  for (const kind of ["outputs", "uploads"]) {
    $(`#${kind}-table tbody`).innerHTML = files[kind].map((f) => `
      <tr><td><input type="checkbox" data-kind="${kind}" data-name="${esc(f.name)}" ${f.locked ? "disabled" : ""}></td>
      <td>${esc(f.name)} ${f.locked ? '<span class="badge warn">in use</span>' : ""}</td><td>${bytes(f.size)}</td><td>${date(f.mtime)}</td>
      <td class="actions">${kind === "uploads" ? `<button type="button" data-use-input="${esc(f.name)}">New job</button> ` : ""}<a class="button" href="api/files/${kind}/${encodeURIComponent(f.name)}">Download</a></td></tr>`).join("")
      || `<tr><td colspan="5" class="hint">empty</td></tr>`;
  }
  $("#partials").innerHTML = files.partial_uploads.length ? `<h3>Unfinished uploads</h3><ul>${files.partial_uploads.map((p) =>
    `<li>${esc(p.filename)} – ${bytes(p.offset)} / ${bytes(p.size)} <button type="button" data-cancel="${p.id}">Discard</button></li>`).join("")}</ul>` : "";
}
$("#files-refresh").addEventListener("click", loadFiles);
$$("[data-all]").forEach((box) => box.addEventListener("change", () => {
  $$(`input[data-kind=${box.dataset.all}]:not(:disabled)`).forEach((c) => { c.checked = box.checked; });
}));
$("#files-delete").addEventListener("click", async () => {
  const items = $$("input[data-kind]:checked").map((c) => ({ kind: c.dataset.kind, name: c.dataset.name }));
  if (!items.length || !confirm(`Delete ${items.length} file(s)?`)) return;
  const res = await api("api/files/delete", { method: "POST", body: JSON.stringify({ files: items }) });
  if (res.skipped.length) alert(`${res.skipped.length} file(s) skipped (in use or missing)`);
  loadFiles();
});
document.addEventListener("click", async (ev) => {
  const id = ev.target.dataset?.cancel;
  if (!id) return;
  await api(`api/uploads/${id}`, { method: "DELETE" });
  loadFiles();
});

// ------------------------------------------------------------------ benchmark & models tab
const gib = (b) => (b / 2 ** 30).toFixed(2);
const gibPerMp = (bpp) => ((bpp * 1e6) / 2 ** 30).toFixed(2);

async function loadBench() {
  system = await api("api/system");
  const gpuSel = $("#bench-gpu");
  const gpuPrev = gpuSel.value;
  gpuSel.innerHTML = system.gpus.map((g) => `<option value="${g.index}">GPU ${g.index}: ${esc(g.name)} (${(g.memory_total_mb / 1024).toFixed(0)} GB)</option>`).join("");
  if (gpuPrev) gpuSel.value = gpuPrev;
  const modelSel = $("#bench-model");
  const modelPrev = modelSel.value;
  modelSel.innerHTML = system.models.filter((m) => m.installed || !m.fake).map((m) =>
    `<option value="${m.name}">${m.name}${m.quant === "int8" ? " (INT8)" : ""}${m.installed ? "" : " – will be downloaded"}</option>`).join("");
  if (modelPrev) modelSel.value = modelPrev;
  renderModels();
  const calib = await api("api/calibration");
  $("#calib-table tbody").innerHTML = calib.models.map((m) => {
    if (m.error) return `<tr><td>${esc(m.model)}</td><td colspan="6" class="hint">${esc(m.error)}</td></tr>`;
    const c = m.calibration;
    const source = !c ? (m.limits && Object.keys(m.limits).length ? "analytic estimate + measured limits" : "analytic estimate") : c.manual ? "manual" : `measured on ${esc(c.gpu)}${c.measured_at ? ", " + date(c.measured_at) : ""}`;
    const limits = Object.entries(m.limits || {}).map(([k, l]) => `${esc(k)}: ≤ ${Math.floor(Math.sqrt(l.pixels))}² px (${esc(l.source)})`).join("<br>");
    const tiles = m.gpus.map((g) => `GPU ${g.index}: ${g.error ? `<span class="bad">${esc(g.error)}</span>` : `${g.max_tile_side}² px (${(g.max_tile_pixels / 1e6).toFixed(2)} MP)${g.offload ? ", offload" : ""}`}`).join("<br>");
    return `<tr><td>${esc(m.model)}</td><td>${source}</td>
      <td>${gibPerMp(m.bytes_per_pixel)}${c ? ` <small class="hint">(est. ${gibPerMp(m.analytic_bytes_per_pixel)})</small>` : ""}</td>
      <td>${gib(m.fixed_bytes)}</td>
      <td><small>${gib(m.resident_bytes.no_offload)} GiB / ${gib(m.resident_bytes.offload)} GiB with offload</small></td>
      <td><small>${tiles}${limits ? `<br><span class="hint">measured limits: ${limits}</span>` : ""}</small></td>
      <td class="actions"><button type="button" data-calib-edit="${esc(m.model)}" data-mp="${gibPerMp(m.bytes_per_pixel)}" data-fixed="${gib(m.fixed_bytes)}">Edit</button>
        ${c || (m.limits && Object.keys(m.limits).length) ? `<button type="button" data-calib-reset="${esc(m.model)}">Reset</button>` : ""}</td></tr>`;
  }).join("") || `<tr><td colspan="7" class="hint">No installed models.</td></tr>`;
  $("#calib-hint").textContent = `Each GPU keeps ${calib.margin_gb} GB free on top of the estimate (VSR_VRAM_MARGIN_GB). Stored in ${calib.path}.`;
  renderTasks();
}

function renderModels() {
  const busy = tasks.some((t) => t.status === "running");
  const devices = `<option value="cpu">CPU</option>` + system.gpus.map((g) => `<option value="${g.index}">GPU ${g.index}</option>`).join("");
  $("#models-table tbody").innerHTML = system.models.map((m) => {
    const actions = [];
    if (!m.installed) actions.push(m.download === "downloading" ? "downloading…" : `<button type="button" data-model-download="${esc(m.name)}">Download</button>`);
    if (m.int8_variant && !m.int8_installed) {
      actions.push(`<select data-convert-device="${esc(m.name)}">${devices}</select> <button type="button" data-convert="${esc(m.name)}" ${busy ? "disabled" : ""}>Convert to INT8</button>`);
    }
    if (m.int8_installed) actions.push(`<span class="hint">INT8 copy: ${esc(m.int8_variant)}</span>`);
    return `<tr><td>${esc(m.name)}${m.fake ? ' <small class="hint">(fake engine)</small>' : ""}</td><td>×${m.scale}</td>
      <td>${m.installed ? (m.quant === "int8" ? "INT8 conv-rot" : m.quant === "bf16" ? "BF16" : esc(m.quant || "")) : `not installed${m.error ? ` – ${esc(m.error)}` : ""}`}</td>
      <td>${m.wan_bytes ? bytes(m.wan_bytes) : ""}</td><td class="actions">${actions.join(" ")}</td></tr>`;
  }).join("");
}

function renderTasks() {
  const running = tasks.find((t) => t.status === "running");
  const latest = running || tasks[0];
  $("#task-cancel").classList.toggle("hidden", !running);
  $("#bench-start").disabled = !!running;
  const box = $("#task-box");
  if (!latest) { box.classList.add("hidden"); } else {
    box.classList.remove("hidden");
    const p = latest.params || {};
    const title = latest.kind === "bench" ? `Benchmark: ${esc(p.model)} on GPU ${p.gpu}` : `INT8 conversion: ${esc(p.model)} on ${p.device === "cpu" ? "CPU" : "GPU " + p.device}`;
    const auto = (pt) => (pt.auto ? ' <small class="hint">auto</small>' : "");
    const points = (latest.points || []).map((pt) => pt.oom
      ? `<tr><td>${pt.size}²${auto(pt)}</td><td colspan="4" class="bad">out of VRAM</td></tr>`
      : `<tr><td>${pt.size}² → ${pt.out_size}²${auto(pt)}</td><td>${(pt.pixels / 1e6).toFixed(3)} MP</td><td>${gib(pt.peak_bytes)} GiB</td><td>${pt.fps.toFixed(2)} fps</td><td>${pt.finite ? "ok" : '<span class="bad">NaN/Inf!</span>'}</td></tr>`).join("");
    const r = latest.result || {};
    const prog = latest.progress ? `<p><progress max="${latest.progress.total}" value="${latest.progress.done}" class="big"></progress></p>` : "";
    let summary = "";
    const limitText = r.smallest_oom ? ` Largest size that runs: <b>${r.largest_ok}²</b> (out of VRAM from ${r.smallest_oom}²)${r.saved ? ", stored as hard tile limit for this GPU size" : ""}.` : "";
    const maxTile = r.max_tile_pixels ? ` Jobs on this GPU will use tiles up to ≈ ${Math.floor(Math.sqrt(r.max_tile_pixels))}² px input (larger regions are split automatically).` : "";
    if (latest.kind === "bench" && r.bytes_per_pixel) {
      summary = `<p>Fit: <b>${gibPerMp(r.bytes_per_pixel)} GiB per megapixel</b> + ${gib(r.fixed_bytes)} GiB fixed.${limitText}${maxTile}
        ${r.saved ? "Saved as calibration." : "Not saved."}</p>`;
    } else if (latest.kind === "bench" && latest.status === "done" && r.largest_ok) {
      summary = `<p>Only one size ran, so no line was fitted.${limitText}${maxTile}</p>`;
    } else if (latest.kind === "bench" && latest.status === "done") {
      summary = `<p class="bad">Even ${r.smallest_oom || 128}² px ran out of VRAM – the weights probably do not fit: try weight offload "on" or the INT8 model.</p>`;
    } else if (latest.kind === "convert" && r.output) {
      summary = `<p>Wrote ${esc(r.output)} (${bytes(r.wan_bytes)}, ${r.layers} layers, worst weight error ${r.worst_error}) in ${dur(r.seconds)}.</p>`;
    }
    box.innerHTML = `<h2>${title} <span class="status st-${latest.status}">${latest.status}</span></h2>
      ${latest.info?.gpu_name ? `<p class="hint">${esc(latest.info.gpu_name)} · offload ${latest.info.offload ? "on" : "off"}${latest.info.weights_bytes ? ` · weights ${gib(latest.info.weights_bytes)} GiB in VRAM` : ""}</p>` : ""}
      ${prog}
      ${points ? `<table><thead><tr><th>Tile (in → out)</th><th>Input</th><th>Peak VRAM above weights</th><th>Speed</th><th>Output</th></tr></thead><tbody>${points}</tbody></table>` : ""}
      ${summary}
      ${latest.error ? `<pre class="bad">${esc(latest.error)}</pre>` : ""}
      <details ${running ? "open" : ""}><summary>log</summary>
        <div class="toolbar"><button type="button" data-copy-el="#task-lines">Copy summary</button>
          ${latest.log_path ? `<button type="button" data-copy-url="api/tasks/${latest.id}/log">Copy full log</button>
          <a class="button" href="api/tasks/${latest.id}/log?download=true">Download full log</a>` : ""}</div>
        <pre id="task-lines">${esc((latest.lines || []).join("\n"))}</pre></details>`;
  }
  $("#task-history tbody").innerHTML = tasks.filter((t) => t.status !== "running").map((t) => {
    const r = t.result || {};
    const res = t.kind === "bench" ? (r.bytes_per_pixel ? `${gibPerMp(r.bytes_per_pixel)} GiB/MP, ${(t.points || []).filter((p) => !p.oom).map((p) => `${p.size}²: ${p.fps.toFixed(2)} fps`).join(", ")}` : "")
      : (r.output ? esc(r.output) : "");
    return `<tr class="st-${t.status}"><td>${date(t.started)}</td><td>${t.kind === "bench" ? `bench ${esc(t.params.model)} GPU ${t.params.gpu}` : `convert ${esc(t.params.model)}`}</td>
      <td><span class="status">${t.status}</span></td><td><small>${res}${t.error ? `<span class="bad">${esc(t.error.split("\n")[0])}</span>` : ""}</small></td></tr>`;
  }).join("") || `<tr><td colspan="4" class="hint">No tasks yet.</td></tr>`;
  if (system && $("#tab-bench").classList.contains("active")) renderModels();
}

$("#bench-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const fd = new FormData(ev.target);
  const body = {
    gpu: Number(fd.get("gpu")), model: fd.get("model"), offload: fd.get("offload"), frames: Number(fd.get("frames")),
    sizes: String(fd.get("sizes")).split(/[\s,]+/).filter(Boolean).map(Number), save: fd.get("save") === "on",
  };
  $("#bench-msg").textContent = "";
  try { await api("api/bench", { method: "POST", body: JSON.stringify(body) }); $("#bench-msg").textContent = "started"; }
  catch (err) { $("#bench-msg").textContent = err.message; }
});
$("#task-cancel").addEventListener("click", async () => {
  if (!confirm("Cancel the running task?")) return;
  try { await api("api/tasks/cancel", { method: "POST" }); } catch (err) { alert(err.message); }
});
document.addEventListener("click", async (ev) => {
  const t = ev.target;
  try {
    if (t.dataset?.calibReset) {
      if (!confirm(`Remove the calibration of ${t.dataset.calibReset} and use the analytic estimate again?`)) return;
      await api(`api/calibration/${encodeURIComponent(t.dataset.calibReset)}`, { method: "DELETE" });
      loadBench();
    } else if (t.dataset?.calibEdit) {
      const mp = prompt("VRAM per megapixel of model input (GiB):", t.dataset.mp);
      if (mp === null) return;
      const fixed = prompt("Fixed VRAM on top of the weights (GiB):", t.dataset.fixed);
      if (fixed === null) return;
      await api(`api/calibration/${encodeURIComponent(t.dataset.calibEdit)}`, { method: "PUT", body: JSON.stringify({ gib_per_megapixel: Number(mp), fixed_gib: Number(fixed) }) });
      loadBench();
    } else if (t.dataset?.convert) {
      const device = $(`select[data-convert-device="${t.dataset.convert}"]`).value;
      await api(`api/models/${encodeURIComponent(t.dataset.convert)}/convert`, { method: "POST", body: JSON.stringify({ device }) });
    } else if (t.dataset?.modelDownload) {
      await api(`api/models/${encodeURIComponent(t.dataset.modelDownload)}/download`, { method: "POST" });
      setTimeout(loadBench, 1000);
    }
  } catch (err) { alert(err.message); }
});

// ------------------------------------------------------------------ logs tab
// Default: only the current server run; "include older runs" adds earlier runs and relayvsr.log.1.
const logScope = () => ($("#log-previous").checked ? "&previous=true" : "");
async function loadAppLog() {
  const lines = $("#log-lines").value;
  const pre = $("#app-log");
  try {
    const res = await fetch(`api/logs?tail=${lines}${logScope()}`);
    if (!res.ok) throw new Error(res.statusText);
    const text = await res.text();
    const started = parseFloat(res.headers.get("X-Log-Session-Start") || "");
    const atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 20 || !pre.textContent;
    pre.textContent = text;
    if (atEnd) pre.scrollTop = pre.scrollHeight;
    const scope = $("#log-previous").checked ? "all runs" : started ? `since the server start at ${new Date(started * 1000).toLocaleString()}` : "";
    $("#log-msg").textContent = `${scope ? scope + " · " : ""}updated ${new Date().toLocaleTimeString()}`;
  } catch (err) { $("#log-msg").textContent = `log unavailable: ${err.message}`; }
}
function updateLogDownload() {
  $("#log-download").href = `api/logs?download=true${logScope()}`;
  $("#log-download").textContent = $("#log-previous").checked ? "Download full log (all runs)" : "Download log (this run)";
}
updateLogDownload();
$("#log-refresh").addEventListener("click", loadAppLog);
$("#log-lines").addEventListener("change", loadAppLog);
$("#log-previous").addEventListener("change", () => { $("#app-log").textContent = ""; updateLogDownload(); loadAppLog(); });
$("#log-copy").addEventListener("click", async (ev) => {
  try { flash(ev.target, (await copyText(await api(`api/logs?tail=0${logScope()}`))) ? "Copied" : "Copy failed"); }
  catch { flash(ev.target, "Copy failed"); }
});
setInterval(() => { if ($("#tab-logs").classList.contains("active") && $("#log-follow").checked) loadAppLog(); }, 3000);

connect();
loadSystem().catch((err) => console.error(err));

// ------------------------------------------------------------------ GPUs page
// Samples come from /api/gpus/usage (nvidia-smi every 2 s on the server, 10 min history).
const usage = { samples: [], keep: 300, busy: false };
const GIB = 1024;  // nvidia-smi reports MiB
const num = (v, d = 0) => (v === null || v === undefined ? "–" : Number(v).toFixed(d));

async function loadUsage() {
  if (usage.busy) return;
  usage.busy = true;
  try {
    const since = usage.samples.length ? usage.samples[usage.samples.length - 1].t : 0;
    if (!usage.samples.length) $("#gpu-updated").textContent = "loading… (first nvidia-smi sample)";
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 20000);
    let data;
    try { data = await api(`api/gpus/usage?since=${since}`, { signal: ctl.signal }); } finally { clearTimeout(timer); }
    usage.keep = data.keep || usage.keep;
    usage.samples.push(...data.samples);
    if (usage.samples.length > usage.keep) usage.samples.splice(0, usage.samples.length - usage.keep);
    const newest = usage.samples.length ? usage.samples[usage.samples.length - 1].t : 0;
    while (usage.samples.length && usage.samples[0].t < newest - usage.keep * 2) usage.samples.shift();
    usage.job = data.job;
    $("#gpu-error").textContent = data.error || "";
    $("#gpu-error").classList.toggle("hidden", !data.error);
    renderUsage();
  } catch (err) {
    $("#gpu-error").textContent = `could not load GPU usage: ${err.name === "AbortError" ? "no answer from the server within 20 s" : err.message}`;
    $("#gpu-error").classList.remove("hidden");
  } finally { usage.busy = false; }
}
setInterval(() => { if ($("#tab-gpus").classList.contains("active")) loadUsage(); }, 2000);

function stat(label, value, unit = "", meterPct = null) {
  return `<div class="stat"><div class="label">${label}</div><div class="value">${value}${unit ? ` <small>${unit}</small>` : ""}</div>${
    meterPct === null ? "" : `<div class="meter"><span style="width:${Math.max(0, Math.min(100, meterPct)).toFixed(1)}%"></span></div>`}</div>`;
}

// Single-series line chart with area fill, fixed y range [0, max], crosshair + tooltip on hover.
function sparkline(id, title, points, max, fmt) {
  const W = 600, H = 72;
  const t1 = points.length ? points[points.length - 1].t : Date.now() / 1000;
  const t0 = t1 - usage.keep * 2;
  const x = (t) => ((t - t0) / (t1 - t0)) * W;
  const y = (v) => H - (Math.max(0, Math.min(max, v)) / max) * H;
  // only the visible window; history can be older (sampling pauses while nobody has the page open)
  const valid = points.filter((p) => p.v !== null && p.v !== undefined && p.t >= t0);
  // break the line where samples are missing instead of drawing a slope across the gap
  const segments = [];
  for (const p of valid) {
    const seg = segments[segments.length - 1];
    if (!seg || p.t - seg[seg.length - 1].t > 10) segments.push([p]); else seg.push(p);
  }
  const shapes = segments.map((seg) => {
    const line = seg.map((p) => `${x(p.t).toFixed(1)},${y(p.v).toFixed(1)}`).join(" ");
    const area = `${x(seg[0].t).toFixed(1)},${H} ${line} ${x(seg[seg.length - 1].t).toFixed(1)},${H}`;
    return `<polygon class="area" points="${area}"/><polyline class="line" points="${line}" vector-effect="non-scaling-stroke"/>`;
  }).join("");
  const last = valid[valid.length - 1];
  return `<div class="spark" id="${id}" data-t0="${t0}" data-t1="${t1}">
    <div class="title"><span>${title}</span><span>${last ? fmt(last.v) : "–"}</span></div>
    <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="${esc(title)}">
      <line class="grid" x1="0" x2="${W}" y1="${H / 2}" y2="${H / 2}" vector-effect="non-scaling-stroke"/>
      <line class="grid" x1="0" x2="${W}" y1="${H}" y2="${H}" vector-effect="non-scaling-stroke"/>
      ${shapes}
      <line class="cursor hidden" y1="0" y2="${H}" vector-effect="non-scaling-stroke"/>
    </svg>
    <div class="axis"><span>−${Math.round((usage.keep * 2) / 60)} min</span><span>${fmt(max / 2)}</span><span>now · max ${fmt(max)}</span></div>
    <div class="tip hidden"></div>
  </div>`;
}
const sparkData = {};
let lastPointer = null;
document.addEventListener("mousemove", (ev) => { lastPointer = { x: ev.clientX, y: ev.clientY }; sparkHover(ev.clientX, ev.clientY); });
function sparkHover(clientX, clientY) {
  const under = document.elementFromPoint(clientX, clientY);
  const box = under && under.closest && under.closest(".spark");
  $$(".spark .tip").forEach((tip) => { if (!box || tip.parentElement !== box) tip.classList.add("hidden"); });
  $$(".spark .cursor").forEach((c) => { if (!box || !box.contains(c)) c.classList.add("hidden"); });
  if (!box || !sparkData[box.id]) return;
  const svg = box.querySelector("svg");
  const rect = svg.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
  const t0 = parseFloat(box.dataset.t0), t1 = parseFloat(box.dataset.t1);
  const t = t0 + frac * (t1 - t0);
  const { points, fmt } = sparkData[box.id];
  let best = null;
  for (const p of points) if (p.v !== null && p.v !== undefined && (!best || Math.abs(p.t - t) < Math.abs(best.t - t))) best = p;
  if (!best || Math.abs(best.t - t) > 10) return;
  const px = ((best.t - t0) / (t1 - t0));
  const cursor = svg.querySelector(".cursor");
  cursor.setAttribute("x1", px * 600); cursor.setAttribute("x2", px * 600); cursor.classList.remove("hidden");
  const tip = box.querySelector(".tip");
  tip.textContent = `${new Date(best.t * 1000).toLocaleTimeString()} · ${fmt(best.v)}`;
  tip.style.left = `${Math.max(60, Math.min(rect.width - 60, px * rect.width))}px`;
  tip.classList.remove("hidden");
}

function renderUsage() {
  const samples = usage.samples;
  const latest = samples[samples.length - 1];
  if (!latest) { $("#gpu-updated").textContent = "no data yet"; return; }
  $("#gpu-updated").textContent = `updated ${new Date(latest.t * 1000).toLocaleTimeString()} · every 2 s`;
  const job = usage.job;
  $("#gpu-job").textContent = job ? `Running job: ${job.input} on GPU ${job.gpus.join(", ")}` : "No job running.";
  const series = (index, key) => samples.map((s) => ({ t: s.t, v: (s.gpus.find((g) => g.index === index) || {})[key] }));
  const pct = (v) => `${num(v)} %`;
  const gib = (v) => `${(v / GIB).toFixed(1)} GiB`;
  $("#gpu-cards").innerHTML = latest.gpus.map((g) => {
    const total = g["memory.total"] || 1;
    const used = g["memory.used"] || 0;
    const apps = latest.apps.filter((a) => a.gpu_uuid === g.uuid);
    const inJob = job && job.gpus.includes(g.index);
    const util = series(g.index, "utilization.gpu");
    const mem = series(g.index, "memory.used");
    sparkData[`spark-u-${g.index}`] = { points: util, fmt: pct };
    sparkData[`spark-m-${g.index}`] = { points: mem, fmt: gib };
    return `<div class="gpu-card">
      <h3>GPU ${g.index} · ${esc(g.name)} <small>${esc(g.pstate || "")}${inJob ? " · in use by the job" : ""}</small></h3>
      <div class="stat-row">
        ${stat("GPU load", num(g["utilization.gpu"]), "%", g["utilization.gpu"])}
        ${stat("VRAM", (used / GIB).toFixed(1), `/ ${(total / GIB).toFixed(1)} GiB`, (100 * used) / total)}
        ${stat("Temperature", num(g["temperature.gpu"]), "°C")}
        ${stat("Power", num(g["power.draw"]), g["power.limit"] ? `/ ${num(g["power.limit"])} W` : "W")}
        ${stat("SM clock", num(g["clocks.sm"]), g["clocks.max.sm"] ? `/ ${num(g["clocks.max.sm"])} MHz` : "MHz")}
        ${g["utilization.encoder"] !== undefined ? stat("NVENC / NVDEC", `${num(g["utilization.encoder"])} / ${num(g["utilization.decoder"])}`, "%") : ""}
        ${stat("PCIe", g["pcie.link.gen.current"] ? `${g["pcie.link.gen.current"]}×${num(g["pcie.link.width.current"])}` : "–", "gen×lanes")}
      </div>
      ${sparkline(`spark-u-${g.index}`, "GPU load", util, 100, pct)}
      ${sparkline(`spark-m-${g.index}`, "VRAM used", mem, total, gib)}
      ${apps.length ? `<table><thead><tr><th>PID</th><th>Process</th><th>VRAM</th></tr></thead><tbody>${apps.map((a) =>
        `<tr><td>${a.pid}</td><td>${esc(a.name)}${a.label ? ` <small class="hint">(${esc(a.label)})</small>` : ""}</td><td>${num(a.memory_mb / GIB, 1)} GiB</td></tr>`).join("")}</tbody></table>`
        : `<p class="hint">No processes on this GPU.</p>`}
    </div>`;
  }).join("") || `<p class="hint">No GPUs found.</p>`;
  const h = latest.host || {};
  const gb = (b) => (b / 1024 ** 3).toFixed(1);
  $("#host-stats").innerHTML = [
    stat("CPU", num(h.cpu_pct), `% of ${h.cpus || "?"} threads`, h.cpu_pct ?? null),
    h.ram_total ? stat("RAM", gb(h.ram_used), `/ ${gb(h.ram_total)} GiB`, (100 * h.ram_used) / h.ram_total) : "",
    h.scratch_total ? stat("Scratch (chunk buffers)", gb(h.scratch_used), `/ ${gb(h.scratch_total)} GiB`, (100 * h.scratch_used) / h.scratch_total) : "",
  ].join("");
  if (lastPointer) sparkHover(lastPointer.x, lastPointer.y);  // keep the tooltip across the 2 s re-render
}
