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

let system = null;
let jobs = [];
let currentId = null;

// ------------------------------------------------------------------ tabs
$$("nav button").forEach((btn) => btn.addEventListener("click", () => {
  $$("nav button").forEach((b) => b.classList.toggle("active", b === btn));
  $$(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${btn.dataset.tab}`));
  if (btn.dataset.tab === "files") loadFiles();
  if (btn.dataset.tab === "new") loadSystem();
}));

// ------------------------------------------------------------------ live jobs (WebSocket)
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}${location.pathname.replace(/[^/]*$/, "")}api/ws`);
  ws.onopen = () => { $("#conn").textContent = "live"; $("#conn").className = "badge ok"; };
  ws.onclose = () => { $("#conn").textContent = "reconnecting…"; $("#conn").className = "badge warn"; setTimeout(connect, 2000); };
  ws.onmessage = (ev) => { const data = JSON.parse(ev.data); jobs = data.jobs; currentId = data.current; renderJobs(); };
}

function progressOf(job) {
  const p = job.progress || {};
  const total = p.frames_total || job.resolved?.src?.frames || 0;
  const done = job.status === "done" ? total : (p.frames_written ?? job.state?.frames_written ?? 0);
  return { total, done, pct: total ? Math.min(100, (100 * done) / total) : 0, p };
}

const MODE = { "2d": "2D", sbs: "VR SBS", ar_roi: "AR ROI" };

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
    const speed = job.status === "running" && p.fps ? `${p.fps.toFixed(2)} fps · ${dur(p.eta_s)}` : "";
    return `<tr class="st-${job.status}">
      <td title="${esc(job.input_name)}">${esc(job.input_name)}</td>
      <td>${MODE[job.settings.mode]} · ${esc(job.settings.model.replace("RelayVSR_", ""))} · GPU ${job.settings.gpus.join(",")}</td>
      <td><span class="status">${job.status}</span>${job.status === "running" && p.phase ? ` <small>${esc(p.phase)}</small>` : ""}
          ${job.error ? `<details><summary>error</summary><pre>${esc(job.error)}</pre></details>` : ""}</td>
      <td><progress max="100" value="${pct}"></progress> <small>${done}/${total || "?"}</small></td>
      <td><small>${speed}</small></td>
      <td class="actions">${actions.join(" ")}</td></tr>`;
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
    `<li>GPU ${idx} ${esc(g.name || "")}: ${esc(g.state || "")}, ${g.units || 0} units${g.last_unit_s ? `, last ${g.last_unit_s}s` : ""}</li>`).join("");
  const regions = (p.regions || []).map((rg) =>
    `<li>${esc(rg.name)}: src ${rg.src.join(",")} → model ${rg.model_input.join("×")} → out ${rg.out[2] - rg.out[0]}×${rg.out[3] - rg.out[1]} (${rg.tiles} tile${rg.tiles > 1 ? "s" : ""})</li>`).join("");
  box.innerHTML = `
    <h2>Running: ${esc(job.input_name)}</h2>
    <div class="current-grid">
      <div>
        <p><progress max="100" value="${pct}" class="big"></progress> ${pct.toFixed(1)} %</p>
        <p>${esc(p.phase || "")} · frame ${done}/${total || "?"} · ${p.fps ? p.fps.toFixed(2) + " fps" : "–"} · ETA ${dur(p.eta_s) || "–"}</p>
        <p class="hint">${r.src ? `${r.src.width}×${r.src.height} @ ${r.src.fps.toFixed(2)} fps → ${r.out_w}×${r.out_h}` : ""}
          ${r.chunk_len ? ` · chunk ${r.chunk_len} (overlap ${r.overlap})` : ""} ${r.encoder ? ` · ${esc(r.encoder)}` : ""}</p>
        <ul>${gpus}</ul>
        <ul>${regions}</ul>
        <div class="row">
          ${job.status === "running" ? `<button data-act="pause" data-id="${job.id}">Pause (frees VRAM)</button>` : ""}
          <button data-act="abort" data-id="${job.id}" class="danger">Abort</button>
          <button id="log-btn" type="button">Log</button>
        </div>
        <pre id="log" class="hidden"></pre>
      </div>
      <img id="preview" src="api/jobs/${job.id}/preview.jpg?t=${Math.floor(Date.now() / 5000)}" onerror="this.style.visibility='hidden'" onload="this.style.visibility='visible'" alt="preview">
    </div>`;
  $("#log-btn").onclick = async () => { const pre = $("#log"); pre.classList.toggle("hidden"); pre.textContent = await api(`api/jobs/${job.id}/log`); };
}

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
  model.innerHTML = system.models.map((m) => `<option value="${m.name}">${m.name} (×${m.scale})${m.installed ? "" : " – not installed"}</option>`).join("");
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
  $("#output_width").value = p.output_width[mode];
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
async function loadInputs(select) {
  const files = await api("api/files");
  const sel = $("#input-select");
  const prev = select || sel.value;
  sel.innerHTML = `<option value="">– choose or upload –</option>` +
    files.uploads.map((f) => `<option value="${esc(f.name)}">${esc(f.name)} (${bytes(f.size)})</option>`).join("");
  if (prev) sel.value = prev;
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
    if (pi.width >= 2 * pi.height && $("#mode").value === "2d") { $("#mode").value = "sbs"; $("#mode").dispatchEvent(new Event("change")); }
  } catch (err) { $("#input-info").textContent = `probe failed: ${err.message}`; }
  updateSizeInfo();
}
$("#input-select").addEventListener("change", () => probeInput());

function updateSizeInfo() {
  if (!probeInfo || !system) { $("#size-info").textContent = ""; return; }
  const m = system.models.find((x) => x.name === $("#model").value);
  const scale = m ? m.scale : 4;
  const d = parseFloat(form.input_downscale.value) || 1;
  const mode = $("#mode").value;
  const ow = parseInt($("#output_width").value, 10) || Math.round(probeInfo.width / d * scale / 2) * 2;
  const oh = Math.round(ow * probeInfo.height / probeInfo.width / 2) * 2;
  const eyes = mode === "2d" ? 1 : 2;
  const mw = Math.round(probeInfo.width / eyes / d), mh = Math.round(probeInfo.height / d);
  const modelOut = `${mw * scale}×${mh * scale}`;
  $("#size-info").textContent = `Model input ${eyes === 2 ? "per eye " : ""}${mode === "ar_roi" ? "≤ " : ""}${mw}×${mh} → model output ${modelOut} → final ${ow}×${oh}` +
    (ow > 8192 && $("#codec").value === "hevc" ? " ⚠ wider than 8192: not playable on Quest / NVENC" : "");
}
["input", "change"].forEach((evt) => form.addEventListener(evt, (e) => { if (["input_downscale", "output_width", "model", "codec"].includes(e.target.name)) updateSizeInfo(); }));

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
  body.roi_per_chunk = form.roi_per_chunk.checked;
  for (const k of ["input_downscale", "output_width", "crf", "maxrate_mbps", "chunk_len", "chunk_overlap", "grid_cols", "grid_rows", "spatial_overlap", "seed", "roi_step"]) body[k] = Number(body[k]);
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
      if (res && res.done) { label.textContent = `uploaded as ${res.name}`; await loadInputs(res.name); break; }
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
      <td><a class="button" href="api/files/${kind}/${encodeURIComponent(f.name)}">Download</a></td></tr>`).join("")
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

connect();
loadSystem().catch((err) => console.error(err));
