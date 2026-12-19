/* Scenario builder: left drawer on Live. Ignition, weather, resources, map tools, strategy, run, presets, upload. */
const SCN_UNITS = ["ground_crew", "engine", "dozer", "air_tanker"];
const SCN = {
  open: false, tool: null, draft: [], hover: null, drag: null, busy: false, msg: "", init: false, up: null,
  ws: 21.6, wd: 270, rh: 30, temp: 24, shiftOn: false, shiftMin: 240, shiftDir: 45, shiftKmh: 32,
  units: { ground_crew: 2, engine: 2, dozer: 1, air_tanker: 1 }, cool: 1, starts: {}, base: [32, 60],
  ign: [], polys: [], lines: [], strat: "all",
  whatIf: null, storedId: null, set: null, summary: null,
};
const SCN_PRESETS = {
  wenlock: { label: "Wenlock grassland, afternoon wind", ws: 25, wd: 250, rh: 22, temp: 31, shiftOn: false, grass: true },
  night: { label: "Night, low wind", ws: 5, wd: 300, rh: 85, temp: 12, shiftOn: false },
  shiftne: { label: "Wind shift to NE", ws: 18, wd: 270, rh: 30, temp: 24, shiftOn: true, shiftMin: 240, shiftDir: 45, shiftKmh: 32 },
};
const STRATS = { none: ["no_intervention"], greedy: ["baseline_greedy"], optimised: ["optimised"], all: ["no_intervention", "baseline_greedy", "optimised"] };

function scnSeed() {
  const rp = S.replays[SCN.storedId || S.runId];
  if (SCN.init || !rp) return;
  const w = windAt(rp, 0, runWeather(S.runId));
  if (w) { SCN.ws = Math.round(w.speed * 3.6); SCN.wd = Math.round(w.dir); }
  const f0 = rp.frames[0].units, cnt = {};
  for (const u of f0) cnt[u.type] = (cnt[u.type] || 0) + 1;
  if (f0.length) { for (const k of SCN_UNITS) SCN.units[k] = cnt[k] || 0; SCN.base = [f0[0].x, f0[0].y]; }
  SCN.init = true;
}
function scnGrid() { const rp = S.replays[SCN.storedId || S.runId]; return rp && rp.grid_static; }
function scnUnitIds() { return SCN_UNITS.flatMap((t) => Array.from({ length: SCN.units[t] }, (_, i) => t + "_" + i)); }
function scnFan() {
  const o = {}; let k = 0;
  for (const id of scnUnitIds()) { o[id] = [Math.max(0, Math.min(63, SCN.base[0] + (k % 3) - 1)), Math.max(0, Math.min(63, SCN.base[1] - Math.floor(k / 3)))]; k++; }
  return o;
}
function scnCompact(msg) { SCN.msg = msg || ""; }

function scnOverrides() {
  const ov = { wind_speed_ms: +(SCN.ws / 3.6).toFixed(2), wind_dir_deg: SCN.wd % 360, rh_pct: SCN.rh, temp_c: SCN.temp, unit_counts: { ...SCN.units } };
  if (SCN.shiftOn) { ov.shift_at_step = Math.max(1, Math.round(SCN.shiftMin / 10)); ov.shift_dir_deg = SCN.shiftDir % 360; ov.shift_speed_ms = +(SCN.shiftKmh / 3.6).toFixed(2); }
  if (SCN.ign.length) ov.ignitions = SCN.ign.map((p) => [p[0], p[1]]);
  if (SCN.cool !== 1) ov.cooldown_mult = SCN.cool;
  const ids = new Set(scnUnitIds()), st = {};
  for (const [id, p] of Object.entries(SCN.starts)) if (ids.has(id)) st[id] = p;
  if (Object.keys(st).length) ov.unit_starts = st;
  if (SCN.polys.length) ov.no_go_polygons = SCN.polys;
  if (SCN.lines.length) ov.precut_lines = SCN.lines;
  return ov;
}
function scnState() { return { version: 1, strat: SCN.strat, ws_kmh: SCN.ws, wd: SCN.wd, rh: SCN.rh, temp: SCN.temp, shift: { on: SCN.shiftOn, min: SCN.shiftMin, dir: SCN.shiftDir, kmh: SCN.shiftKmh }, units: SCN.units, cool: SCN.cool, starts: SCN.starts, ignitions: SCN.ign, no_go: SCN.polys, precut: SCN.lines }; }
function scnLoad(j) {
  const n = (v, d) => (typeof v === "number" && isFinite(v) ? v : d);
  SCN.ws = n(j.ws_kmh, SCN.ws); SCN.wd = n(j.wd, SCN.wd); SCN.rh = n(j.rh, SCN.rh); SCN.temp = n(j.temp, SCN.temp);
  const sh = j.shift || {}; SCN.shiftOn = !!sh.on; SCN.shiftMin = n(sh.min, SCN.shiftMin); SCN.shiftDir = n(sh.dir, SCN.shiftDir); SCN.shiftKmh = n(sh.kmh, SCN.shiftKmh);
  if (j.units && typeof j.units === "object") for (const k of SCN_UNITS) SCN.units[k] = Math.max(0, Math.min(12, n(j.units[k], SCN.units[k])));
  SCN.cool = n(j.cool, 1); SCN.starts = j.starts && typeof j.starts === "object" ? j.starts : {};
  SCN.ign = Array.isArray(j.ignitions) ? j.ignitions : []; SCN.polys = Array.isArray(j.no_go) ? j.no_go : []; SCN.lines = Array.isArray(j.precut) ? j.precut : [];
  if (STRATS[j.strat]) SCN.strat = j.strat;
}
function scnPreset(key) {
  const p = SCN_PRESETS[key]; if (!p) return;
  SCN.ws = p.ws; SCN.wd = p.wd; SCN.rh = p.rh; SCN.temp = p.temp; SCN.shiftOn = !!p.shiftOn;
  if (p.shiftOn) { SCN.shiftMin = p.shiftMin; SCN.shiftDir = p.shiftDir; SCN.shiftKmh = p.shiftKmh; }
  SCN.ign = []; SCN.polys = []; SCN.lines = []; SCN.starts = {}; SCN.cool = 1;
  if (p.grass) { const c = scnRiskCells(1, "grass"); if (c.length) SCN.ign = c; }
  scnCompact("Preset loaded: " + p.label + ". Press Run.");
}
/* Sample n burnable cells weighted by ignition risk (optionally grass only), away from the grid edge. */
function scnRiskCells(n, only) {
  const gs = scnGrid(); if (!gs) return [];
  const N = gs.n || 64, w = [], pos = [];
  for (let y = 8; y < N - 8; y++) for (let x = 8; x < N - 8; x++) {
    if (!gs.burnable[y][x] || (only === "grass" && gs.fuel_class && gs.fuel_class[y][x] !== 1)) continue;
    const r = (gs.ignition_prob && gs.ignition_prob[y][x]) || 0;
    pos.push([x, y]); w.push(r > 0 ? r : 1e-4);
  }
  const out = [];
  for (let k = 0; k < n && pos.length; k++) {
    const tot = w.reduce((a, b) => a + b, 0); let t = Math.random() * tot, i = 0;
    while (i < w.length - 1 && t > w[i]) { t -= w[i]; i++; }
    out.push(pos[i]); pos.splice(i, 1); w.splice(i, 1);
  }
  return out;
}

/* ---------- drawer markup ---------- */
function fld(id, label, val, min, max, step) {
  return '<label class="fld"><span>' + label + '</span><input id="' + id + '" type="number" min="' + min + '" max="' + max + '" step="' + step + '" value="' + val + '"></label>';
}
function dialSvg() {
  const to = (SCN.wd + 180) % 360, a = (SCN.wd * Math.PI) / 180;
  return '<svg id="sc-dial" viewBox="0 0 64 64" width="64" height="64" role="slider" aria-label="Wind from direction" aria-valuenow="' + SCN.wd + '"><circle cx="32" cy="32" r="28" fill="none" stroke="#262C36" stroke-width="2"/>' +
    '<text x="32" y="11" text-anchor="middle" fill="#8B949E" font-size="12">N</text><g transform="rotate(' + to + ' 32 32)"><line x1="32" y1="46" x2="32" y2="22" stroke="#E6E8EB" stroke-width="2.5" stroke-linecap="round"/><polygon points="32,16 26,26 38,26" fill="#E6E8EB"/></g>' +
    '<circle cx="' + (32 + 28 * Math.sin(a)) + '" cy="' + (32 - 28 * Math.cos(a)) + '" r="4.5" fill="#FF6A1A"/></svg>';
}
function sec(title, body, hint) { return '<section class="ds"><h3>' + title + (hint ? ' <span class="muted">' + hint + "</span>" : "") + "</h3>" + body + "</section>"; }
function toolBtn(id, label, on) { return '<button class="btn sm' + (on ? " primary" : "") + '" id="' + id + '">' + label + "</button>"; }
function listChips(items, kind) {
  return items.map((it, i) => '<button class="chip" data-del="' + kind + ':' + i + '" title="Remove">' + (kind === "poly" ? "No-go " : "Cut ") + (i + 1) + " (" + it.length + " pts) \u00D7</button>").join("");
}
function resultHtml() {
  const r = SCN.summary; if (!r) return "";
  const rows = Object.keys(r.scenarios).map((s) => {
    const m = r.scenarios[s].mean, on = SCN.set && SCN.whatIf === SCN.set[s];
    return '<tr class="' + (on ? "on" : "") + '" data-view="' + s + '"><td>' + SCEN[s] + '</td><td class="r">' + num(m.burned_area_ha, 0) + '</td><td class="r">' + num(m.containment_time_min, 0) + '</td><td class="r">' + num(m.resources_used, 0) + "</td></tr>";
  }).join("");
  return '<div class="res"><div class="muted">' + esc(r.label) + '. Means over seeds 0\u2013' + (r.n_seeds - 1) + '; map shows seed 0. Click a row to view it.</div><table class="tbl mini"><thead><tr><th>Strategy</th><th class="r">ha</th><th class="r">min</th><th class="r">res.</th></tr></thead><tbody>' + rows + "</tbody></table></div>";
}
function drawerHtml() {
  scnSeed();
  const dir = SCN.wd + "\u00B0 " + compass(SCN.wd);
  const up = SCN.up;
  return '<aside class="drawer" id="drawer" aria-label="Scenario builder"><div class="dh"><h2>Scenario builder</h2><button class="btn sm" id="sc-close">Close</button></div><div class="db">' +
    sec("Presets", '<div class="row"><select id="sc-preset" aria-label="Preset"><option value="">Choose preset\u2026</option>' + Object.entries(SCN_PRESETS).map(([k, p]) => '<option value="' + k + '">' + p.label + "</option>").join("") + "</select></div>" +
      '<div class="row"><button class="btn sm" id="sc-save">Save JSON</button><label class="btn sm filebtn">Load JSON<input type="file" id="sc-load" accept="application/json,.json" hidden></label><button class="btn sm" id="sc-reset">Reset</button></div>') +
    sec("Ignition", '<div class="row">' + toolBtn("sc-t-ignite", SCN.tool === "ignite" ? "Click map\u2026" : "Add / remove cells", SCN.tool === "ignite") + '<button class="btn sm" id="sc-rand">Random by risk</button><button class="btn sm" id="sc-clr-ign">Clear</button></div>' +
      '<div class="muted">' + (SCN.ign.length ? SCN.ign.length + " cell(s): " + SCN.ign.map((p) => "(" + p[0] + "," + p[1] + ")").join(" ") : "None set: the risk model places the ignition.") + "</div>") +
    sec("Weather", '<div class="wx"><div id="dialwrap">' + dialSvg() + '</div><div class="wxf">' + fld("sc-ws", "Wind km/h (0\u201360)", SCN.ws, 0, 60, 1) + fld("sc-wd", "From \u00B0 (" + dir + ")", SCN.wd, 0, 359, 5) + "</div></div>" +
      '<div class="g2">' + fld("sc-rh", "RH %", SCN.rh, 5, 100, 1) + fld("sc-temp", "Temp \u00B0C", SCN.temp, -10, 50, 1) + "</div>" +
      '<label class="chk"><input type="checkbox" id="sc-shift"' + (SCN.shiftOn ? " checked" : "") + "> Wind shift</label>" +
      (SCN.shiftOn ? '<div class="g3">' + fld("sc-sm", "At T+ min", SCN.shiftMin, 10, 710, 10) + fld("sc-sd", "From \u00B0", SCN.shiftDir, 0, 359, 5) + fld("sc-sk", "km/h", SCN.shiftKmh, 0, 60, 1) + "</div>" : "")) +
    sec("Resources", '<div class="g4">' + SCN_UNITS.map((k) => fld("sc-u-" + k, UNIT_NAME[k], SCN.units[k], 0, 12, 1)).join("") + "</div>" +
      '<label class="fld"><span>Cooldown \u00D7<b id="sc-cv"> ' + SCN.cool.toFixed(2) + '</b></span><input type="range" id="sc-cool" min="0.25" max="4" step="0.25" value="' + SCN.cool + '"></label>' +
      '<div class="row">' + toolBtn("sc-t-unit", SCN.tool === "unit" ? "Drag units on map\u2026" : "Drag start positions", SCN.tool === "unit") + '<button class="btn sm" id="sc-ureset">Reset positions</button></div>') +
    sec("Map tools", '<div class="row">' + toolBtn("sc-t-nogo", SCN.tool === "nogo" ? "Click vertices\u2026" : "Draw no-go polygon", SCN.tool === "nogo") + toolBtn("sc-t-cut", SCN.tool === "cut" ? "Click points\u2026" : "Draw firebreak line", SCN.tool === "cut") +
      (SCN.tool === "nogo" || SCN.tool === "cut" ? '<button class="btn sm primary" id="sc-finish">Finish (Enter)</button><button class="btn sm" id="sc-cancel">Cancel</button>' : "") + "</div>" +
      '<div class="chips">' + listChips(SCN.polys, "poly") + listChips(SCN.lines, "line") + "</div>", "units avoid no-go; pre-cut cells start suppressed") +
    sec("Strategy", '<div class="seg" id="sc-strat">' + [["none", "None"], ["greedy", "Greedy"], ["optimised", "Optimised"], ["all", "All three"]].map(([k, l]) => '<button data-s="' + k + '" class="' + (SCN.strat === k ? "on" : "") + '">' + l + "</button>").join("") + "</div>") +
    sec("Run", '<div class="row"><button class="btn primary run" id="sc-run"' + (SCN.busy ? " disabled" : "") + ">" + (SCN.busy ? "Running 5 seeds\u2026" : "Run live preview") + '</button>' + (SCN.whatIf ? '<button class="btn sm" id="sc-back">Back to stored run</button>' : "") + "</div>" +
      '<div class="muted">live preview, 5 seeds; official results use 30</div>' + (SCN.msg ? '<div class="msg-line">' + esc(SCN.msg) + "</div>" : "") + resultHtml()) +
    sec("Upload CSV", '<div class="row"><select id="up-kind" aria-label="Kind"><option value="terrain">Terrain grid</option><option value="weather">Weather hourly</option></select><label class="btn sm filebtn">Choose file<input type="file" id="up-file" accept=".csv,text/csv" hidden></label></div>' +
      '<textarea id="up-map" rows="2" placeholder="Optional column mapping, one per line: canonical=your_column&#10;e.g. temp_c=temp_celsius"></textarea>' +
      (up ? (up.ok ? '<div class="upok">Accepted ' + esc(up.filename) + ": " + num(up.rows_out) + " clean rows. Cleaned in a temp dir; stored data is untouched.</div>" : '<div class="uperr">' + esc(up.error) + "</div>") : '<div class="muted">Same schema.yaml cleaning path as the twist. Nothing is saved.</div>')) +
    "</div></aside>";
}

/* ---------- behaviour ---------- */
function scnCell(ev) {
  const cv = document.getElementById("map"), r = cv.getBoundingClientRect(), n = (scnGrid() || {}).n || 64;
  const x = Math.floor(((ev.clientX - r.left) / r.width) * n), y = Math.floor(((ev.clientY - r.top) / r.height) * n);
  return x < 0 || y < 0 || x >= n || y >= n ? null : [x, y];
}
function scnBuilderView() {
  const starts = SCN.tool === "unit" ? SCN.starts : null;
  return { ign: SCN.ign, polys: SCN.polys, lines: SCN.lines, draft: SCN.draft, tool: SCN.tool, hover: SCN.hover, starts, drag: SCN.drag };
}
function scnReadFields() {
  const g = (id) => document.getElementById(id); if (!g("sc-ws")) return;
  const f = (id, lo, hi, d) => { const v = parseFloat(g(id) && g(id).value); return isFinite(v) ? Math.max(lo, Math.min(hi, v)) : d; };
  SCN.ws = f("sc-ws", 0, 60, SCN.ws); SCN.wd = ((f("sc-wd", 0, 360, SCN.wd) % 360) + 360) % 360; SCN.rh = f("sc-rh", 5, 100, SCN.rh); SCN.temp = f("sc-temp", -10, 50, SCN.temp);
  SCN.shiftOn = g("sc-shift").checked;
  if (SCN.shiftOn && g("sc-sm")) { SCN.shiftMin = f("sc-sm", 10, 710, SCN.shiftMin); SCN.shiftDir = f("sc-sd", 0, 360, SCN.shiftDir) % 360; SCN.shiftKmh = f("sc-sk", 0, 60, SCN.shiftKmh); }
  const before = JSON.stringify(SCN.units);
  for (const k of SCN_UNITS) SCN.units[k] = Math.round(f("sc-u-" + k, 0, 12, SCN.units[k]));
  if (before !== JSON.stringify(SCN.units) && Object.keys(SCN.starts).length) { const fan = scnFan(), ids = new Set(scnUnitIds()), keep = {}; for (const id of ids) keep[id] = SCN.starts[id] || fan[id]; SCN.starts = keep; }
  SCN.cool = parseFloat(g("sc-cool").value) || 1;
}
function scnRefresh() {
  const slot = document.getElementById("drawer-slot"); if (!slot) return;
  const old = document.querySelector("#drawer .db"), top = old ? old.scrollTop : 0;
  slot.innerHTML = SCN.open ? drawerHtml() : "";
  document.querySelector(".live").classList.toggle("dr-open", SCN.open);
  const nb = document.querySelector("#drawer .db"); if (nb) nb.scrollTop = top;
  scnBind();
  const m = document.getElementById("map"); if (m) m.style.cursor = SCN.tool ? (SCN.tool === "unit" ? "grab" : "crosshair") : "";
  const b = document.getElementById("btn-builder"); if (b) b.classList.toggle("primary", SCN.open);
  LiveView.update();
}
function scnFinish() {
  const min = SCN.tool === "nogo" ? 3 : 2;
  if (SCN.draft.length >= min) (SCN.tool === "nogo" ? SCN.polys : SCN.lines).push(SCN.draft.map((p) => [p[0], p[1]]));
  else if (SCN.draft.length) scnCompact("Need at least " + min + " points.");
  SCN.draft = []; SCN.tool = null; scnRefresh();
}
function scnSetTool(t) {
  scnReadFields(); SCN.draft = [];
  SCN.tool = SCN.tool === t ? null : t;
  if (SCN.tool === "unit" && !Object.keys(SCN.starts).length) SCN.starts = scnFan();
  scnRefresh();
}
async function scnRun() {
  scnReadFields();
  const strategies = STRATS[SCN.strat];
  SCN.busy = true; SCN.msg = ""; SCN.tool = null; SCN.draft = []; scnRefresh();
  try {
    const base = SCN.whatIf ? SCN.storedId : S.runId;
    const r = await api.simulateBatch({ scenarios: strategies, seeds: 5, seed_start: 0, overrides: scnOverrides(), save: true });
    for (const [s, rep] of Object.entries(r.replays)) S.replays[r.run_ids[s]] = rep;
    try { S.runs = (await api.listRuns()).runs || S.runs; } catch (e) { /* keep */ }
    SCN.storedId = base; SCN.set = r.run_ids; SCN.summary = r;
    const pick = r.run_ids.optimised ? "optimised" : strategies[strategies.length - 1];
    SCN.whatIf = r.run_ids[pick]; S.runId = SCN.whatIf; S.fi = 0;
    SCN.msg = "Done. Playing seed 0.";
    LiveView._cards = false;
  } catch (e) { SCN.msg = "Run failed: " + e.message; }
  SCN.busy = false; scnRefresh(); { const db = document.querySelector("#drawer .db"); if (db) db.scrollTop = db.scrollHeight; } S.sitrep = null; copilotFetchSitrep();
  if (SCN.whatIf && !SCN.msg.startsWith("Run failed")) setPlaying(true);
}
function scnBack() {
  setPlaying(false);
  S.runId = SCN.storedId; S.fi = 0; SCN.whatIf = null; SCN.set = null; SCN.summary = null; SCN.msg = "";
  LiveView._cards = false; scnRefresh(); S.sitrep = null; copilotFetchSitrep();
}
function scnDownload() {
  const blob = new Blob([JSON.stringify(scnState(), null, 2)], { type: "application/json" });
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "fireline-scenario.json"; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
async function scnUpload(file) {
  const kind = document.getElementById("up-kind").value;
  const map = {};
  for (const line of (document.getElementById("up-map").value || "").split(/\r?\n/)) { const m = line.match(/^\s*([\w]+)\s*=\s*(.+?)\s*$/); if (m) map[m[1]] = m[2]; }
  SCN.up = { ok: false, error: "Uploading " + file.name + "\u2026" }; scnRefresh();
  try {
    const text = await file.text();
    SCN.up = await api.uploadCsv({ kind, filename: file.name, content: text, mapping: map });
  } catch (e) { SCN.up = { ok: false, error: e.message }; }
  scnRefresh();
}
function scnBind() {
  const g = (id) => document.getElementById(id);
  const on = (id, ev, fn) => { const e = g(id); if (e) e.addEventListener(ev, fn); };
  if (!SCN.open || !g("drawer")) return;
  on("sc-close", "click", () => { SCN.open = false; SCN.tool = null; SCN.draft = []; scnRefresh(); });
  on("sc-preset", "change", (e) => { if (e.target.value) { scnPreset(e.target.value); scnRefresh(); } });
  on("sc-save", "click", () => { scnReadFields(); scnDownload(); });
  on("sc-load", "change", async (e) => { const f = e.target.files[0]; if (!f) return; try { scnLoad(JSON.parse(await f.text())); scnCompact("Loaded " + f.name); } catch (err) { scnCompact("Could not load scenario: " + err.message); } scnRefresh(); });
  on("sc-reset", "click", () => { SCN.init = false; SCN.ign = []; SCN.polys = []; SCN.lines = []; SCN.starts = {}; SCN.cool = 1; SCN.shiftOn = false; SCN.rh = 30; SCN.temp = 24; scnSeed(); scnCompact("Reset to the stored run's settings."); scnRefresh(); });
  on("sc-t-ignite", "click", () => scnSetTool("ignite"));
  on("sc-rand", "click", () => { scnReadFields(); SCN.ign = scnRiskCells(1); scnRefresh(); });
  on("sc-clr-ign", "click", () => { SCN.ign = []; scnRefresh(); });
  on("sc-t-unit", "click", () => scnSetTool("unit"));
  on("sc-ureset", "click", () => { scnReadFields(); SCN.starts = SCN.tool === "unit" ? scnFan() : {}; scnRefresh(); });
  on("sc-t-nogo", "click", () => scnSetTool("nogo"));
  on("sc-t-cut", "click", () => scnSetTool("cut"));
  on("sc-finish", "click", scnFinish);
  on("sc-cancel", "click", () => { SCN.draft = []; SCN.tool = null; scnRefresh(); });
  on("sc-run", "click", scnRun);
  on("sc-back", "click", scnBack);
  g("drawer").querySelectorAll("[data-del]").forEach((b) => b.addEventListener("click", () => { const [k, i] = b.dataset.del.split(":"); (k === "poly" ? SCN.polys : SCN.lines).splice(+i, 1); scnRefresh(); }));
  g("drawer").querySelectorAll("[data-s]").forEach((b) => b.addEventListener("click", () => { scnReadFields(); SCN.strat = b.dataset.s; scnRefresh(); }));
  g("drawer").querySelectorAll("tr[data-view]").forEach((r) => r.addEventListener("click", () => { const id = SCN.set && SCN.set[r.dataset.view]; if (id) { S.runId = id; SCN.whatIf = id; LiveView._cards = false; scnRefresh(); } }));
  g("drawer").querySelectorAll("input,select").forEach((el) => { if (el.id && el.id.startsWith("sc-") && el.type !== "file") el.addEventListener("change", () => { scnReadFields(); if (el.id === "sc-cool") { g("sc-cv").textContent = " " + SCN.cool.toFixed(2); return; } scnRefresh(); }); });
  on("up-file", "change", (e) => { if (e.target.files[0]) scnUpload(e.target.files[0]); });
  const dial = g("sc-dial");
  if (dial) {
    const setFrom = (ev) => { const r = dial.getBoundingClientRect(); let a = Math.atan2(ev.clientX - (r.left + r.width / 2), -(ev.clientY - (r.top + r.height / 2))) * 180 / Math.PI; SCN.wd = Math.round(((a % 360) + 360) % 360 / 5) * 5 % 360; g("dialwrap").innerHTML = dialSvg(); g("sc-wd").value = SCN.wd; };
    dial.addEventListener("pointerdown", (ev) => { setFrom(ev); const mv = (e) => setFrom(e); const up = () => { window.removeEventListener("pointermove", mv); window.removeEventListener("pointerup", up); scnRefresh(); }; window.addEventListener("pointermove", mv); window.addEventListener("pointerup", up); });
  }
}
function scnMapDown(ev) {
  if (!SCN.open || SCN.tool !== "unit") return;
  const c = scnCell(ev); if (!c) return;
  let best = null, bd = 2.2;
  for (const [id, p] of Object.entries(SCN.starts)) { const d = Math.hypot(p[0] - c[0], p[1] - c[1]); if (d < bd) { bd = d; best = id; } }
  if (best) { SCN.drag = best; document.getElementById("map").style.cursor = "grabbing"; ev.preventDefault(); }
}
function scnMapMove(ev) {
  if (!SCN.open || !SCN.tool) return;
  const c = scnCell(ev);
  if (SCN.drag && c) SCN.starts[SCN.drag] = c;
  SCN.hover = c;
  if (SCN.drag || SCN.draft.length) LiveView.update();
}
function scnMapUp() { if (SCN.drag) { SCN.drag = null; scnRefresh(); } }
function scnMapClick(ev) {
  if (!SCN.open || !SCN.tool || SCN.tool === "unit") return;
  const c = scnCell(ev); if (!c) return;
  if (SCN.tool === "ignite") {
    const gs = scnGrid();
    if (gs && !gs.burnable[c[1]][c[0]]) { scnCompact("That cell is not burnable (water / non-burnable)."); scnRefresh(); return; }
    const i = SCN.ign.findIndex((p) => p[0] === c[0] && p[1] === c[1]);
    if (i >= 0) SCN.ign.splice(i, 1); else if (SCN.ign.length < 20) SCN.ign.push(c);
    SCN.msg = ""; scnReadFields(); scnRefresh();
  } else {
    SCN.draft.push(c); LiveView.update();
  }
}
function scnMapDbl(ev) { if (SCN.tool === "nogo" || SCN.tool === "cut") { ev.preventDefault(); SCN.draft.pop(); scnFinish(); } }
