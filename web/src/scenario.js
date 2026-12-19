/* Live-rail Scenario panel: what-if run via POST /simulate. Collapsed by default. */
const SCN_UNITS = ["ground_crew", "engine", "dozer", "air_tanker"];
const SCN = {
  open: false, add: false, busy: false, msg: "", init: false,
  wind_speed_ms: 6, wind_dir_deg: 270, shift_at: "", shift_dir_deg: 45, shift_speed_ms: 9,
  units: { ground_crew: 2, engine: 2, dozer: 1, air_tanker: 1 }, ign: [],
  whatIf: null, storedId: null,
};
function scnSeed() {
  const rp = activeReplay();
  if (!SCN.init && rp) {
    const w = windAt(rp, 0, runWeather(S.runId));
    if (w) { SCN.wind_speed_ms = Math.round(w.speed * 10) / 10; SCN.wind_dir_deg = Math.round(w.dir); }
    const cnt = {};
    for (const u of rp.frames[0].units) cnt[u.type] = (cnt[u.type] || 0) + 1;
    for (const k of SCN_UNITS) if (cnt[k] !== undefined) SCN.units[k] = cnt[k];
    SCN.init = true;
  }
}
function scnField(id, label, val, min, max, step) {
  return '<label class="fld"><span>' + label + '</span><input id="' + id + '" type="number" min="' + min + '" max="' + max + '" step="' + step + '" value="' + val + '"></label>';
}
function scenarioHtml() {
  scnSeed();
  const wi = SCN.whatIf;
  return '<section class="panel scn' + (SCN.open ? " open" : "") + '" id="scn"><button class="scn-h" id="scn-toggle" aria-expanded="' + SCN.open + '">' +
    '<h2>Scenario <span class="muted">what-if run</span></h2><span class="muted">' + (wi ? "what-if active" : SCN.open ? "close" : "open") + "</span></button>" +
    (SCN.open ? '<div class="scn-b"><div class="scn-g">' + scnField("sc-ws", "Wind m/s", SCN.wind_speed_ms, 0, 30, 0.5) + scnField("sc-wd", "Wind from \u00B0", SCN.wind_dir_deg, 0, 359, 5) +
      scnField("sc-ss", "Shift at step", SCN.shift_at, 1, 71, 1) + scnField("sc-sd", "Shift from \u00B0", SCN.shift_dir_deg, 0, 359, 5) + "</div>" +
      '<div class="scn-u">' + SCN_UNITS.map((k) => scnField("sc-u-" + k, UNIT_NAME[k], SCN.units[k], 0, 12, 1)).join("") + "</div>" +
      '<div class="scn-a"><button class="btn sm ' + (SCN.add ? "primary" : "") + '" id="sc-add">' + (SCN.add ? "Click map\u2026" : "Add ignition") + "</button>" +
      '<span class="muted">' + SCN.ign.length + " pending</span><button class=\"btn sm\" id=\"sc-clear\">Clear</button><span class=\"grow\"></span>" +
      (wi ? '<button class="btn sm" id="sc-back">Back to stored run</button>' : "") +
      '<button class="btn sm primary" id="sc-run"' + (SCN.busy ? " disabled" : "") + ">" + (SCN.busy ? "Running\u2026" : "Run") + "</button></div>" +
      '<div class="muted scn-m">' + esc(SCN.msg || "Runs " + (SCEN[(activeReplay() || { meta: {} }).meta.scenario] || "optimised") + " with these overrides, same seed.") + "</div></div>" : "") + "</section>";
}
function scnRead() {
  const g = (id) => document.getElementById(id);
  if (!g("sc-ws")) return;
  SCN.wind_speed_ms = +g("sc-ws").value; SCN.wind_dir_deg = +g("sc-wd").value;
  SCN.shift_at = g("sc-ss").value; SCN.shift_dir_deg = +g("sc-sd").value;
  for (const k of SCN_UNITS) SCN.units[k] = Math.max(0, Math.min(12, +g("sc-u-" + k).value || 0));
}
function scnRefresh() {
  const el = document.getElementById("scn");
  if (el) { el.outerHTML = scenarioHtml(); scnBind(); }
  document.querySelector(".rail").classList.toggle("scn-open", SCN.open);
  const m = document.getElementById("map"); if (m) m.style.cursor = SCN.add ? "crosshair" : "";
  LiveView.update();
}
async function scnRun() {
  scnRead();
  const rp = activeReplay();
  const base = SCN.whatIf ? SCN.storedId : S.runId;
  const sc = rp.meta.scenario, seed = rp.meta.seed || 0;
  const ov = { wind_speed_ms: SCN.wind_speed_ms, wind_dir_deg: SCN.wind_dir_deg, unit_counts: { ...SCN.units } };
  if (SCN.shift_at !== "") { ov.shift_at_step = +SCN.shift_at; ov.shift_dir_deg = SCN.shift_dir_deg; ov.shift_speed_ms = SCN.shift_speed_ms; }
  if (SCN.ign.length) ov.ignitions = SCN.ign.map((p) => [p[0], p[1]]);
  SCN.busy = true; SCN.msg = ""; scnRefresh();
  try {
    const resp = await api.simulate({ scenario: sc, seed, overrides: ov, save: true });
    S.replays[resp.run_id] = resp.replay;
    try { S.runs = (await api.listRuns()).runs || S.runs; } catch (e) { /* keep list */ }
    SCN.storedId = base; SCN.whatIf = resp.run_id; S.runId = resp.run_id; S.fi = 0; S.playing = false; SCN.add = false;
    SCN.msg = "Ran " + resp.run_id + ": " + num(resp.metrics.burned_area_ha, 0) + " ha burned.";
    LiveView._cards = false;
  } catch (e) { SCN.msg = "Run failed: " + e.message; }
  SCN.busy = false; scnRefresh(); copilotFetchSitrep();
}
function scnBack() {
  S.runId = SCN.storedId; S.fi = 0; SCN.whatIf = null; SCN.add = false; SCN.msg = ""; SCN.ign = [];
  LiveView._cards = false; scnRefresh(); copilotFetchSitrep();
}
function scnBind() {
  const g = (id) => document.getElementById(id);
  g("scn-toggle").addEventListener("click", () => { scnRead(); SCN.open = !SCN.open; if (!SCN.open) SCN.add = false; scnRefresh(); });
  if (!SCN.open) return;
  g("sc-add").addEventListener("click", () => { scnRead(); SCN.add = !SCN.add; scnRefresh(); });
  g("sc-clear").addEventListener("click", () => { scnRead(); SCN.ign = []; scnRefresh(); });
  g("sc-run").addEventListener("click", scnRun);
  const b = g("sc-back"); if (b) b.addEventListener("click", scnBack);
}
function scnMapClick(ev) {
  if (!SCN.add) return;
  const cv = document.getElementById("map"), r = cv.getBoundingClientRect(), n = (activeReplay().grid_static.n || 64);
  const x = Math.floor(((ev.clientX - r.left) / r.width) * n), y = Math.floor(((ev.clientY - r.top) / r.height) * n);
  if (x < 0 || y < 0 || x >= n || y >= n) return;
  const i = SCN.ign.findIndex((p) => p[0] === x && p[1] === y);
  if (i >= 0) SCN.ign.splice(i, 1); else SCN.ign.push([x, y]);
  scnRead(); scnRefresh();
}
