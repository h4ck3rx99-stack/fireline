/* Blackout tab: hidden fire state reconstructed from late, conflicting sensors (reads GET /blackout/{id}). */
const BK = { ids: [], fixtureIds: {}, data: {}, id: null, ci: 0, field: "p_affected_now", packets: true, pkAll: false, units: true, plan: "off", metric: "brier", err: null };
const BK_FIELDS = [
  ["none", "Terrain only"], ["p_burning_now", "Burning now"], ["p_affected_now", "Affected now"],
  ["uncertainty", "Uncertainty"], ["p_new_affected_3", "Forecast +30 min"], ["p_new_affected_6", "Forecast +60 min"],
];
/* colour-blind-safe sequential ramps: viridis for probabilities, a violet-to-white ramp for uncertainty */
const BK_RAMP = {
  p: [[0, [68, 1, 84]], [0.25, [59, 82, 139]], [0.5, [33, 144, 140]], [0.75, [93, 200, 99]], [1, [253, 231, 37]]],
  u: [[0, [48, 24, 96]], [0.5, [158, 123, 214]], [1, [245, 235, 255]]],
};
/* Okabe-Ito colours + a distinct shape per source so colour is never the only cue */
const BK_SRC = { DRONE_A: ["#56B4E9", "circle", "Drone A (mobile IR)"], DRONE_B: ["#CC79A7", "square", "Drone B (mobile IR)"], SAT_A: ["#F0E442", "diamond", "Satellite A (IR)"], GROUND_A: ["#FFFFFF", "triangle", "Ground A (heat nodes)"] };
const BK_STALE = 6, BK_LOW = 0.3;
const BK_MET = [["burned_area_ha", "Burned area (ha)", 0, -1], ["containment_time_min", "Containment (min)", 0, -1], ["resources_used", "Resources used", 0, -1], ["total_travel_km", "Travel (km)", 1, -1], ["cells_saved_high_risk", "High-risk cells saved", 0, 1], ["contained", "Contained (0 to 1)", 2, 1]];
const BK_TARGETS = [["p_burning_now", "Burning now"], ["p_affected_now", "Affected now"], ["p_new_affected_3", "New +30 min"], ["p_new_affected_6", "New +60 min"]];
let bkBase = null, bkBaseId = null, bkHits = [];

function bkRamp(name, v) {
  const st = BK_RAMP[name]; v = Math.max(0, Math.min(1, v));
  for (let i = 1; i < st.length; i++) if (v <= st[i][0]) {
    const [a, ca] = st[i - 1], [b, cb] = st[i], f = (v - a) / (b - a);
    return [0, 1, 2].map((k) => Math.round(ca[k] + (cb[k] - ca[k]) * f));
  }
  return st[st.length - 1][1];
}
/* model convention: x east, y NORTH. Screen row 0 is the top, so a cell (x, y) is drawn at screen row N-1-y. */
function bkPx(x, y, cell) { return [(x + 0.5) * cell, (63 - y + 0.5) * cell]; }
function bkCellTop(y, cell) { return (63 - y) * cell; }
/* one marker per cell: latest packet (smallest age), ties -> highest trust weight */
function bkLatest(pk) {
  const m = new Map();
  for (const p of pk) { const k = p.y * 64 + p.x, q = m.get(k); if (!q || p.age_steps < q.age_steps || (p.age_steps === q.age_steps && p.weight > q.weight)) m.set(k, p); }
  return [...m.values()];
}
function bkShown(cp) { return BK.pkAll ? cp.packets.filter((p) => p.age_steps <= BK_STALE) : bkLatest(cp.packets); }
function bkCur() { const d = BK.data[BK.id]; return d ? [d, d.checkpoints[Math.min(BK.ci, d.checkpoints.length - 1)]] : [null, null]; }
function bkRampName(f) { return f === "uncertainty" ? "u" : "p"; }

function bkBaseLayer(d) {   /* hillshade of elevation + rock, cached per scenario at 64x64 */
  if (bkBaseId === d.scenario_id && bkBase) return bkBase;
  const c = document.createElement("canvas"); c.width = c.height = 64; const x = c.getContext("2d"), im = x.createImageData(64, 64), E = d.terrain.elevation_m;
  for (let j = 0; j < 64; j++) for (let i = 0; i < 64; i++) {
    const dx = E[j][Math.min(63, i + 1)] - E[j][Math.max(0, i - 1)], dy = E[Math.max(0, j - 1)][i] - E[Math.min(63, j + 1)][i];   /* dy: screen-down (south) minus up (north) */
    const sh = Math.max(0, Math.min(1, 0.5 - (dx - dy) / 90)), g = 34 + sh * 52, rock = !d.terrain.burnable[j][i], k = ((63 - j) * 64 + i) * 4;
    im.data[k] = rock ? g * 0.75 : g; im.data[k + 1] = rock ? g * 0.8 : g; im.data[k + 2] = rock ? g * 1.15 + 14 : g * 1.03; im.data[k + 3] = 255;
  }
  x.putImageData(im, 0, 0); bkBase = c; bkBaseId = d.scenario_id; return c;
}
function bkShape(ctx, kind, x, y, r) {
  ctx.beginPath();
  if (kind === "circle") ctx.arc(x, y, r, 0, 6.2832);
  else if (kind === "square") ctx.rect(x - r, y - r, 2 * r, 2 * r);
  else if (kind === "diamond") { ctx.moveTo(x, y - r * 1.3); ctx.lineTo(x + r * 1.3, y); ctx.lineTo(x, y + r * 1.3); ctx.lineTo(x - r * 1.3, y); ctx.closePath(); }
  else { ctx.moveTo(x, y - r * 1.2); ctx.lineTo(x + r * 1.15, y + r * 0.9); ctx.lineTo(x - r * 1.15, y + r * 0.9); ctx.closePath(); }
}
function bkDraw() {
  const cv = document.getElementById("bk-cv"); if (!cv) return;
  const [d, cp] = bkCur(); if (!d) return;
  const size = Math.max(200, Math.round(cv.clientWidth)), dpr = window.devicePixelRatio || 1;
  if (cv.width !== Math.round(size * dpr)) { cv.width = cv.height = Math.round(size * dpr); }
  const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, size, size);
  const cell = size / 64;
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high"; ctx.drawImage(bkBaseLayer(d), 0, 0, size, size);
  ctx.strokeStyle = "rgba(139,148,158,.35)"; ctx.lineWidth = 1;     /* rock hatch */
  for (let j = 0; j < 64; j++) for (let i = 0; i < 64; i++) if (!d.terrain.burnable[j][i] && (i + j) % 3 === 0) { { const t = bkCellTop(j, cell); ctx.beginPath(); ctx.moveTo(i * cell, t + cell); ctx.lineTo((i + 1) * cell, t); ctx.stroke(); } }
  if (BK.field !== "none") {
    const g = cp[BK.field], rn = bkRampName(BK.field);
    for (let j = 0; j < 64; j++) for (let i = 0; i < 64; i++) {
      const v = g[j][i]; if (v < 0.02 || !d.terrain.burnable[j][i]) continue;
      const [r, gg, b] = bkRamp(rn, BK.field === "uncertainty" ? v / 0.5 : v); ctx.fillStyle = "rgba(" + r + "," + gg + "," + b + "," + (0.3 + 0.68 * v).toFixed(2) + ")";
      ctx.fillRect(i * cell, bkCellTop(j, cell), cell + 0.6, cell + 0.6);
    }
  }
  const [ix, iy] = bkPx(31, 31, cell);    /* ignition cell C2015 */
  ctx.strokeStyle = "#E6E8EB"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(ix, iy, cell * 1.3, 0, 6.2832); ctx.moveTo(ix - cell * 2, iy); ctx.lineTo(ix + cell * 2, iy); ctx.moveTo(ix, iy - cell * 2); ctx.lineTo(ix, iy + cell * 2); ctx.stroke();
  const plans = BK.plan === "both" ? ["greedy", "optimised"] : BK.plan === "off" ? [] : [BK.plan];
  for (const pn of plans) {
    const opt = pn === "optimised"; ctx.lineWidth = 2; ctx.strokeStyle = opt ? "#3FD0E0" : "#C9D1D9"; ctx.setLineDash(opt ? [] : [6, 4]); ctx.fillStyle = ctx.strokeStyle;
    for (const a of cp.plan[pn] || []) {
      const u = d.units.find((q) => q.unit_id === a.unit_id); if (!u) continue;
      const [ux, uy] = bkPx(u.x, u.y, cell), [tx, ty] = bkPx(a.x, a.y, cell);
      ctx.beginPath(); ctx.moveTo(ux, uy); ctx.lineTo(tx, ty); ctx.stroke(); ctx.setLineDash([]);
      ctx.beginPath(); ctx.arc(tx, ty, 4, 0, 6.2832); ctx.fill(); ctx.setLineDash(opt ? [] : [6, 4]);
    }
    ctx.setLineDash([]);
  }
  if (BK.units) for (const u of d.units) {
    const [x, y] = bkPx(u.x, u.y, cell);
    ctx.fillStyle = "#0E1116"; ctx.strokeStyle = "#E6E8EB"; ctx.lineWidth = 2; ctx.fillRect(x - 7, y - 7, 14, 14); ctx.strokeRect(x - 7, y - 7, 14, 14);
    ctx.fillStyle = "#E6E8EB"; ctx.font = "12px system-ui,sans-serif"; ctx.textBaseline = "middle"; ctx.textAlign = u.x > 50 ? "right" : "left"; ctx.fillText(u.unit_id, x + (u.x > 50 ? -11 : 11), y + (u.y < 7 ? -10 : 0));
  }
  bkHits = [];
  if (BK.packets) for (const p of bkShown(cp)) {
    const [col, kind] = BK_SRC[p.source_id] || ["#8B949E", "circle"], [x, y] = bkPx(p.x, p.y, cell), r = Math.max(2, cell * 0.21), dropped = !(p.weight > 0), hot = p.value >= 0.5;
    if (BK.pkAll && p.age_steps >= BK_STALE) { ctx.setLineDash([3, 3]); ctx.strokeStyle = "#E6E8EB"; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(x, y, r * 2.2, 0, 6.2832); ctx.stroke(); ctx.setLineDash([]); }
    ctx.globalAlpha = dropped ? 1 : 0.25 + 0.75 * p.weight; bkShape(ctx, kind, x, y, r);
    if (dropped) { ctx.setLineDash([2, 2]); ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.stroke(); ctx.setLineDash([]); }
    else { ctx.fillStyle = col; ctx.fill(); ctx.lineWidth = hot ? 1.6 : 1; ctx.strokeStyle = hot ? "#FF6A1A" : "#0E1116"; ctx.stroke(); }
    ctx.globalAlpha = 1; bkHits.push([x, y, p]);
  }
}
function bkLegend() {
  const el = document.getElementById("bk-leg"); if (!el) return;
  const f = BK.field; el.style.display = f === "none" ? "none" : "";
  if (f === "none") return;
  const name = { p_burning_now: "P(burning now)", p_affected_now: "P(affected now: burning or burnt)", uncertainty: "Uncertainty", p_new_affected_3: "P(newly affected in next 30 min)", p_new_affected_6: "P(newly affected in next 60 min)" }[f], rn = bkRampName(f);
  el.innerHTML = '<div>' + esc(name) + '</div><canvas id="bk-leg-cv" width="160" height="10"></canvas><div class="bk-ticks"><span>0</span><span>' + (f === "uncertainty" ? "0.25" : "0.5") + "</span><span>" + (f === "uncertainty" ? "0.5" : "1") + "</span></div>" +
    '<div class="muted">' + (f === "uncertainty" ? "std of affected state across particles" : "probability, 0 to 1 (cells with p < 0.02 not drawn)") + "</div>";
  const c = document.getElementById("bk-leg-cv").getContext("2d");
  for (let i = 0; i < 160; i++) { const [r, g, b] = bkRamp(rn, i / 159); c.fillStyle = "rgb(" + r + "," + g + "," + b + ")"; c.fillRect(i, 0, 1, 10); }
}
function bkSym(kind, col) {
  const p = { circle: '<circle cx="8" cy="8" r="5"/>', square: '<rect x="3" y="3" width="10" height="10"/>', diamond: '<polygon points="8,1.5 14.5,8 8,14.5 1.5,8"/>', triangle: '<polygon points="8,2 14,13 2,13"/>' }[kind];
  return '<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true" fill="' + col + '" stroke="#0E1116" stroke-width="1.5">' + p + "</svg>";
}
function bkRail() {
  const [d, cp] = bkCur(); if (!d) return;
  const w = cp.wind, cnt = {};
  for (const s of Object.keys(BK_SRC)) cnt[s] = { n: 0, ok: 0, low: 0, drop: 0, stale: 0 };
  for (const p of cp.packets) { const c = cnt[p.source_id] || (cnt[p.source_id] = { n: 0, ok: 0, low: 0, drop: 0, stale: 0 }); c.n++; if (!(p.weight > 0)) c.drop++; else if (p.weight < BK_LOW) c.low++; else c.ok++; if (p.age_steps >= BK_STALE) c.stale++; }
  const tot = Object.values(cnt).reduce((a, c) => ({ n: a.n + c.n, ok: a.ok + c.ok, low: a.low + c.low, drop: a.drop + c.drop, stale: a.stale + c.stale }), { n: 0, ok: 0, low: 0, drop: 0, stale: 0 });
  const rows = Object.entries(cnt).map(([s, c]) => "<tr><td>" + bkSym((BK_SRC[s] || ["#8B949E", "circle"])[1], (BK_SRC[s] || ["#8B949E"])[0]) + " " + esc((BK_SRC[s] || [0, 0, s])[2] || s) + '</td><td class="r">' + c.n + '</td><td class="r">' + c.ok + '</td><td class="r">' + c.low + '</td><td class="r">' + c.drop + '</td><td class="r">' + c.stale + "</td></tr>").join("");
  const mono = { circle: 1 };
  document.getElementById("bk-wind").innerHTML = '<div class="bk-wind">' + windSvg(w.from_deg) + '<div><div class="big">' + num(w.speed_ms, 1) + ' <span class="unit">m/s</span></div><div class="muted">from ' + compass(w.from_deg) + " " + num(w.from_deg, 0) + "\u00B0 (domain mean at cutoff)</div></div></div>";
  document.getElementById("bk-pk").innerHTML = '<table class="tbl mini"><thead><tr><th>Source</th><th class="r" title="packets available by cutoff">Total</th><th class="r" title="trust weight 0.3 or more">Used</th><th class="r" title="trust weight below 0.3">Distrusted</th><th class="r" title="trust weight 0, ignored by the filter">Dropped</th><th class="r" title="older than ' + BK_STALE + ' steps">Stale</th></tr></thead><tbody>' + rows +
    '<tr class="tot"><td>All sources</td><td class="r">' + tot.n + '</td><td class="r">' + tot.ok + '</td><td class="r">' + tot.low + '</td><td class="r">' + tot.drop + '</td><td class="r">' + tot.stale + "</td></tr></tbody></table>" +
    '<div class="muted">Map shows ' + (BK.pkAll ? "all packets from the last hour (age \u2264 " + BK_STALE + " steps)" : "the latest packet per cell") + ": " + bkShown(cp).length + " of " + tot.n + '. Table counts all.</div><div class="bk-key muted"><span>Opacity = trust weight</span><span><i class="ring"></i> stale (age \u2265 ' + BK_STALE + ' steps; shown in all-packets mode)</span><span><i class="hot"></i> hot reading (value \u2265 0.5)</span><span><i class="hol"></i> dropped</span></div>';
  const pl = (cp.plan[BK.plan === "greedy" ? "greedy" : "optimised"] || []);
  document.getElementById("bk-plan").innerHTML = '<div class="panel-h"><h2>Containment</h2><span class="muted">whole run</span></div>' + bkContain(d) +
    '<div class="panel-h pl"><h2>' + (BK.plan === "greedy" ? "Greedy" : "Optimised") + ' plan at step ' + cp.cutoff_step + '</h2></div>' +
    (pl.length ? '<div class="bk-pl">' + pl.map((a) => "<span>" + esc(a.unit_id) + "</span><span>" + esc(String(a.action).replace(/_/g, " ")) + "</span><span class=\"mono\">(" + a.x + "," + a.y + ")</span>").join("") + "</div>" : '<div class="muted">No actions at this checkpoint.</div>');
  const sc = document.getElementById("bk-scores");
  if (!d.scores) { sc.style.display = "none"; return; }
  sc.style.display = ""; const cuts = d.checkpoints.map((q) => q.cutoff_step), m = BK.metric;
  sc.innerHTML = '<div class="panel-h"><h2>Scores vs truth (CAL01)</h2><div class="seg sm">' + [["brier", "Brier"], ["logloss", "Log loss"], ["auc", "AUC"]].map(([k, l]) => '<button data-m="' + k + '" class="' + (m === k ? "on" : "") + '">' + l + "</button>").join("") + "</div></div>" +
    '<table class="tbl mini"><thead><tr><th>Target</th>' + cuts.map((c) => '<th class="r' + (c === cp.cutoff_step ? " cur" : "") + '">' + c + "</th>").join("") + "</tr></thead><tbody>" +
    BK_TARGETS.map(([t, l]) => "<tr><td>" + l + "</td>" + cuts.map((c) => { const v = ((d.scores[t] || {})[String(c)] || {})[m]; return '<td class="r' + (c === cp.cutoff_step ? " cur" : "") + '">' + (v == null ? "\u2013" : num(v, 3)) + "</td>"; }).join("") + "</tr>").join("") + "</tbody></table>" +
    '<div class="muted">Columns are cutoff steps. ' + (m === "auc" ? "Higher is better." : "Lower is better.") + " Leave-one-checkpoint-out; development only.</div>";
  sc.querySelectorAll("button[data-m]").forEach((b) => b.addEventListener("click", () => { BK.metric = b.dataset.m; bkRail(); }));
}
function bkContain(d) {
  const c = d.containment || {}, g = c.greedy || {}, o = c.optimised || {};
  const keys = BK_MET.filter(([k]) => k in g || k in o).concat(Object.keys({ ...g, ...o }).filter((k) => !BK_MET.some((q) => q[0] === k) && typeof (g[k] ?? o[k]) === "number").map((k) => [k, k.replace(/_/g, " "), 1, -1]));
  if (!keys.length) return '<div class="muted">No containment metrics in this file.</div>';
  return '<table class="tbl mini"><thead><tr><th></th><th class="r">Greedy</th><th class="r">Optimised</th><th class="r">Change</th></tr></thead><tbody>' + keys.map(([k, l, dg, dir]) => {
    const a = g[k], b = o[k], pct = a ? ((b - a) / a) * 100 : null, good = pct === null ? null : (pct * dir > 0);
    return "<tr><td>" + esc(l) + '</td><td class="r">' + num(a, dg) + '</td><td class="r">' + num(b, dg) + '</td><td class="r">' + (pct === null || Math.abs(pct) < 0.5 ? '<span class="delta flat">0%</span>' : '<span class="delta ' + (good ? "good" : "bad") + '">' + (pct < 0 ? "\u25BC " : "\u25B2 ") + num(Math.abs(pct), 0) + "%</span>") + "</td></tr>";
  }).join("") + "</tbody></table>";
}
function bkBar() {
  const [d, cp] = bkCur(); if (!d) return;
  const n = d.checkpoints.length, sr = document.getElementById("bk-cp");
  sr.max = n - 1; sr.value = BK.ci;
  document.getElementById("bk-ticks").innerHTML = d.checkpoints.map((q, i) => '<button class="' + (i === BK.ci ? "on" : "") + '" data-i="' + i + '">' + q.cutoff_step + "</button>").join("");
  document.getElementById("bk-ticks").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => bkSet({ ci: +b.dataset.i })));
  document.getElementById("bk-clk").textContent = "Step " + cp.cutoff_step + " \u00B7 " + clock(cp.cutoff_step * 10);
  document.getElementById("bk-fix").style.display = d.fixture ? "block" : "none";
}
function bkRender() { bkBar(); bkLegend(); bkRail(); bkDraw(); }
function bkSet(o) { Object.assign(BK, o); const q = new URLSearchParams(); q.set("id", BK.id); q.set("cp", BK.ci); history.replaceState(null, "", "#blackout?" + q); bkRender(); }
async function bkLoad(id) {
  if (!BK.data[id]) { BK.err = null; try { BK.data[id] = await api.getBlackout(id); } catch (e) { BK.err = e.message; } }
  BK.id = id; if (BK.data[id]) BK.ci = Math.min(BK.ci, BK.data[id].checkpoints.length - 1);
}
const BlackoutView = {
  async mount(root) {
    const p = parseHash().p;
    root.innerHTML = '<div class="bk"><div class="bk-main"><div class="bk-bar"><select id="bk-sc" aria-label="Blackout scenario"></select>' +
      '<div class="bk-scrub"><span class="muted">Checkpoint</span><div class="bk-sl"><input type="range" id="bk-cp" min="0" max="4" step="1" value="0" aria-label="Checkpoint"><div id="bk-ticks" class="bk-ticks2"></div></div><span class="clk" id="bk-clk"></span></div>' +
      '</div>' +
      '<div class="map-wrap bk-map"><canvas id="bk-cv"></canvas><div class="ov bk-n" aria-label="North is up"><svg viewBox="0 0 24 32" width="24" height="32" aria-hidden="true"><polygon points="12,2 19,20 12,16 5,20" fill="#E6E8EB"/></svg><b>N</b></div><div class="ov tr" id="bk-fix" style="display:none" title="No dashboard_*.json from the pipeline yet; showing synthetic data">SYNTHETIC FIXTURE</div><div class="ov tl legend" id="bk-leg"></div><div class="ov bk-tip" id="bk-tip" style="display:none"></div></div>' +
      '<div class="map-tools bk-tools"><label class="chk">Layer <select id="bk-field" aria-label="Map layer">' + BK_FIELDS.map(([k, l]) => '<option value="' + k + '">' + l + "</option>").join("") + "</select></label>" +
      '<label class="chk"><input type="checkbox" id="bk-pk-on"> Observed packets</label><label class="chk"><input type="checkbox" id="bk-pa-on"> All packets, last hour</label><label class="chk"><input type="checkbox" id="bk-un-on"> Units</label>' +
      '<label class="chk">Plan <select id="bk-plan-sel" aria-label="Containment plan"><option value="off">Off</option><option value="optimised">Optimised</option><option value="greedy">Greedy</option><option value="both">Both</option></select></label></div></div>' +
      '<div class="rail bk-rail"><section class="panel"><div class="panel-h"><h2>Domain wind</h2></div><div id="bk-wind"></div></section>' +
      '<section class="panel"><div class="panel-h"><h2>Packets by source</h2><span class="muted">available by cutoff</span></div><div id="bk-pk"></div></section>' +
      '<section class="panel" id="bk-scores"></section><section class="panel" id="bk-plan"></section></div></div>';
    const sc = document.getElementById("bk-sc");
    try { const r = await api.listBlackout(); BK.ids = (r.scenarios || []).map((s) => s.scenario_id); } catch (e) { BK.ids = []; BK.err = e.message; }
    if (!BK.ids.length) { root.innerHTML = '<div class="panel pad muted">No Blackout dashboards found (outputs/blackout/dashboard_*.json). ' + esc(BK.err || "") + "</div>"; return; }
    sc.innerHTML = BK.ids.map((i) => '<option value="' + i + '">' + i + "</option>").join("");
    const want = p.get("id") && BK.ids.includes(p.get("id")) ? p.get("id") : BK.id && BK.ids.includes(BK.id) ? BK.id : BK.ids.includes("BLIND01") ? "BLIND01" : BK.ids[0];
    if (p.get("cp") !== null && p.get("cp") !== "") BK.ci = +p.get("cp");
    if (p.get("layer")) BK.field = p.get("layer"); if (p.get("packets") !== null) BK.packets = p.get("packets") !== "0"; if (p.get("pall") !== null) BK.pkAll = p.get("pall") === "1"; if (p.get("units") !== null) BK.units = p.get("units") !== "0"; if (p.get("plan")) BK.plan = p.get("plan");
    await bkLoad(want);
    if (!BK.data[BK.id]) { root.innerHTML = '<div class="panel pad muted">Could not load dashboard ' + esc(BK.id || "") + ": " + esc(BK.err || "") + "</div>"; return; }
    sc.value = BK.id; document.getElementById("bk-field").value = BK.field; document.getElementById("bk-plan-sel").value = BK.plan;
    document.getElementById("bk-pk-on").checked = BK.packets; document.getElementById("bk-un-on").checked = BK.units; document.getElementById("bk-pa-on").checked = BK.pkAll;
    sc.addEventListener("change", async () => { await bkLoad(sc.value); bkSet({}); });
    document.getElementById("bk-cp").addEventListener("input", (e) => bkSet({ ci: +e.target.value }));
    document.getElementById("bk-field").addEventListener("change", (e) => bkSet({ field: e.target.value }));
    document.getElementById("bk-plan-sel").addEventListener("change", (e) => bkSet({ plan: e.target.value }));
    document.getElementById("bk-pk-on").addEventListener("change", (e) => bkSet({ packets: e.target.checked }));
    document.getElementById("bk-pa-on").addEventListener("change", (e) => bkSet({ pkAll: e.target.checked }));
    document.getElementById("bk-un-on").addEventListener("change", (e) => bkSet({ units: e.target.checked }));
    const cv = document.getElementById("bk-cv"), tip = document.getElementById("bk-tip");
    cv.addEventListener("mousemove", (e) => {
      const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
      let best = null, bd = 12; for (const h of bkHits) { const dd = Math.hypot(h[0] - mx, h[1] - my); if (dd < bd) { bd = dd; best = h; } }
      if (!best) {
        const [d, cp] = bkCur(), cs = r.width / 64, cx = Math.floor(mx / cs), cy = 63 - Math.floor(my / cs);
        if (!d || cx < 0 || cx > 63 || cy < 0 || cy > 63) { tip.style.display = "none"; return; }
        tip.style.display = ""; tip.style.left = Math.min(mx + 12, r.width - 190) + "px"; tip.style.top = Math.min(my + 12, r.height - 90) + "px";
        tip.innerHTML = "cell (" + cx + "," + cy + ")" + (d.terrain.burnable[cy][cx] ? "" : " \u00B7 rock") + (BK.field === "none" ? "" : "<br>" + num(cp[BK.field][cy][cx], 3)); return;
      }
      const q = best[2]; tip.style.display = ""; tip.style.left = Math.min(mx + 12, r.width - 190) + "px"; tip.style.top = Math.min(my + 12, r.height - 90) + "px";
      tip.innerHTML = "<b>" + esc(q.source_id) + "</b> at (" + q.x + "," + q.y + ")<br>value " + num(q.value, 2) + " \u00B7 age " + q.age_steps + " steps<br>trust " + num(q.weight, 2) + (q.weight > 0 ? "" : " (dropped)");
    });
    cv.addEventListener("mouseleave", () => { tip.style.display = "none"; });
    bkSet({});
  },
  update() { bkDraw(); },
};
