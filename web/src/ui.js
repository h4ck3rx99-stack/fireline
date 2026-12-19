/* Shared state + helpers for the console. */
const S = {
  tab: "live", online: false, runs: [], replays: {}, runId: null, fi: 0, playing: false, speed: 2,
  showRisk: false, weather: "steady", results: null, cleaning: null, adaption: null,
  sitrep: null, sitrepAt: null, sitrepBusy: false, thread: [], asking: false,
};

const SCEN = { no_intervention: "No intervention", baseline_greedy: "Greedy baseline", optimised: "Optimised" };
const UNIT_NAME = { ground_crew: "Ground crew", engine: "Engine", dozer: "Dozer", air_tanker: "Air tanker" };
const CARD_KEYS = [
  ["burned_area_ha", "Burned area (ha)", 0],
  ["containment_time_min", "Containment (min)", 0],
  ["resources_used", "Resources used", 0],
  ["total_travel_km", "Travel (km)", 1],
];

function esc(s) {
  return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
function num(v, d = 0) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "\u2014";
  return Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
}
function clock(min) {
  const m = Math.max(0, Math.round(min || 0));
  return "T+" + String(Math.floor(m / 60)).padStart(2, "0") + ":" + String(m % 60).padStart(2, "0");
}
function compass(deg) {
  return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][Math.round(((deg % 360) + 360) % 360 / 45) % 8];
}

function runEntry(scenario, weather) {
  const id = "real__" + scenario + (weather === "wind_shift" ? "_wind_shift" : "");
  return S.runs.find((r) => r.run_id === id)
    || S.runs.find((r) => r.scenario === scenario && (r.weather_mode || "steady") === weather && r.folder === "real")
    || S.runs.find((r) => r.scenario === scenario && (r.weather_mode || "steady") === weather);
}
async function ensureReplay(id) {
  if (!id) return null;
  if (!S.replays[id]) S.replays[id] = await api.getReplay(id);
  return S.replays[id];
}
function activeReplay() { return S.replays[S.runId] || null; }
function runWeather(id) {
  const r = S.runs.find((q) => q.run_id === id);
  return (r && r.weather_mode) || "steady";
}

/* Wind (from-direction deg, speed m/s) at a frame: latest replan at or before it. */
function windAt(replay, fi, weather) {
  const pick = (rp) => {
    const list = (rp && rp.meta && rp.meta.replans) || [];
    let w = null;
    for (const p of list) if (p.t <= fi && p.wind) w = p.wind;
    return w || (list[0] && list[0].wind) || null;
  };
  let w = pick(replay);
  if (!w) {
    for (const id of Object.keys(S.replays)) {
      if (runWeather(id) === weather) { w = pick(S.replays[id]); if (w) break; }
    }
  }
  return w ? { dir: w[0], speed: w[1] } : null;
}

function fireCounts(frame) {
  let burning = 0, burnt = 0, supp = 0;
  for (const row of frame.state) for (const v of row) { if (v === 1) burning++; else if (v === 2) burnt++; else if (v === 3) supp++; }
  return { burning, burnt, supp };
}

function deltaHtml(val, base, isBase, lab) {
  lab = lab || "greedy";
  if (isBase) return '<span class="delta flat">' + lab + ' baseline</span>';
  if (base === null || base === undefined || !base) return '<span class="delta flat">vs ' + lab + ': n/a</span>';
  const pct = ((val - base) / base) * 100;
  if (Math.abs(pct) < 0.5) return '<span class="delta flat">vs ' + lab + ': 0%</span>';
  return '<span class="delta ' + (pct < 0 ? "good" : "bad") + '">' + (pct < 0 ? "\u25BC " : "\u25B2 ") + num(Math.abs(pct), 0) + "% vs " + lab + "</span>";
}
function metricCards(m, base, isBase, lab) {
  return CARD_KEYS.map(([k, label, d]) =>
    '<div class="card"><div class="lbl">' + label + '</div><div class="big">' + num(m && m[k], d) + "</div>" +
    deltaHtml(m && m[k], base && base[k], isBase, lab) + "</div>").join("");
}

function windSvg(dir) {
  const to = (dir + 180) % 360;
  return '<svg viewBox="0 0 32 32" width="32" height="32" aria-hidden="true"><g transform="rotate(' + to + ' 16 16)">' +
    '<line x1="16" y1="26" x2="16" y2="8" stroke="#E6E8EB" stroke-width="2.5" stroke-linecap="round"/>' +
    '<polygon points="16,3 10.5,12 21.5,12" fill="#E6E8EB"/></g></svg>';
}
