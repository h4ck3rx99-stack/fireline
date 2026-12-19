import { countStates, escapeHtml, fmtMinutes, fmtNum, getWeatherForFrame, windCompassSvg } from "../format.js";
import { renderGridCanvas } from "../gridRenderer.js";

function deltaText(optVal, baseVal, unit, lowerBetter = true) {
  if (optVal === undefined || baseVal === undefined || baseVal === 0) return "";
  const diff = optVal - baseVal;
  const pct = (diff / Math.abs(baseVal)) * 100;
  const better = lowerBetter ? diff < 0 : diff > 0;
  const sign = diff > 0 ? "+" : "";
  const cls = Math.abs(diff) < 0.05 ? "neutral" : better ? "" : "worse";
  return `<div class="metric-delta ${cls}">${sign}${diff.toFixed(1)} ${unit} (${sign}${pct.toFixed(0)}%)</div>`;
}

function metricCardsHtml(metrics, compareMetrics, isOpt) {
  const m = metrics || {};
  const c = compareMetrics || {};
  return `
    <div class="sbs-metrics">
      <div class="kpi-card">
        <div class="kpi-label">Burned Area</div>
        <div class="kpi-value ${isOpt ? "suppress" : "fire"}">${fmtNum(m.burned_area_ha, 1)}<span class="kpi-unit">ha</span></div>
        ${isOpt ? deltaText(m.burned_area_ha, c.burned_area_ha, "ha", true) : ""}
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Containment</div>
        <div class="kpi-value">${Math.round(m.containment_time_min ?? 0)}<span class="kpi-unit">min</span></div>
        ${isOpt ? deltaText(m.containment_time_min, c.containment_time_min, "min", true) : ""}
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Resources</div>
        <div class="kpi-value">${fmtNum(m.resources_used, 1)}</div>
        ${isOpt ? deltaText(m.resources_used, c.resources_used, "pts", true) : ""}
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Travel</div>
        <div class="kpi-value">${fmtNum(m.total_travel_km, 2)}<span class="kpi-unit">km</span></div>
        ${isOpt ? deltaText(m.total_travel_km, c.total_travel_km, "km", true) : ""}
      </div>
    </div>
  `;
}

export function renderSideBySideScreen(root, state, actions) {
  const base = state.sbsBaseline;
  const opt = state.sbsOptimised;
  const maxIdx = Math.max(0, Math.min(base?.frames?.length || 1, opt?.frames?.length || 1) - 1);
  const idx = Math.min(state.sbsFrameIdx, maxIdx);
  const weather = getWeatherForFrame(opt || base, idx);
  const shiftStep = (opt || base)?.meta?.wind_shift_step;
  const shifted = typeof shiftStep === "number" && idx >= shiftStep;
  const baseCounts = countStates(base?.frames?.[idx]?.state);
  const optCounts = countStates(opt?.frames?.[idx]?.state);

  root.innerHTML = `
    <div class="screen-header">
      <div>
        <h1 class="screen-title">Side-by-Side Comparison</h1>
        <p class="screen-subtitle">
          Synced playback · Baseline (Greedy) vs Optimised · Identical seed &amp; initial conditions
        </p>
      </div>
      <div class="toolbar">
        <label class="toggle"><input type="checkbox" id="sbs-risk" ${state.sbsShowRisk ? "checked" : ""}/> Risk</label>
        <label class="toggle"><input type="checkbox" id="sbs-trails" ${state.sbsShowTrails ? "checked" : ""}/> Trails</label>
        <span style="color:var(--text-secondary);font-size:12px;">Seed</span>
        <input id="sbs-seed" type="number" min="0" max="9999" value="${state.sbsSeed}" style="width:76px;"/>
        <button class="btn btn-primary" id="btn-sbs-run" ${state.sbsLoading ? "disabled" : ""}>
          ${state.sbsLoading ? "Simulating..." : "Run Matched Pair"}
        </button>
      </div>
    </div>

    ${(!base || !opt) ? `
      <div class="panel empty-state">
        <p>Click <strong>Run Matched Pair</strong> to generate baseline vs optimised runs from the same seed.</p>
      </div>
    ` : `
      <div class="sbs-grid">
        <div class="panel">
          <div class="panel-header">
            <div>
              <h2 class="panel-title">Baseline — Greedy Nearest Fire</h2>
              <div id="sbs-sub-base" style="font-size:12px;color:var(--text-muted);font-family:var(--font-mono);margin-top:2px;">
                ${escapeHtml(base.meta?.run_id || "")} · active ${baseCounts.burning} ha · burnt ${baseCounts.burning + baseCounts.burnt} ha
              </div>
            </div>
            <span class="badge">Seed ${base.meta?.seed ?? 0}</span>
          </div>
          <div class="sbs-canvas-wrap">
            <canvas id="sbs-canvas-base"></canvas>
          </div>
          ${metricCardsHtml(base.metrics, opt.metrics, false)}
        </div>

        <div class="panel" style="border-color:rgba(99,183,204,0.38);">
          <div class="panel-header">
            <div>
              <h2 class="panel-title" style="color:#8fd3e6;">Optimised — Coordinated Containment</h2>
              <div id="sbs-sub-opt" style="font-size:12px;color:var(--text-muted);font-family:var(--font-mono);margin-top:2px;">
                ${escapeHtml(opt.meta?.run_id || "")} · active ${optCounts.burning} ha · burnt ${optCounts.burning + optCounts.burnt} ha
              </div>
            </div>
            <span class="badge badge-suppress">Seed ${opt.meta?.seed ?? 0}</span>
          </div>
          <div class="sbs-canvas-wrap">
            <canvas id="sbs-canvas-opt"></canvas>
          </div>
          ${metricCardsHtml(opt.metrics, base.metrics, true)}
        </div>
      </div>

      <div class="panel" style="margin-top:16px;">
        <div class="playback-row">
          <button class="btn btn-sm" id="sbs-prev">◀ Prev</button>
          <button class="btn btn-primary btn-sm" id="sbs-play" style="min-width:86px;">${state.sbsPlaying ? "Pause" : "Play"}</button>
          <button class="btn btn-sm" id="sbs-next">Next ▶</button>
          <button class="btn btn-sm" id="sbs-reset">Reset</button>

          <div class="scrubber-wrap">
            <input id="sbs-scrubber" type="range" min="0" max="${maxIdx}" value="${idx}"/>
            ${typeof shiftStep === "number" && maxIdx > 0
              ? `<div class="shift-marker" style="left:${((shiftStep / maxIdx) * 100).toFixed(2)}%"></div>`
              : ""}
          </div>

          <select id="sbs-speed" aria-label="Speed">
            ${[0.5, 1, 2, 4, 8].map((sp) => `<option value="${sp}" ${Number(state.sbsSpeed) === sp ? "selected" : ""}>${sp}×</option>`).join("")}
          </select>

          <div class="wind-compass" id="sbs-wind-hud" style="padding-left:6px;">
            ${windCompassSvg(weather.wind_dir_deg, weather.wind_speed_ms, shifted)}
            <span class="time-readout" style="min-width:94px;">${fmtMinutes(opt.frames?.[idx]?.t ?? idx * 10)}</span>
          </div>
        </div>
      </div>
    `}
  `;

  root.querySelector("#sbs-risk")?.addEventListener("change", (e) => actions.setSbsFlag("sbsShowRisk", e.target.checked));
  root.querySelector("#sbs-trails")?.addEventListener("change", (e) => actions.setSbsFlag("sbsShowTrails", e.target.checked));
  root.querySelector("#sbs-seed")?.addEventListener("change", (e) => actions.setSbsSeed(Number(e.target.value) || 0));
  root.querySelector("#btn-sbs-run")?.addEventListener("click", () => actions.runSbsPair());

  if (!base || !opt) return;

  const baseCanvas = root.querySelector("#sbs-canvas-base");
  const optCanvas = root.querySelector("#sbs-canvas-opt");
  const pulse = performance.now() / 1000;
  renderGridCanvas(baseCanvas, {
    replay: base, frameIdx: idx, showRisk: state.sbsShowRisk, showTrails: state.sbsShowTrails, pulsePhase: pulse,
  });
  renderGridCanvas(optCanvas, {
    replay: opt, frameIdx: idx, showRisk: state.sbsShowRisk, showTrails: state.sbsShowTrails, pulsePhase: pulse,
  });

  root.querySelector("#sbs-play")?.addEventListener("click", () => actions.toggleSbsPlay());
  root.querySelector("#sbs-prev")?.addEventListener("click", () => actions.stepSbsFrame(-1));
  root.querySelector("#sbs-next")?.addEventListener("click", () => actions.stepSbsFrame(1));
  root.querySelector("#sbs-reset")?.addEventListener("click", () => actions.setSbsFrame(0));
  root.querySelector("#sbs-scrubber")?.addEventListener("input", (e) => actions.setSbsFrame(Number(e.target.value)));
  root.querySelector("#sbs-speed")?.addEventListener("change", (e) => actions.setSbsSpeed(Number(e.target.value)));
}

export function syncSideBySideDom(root, state) {
  const base = state.sbsBaseline;
  const opt = state.sbsOptimised;
  if (!root || !base || !opt) return;
  const maxIdx = Math.max(0, Math.min(base.frames.length, opt.frames.length) - 1);
  const idx = Math.min(state.sbsFrameIdx, maxIdx);
  const pulse = performance.now() / 1000;
  renderGridCanvas(root.querySelector("#sbs-canvas-base"), {
    replay: base, frameIdx: idx, showRisk: state.sbsShowRisk, showTrails: state.sbsShowTrails, pulsePhase: pulse,
  });
  renderGridCanvas(root.querySelector("#sbs-canvas-opt"), {
    replay: opt, frameIdx: idx, showRisk: state.sbsShowRisk, showTrails: state.sbsShowTrails, pulsePhase: pulse,
  });

  const baseCounts = countStates(base.frames[idx]?.state);
  const optCounts = countStates(opt.frames[idx]?.state);
  const sb = root.querySelector("#sbs-sub-base");
  if (sb) sb.textContent = `${base.meta?.run_id || ""} · active ${baseCounts.burning} ha · burnt ${baseCounts.burning + baseCounts.burnt} ha`;
  const so = root.querySelector("#sbs-sub-opt");
  if (so) so.textContent = `${opt.meta?.run_id || ""} · active ${optCounts.burning} ha · burnt ${optCounts.burning + optCounts.burnt} ha`;

  const scrubber = root.querySelector("#sbs-scrubber");
  if (scrubber && Number(scrubber.value) !== idx) scrubber.value = String(idx);
  const playBtn = root.querySelector("#sbs-play");
  if (playBtn) playBtn.textContent = state.sbsPlaying ? "Pause" : "Play";

  const weather = getWeatherForFrame(opt, idx);
  const shiftStep = opt.meta?.wind_shift_step;
  const shifted = typeof shiftStep === "number" && idx >= shiftStep;
  const windHud = root.querySelector("#sbs-wind-hud");
  if (windHud) {
    windHud.innerHTML = `
      ${windCompassSvg(weather.wind_dir_deg, weather.wind_speed_ms, shifted)}
      <span class="time-readout" style="min-width:94px;">${fmtMinutes(opt.frames[idx]?.t ?? idx * 10)}</span>
    `;
  }
}
