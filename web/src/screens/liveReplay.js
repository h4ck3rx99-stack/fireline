import { renderBurnedSparklineSvg } from "../charts.js";
import {
  FUEL_LABELS,
  SCENARIO_LABELS,
  STATE_LABELS,
  UNIT_LABELS,
  countStates,
  degToCompass,
  escapeHtml,
  fmtMinutes,
  fmtNum,
  getLatestRisk,
  getWeatherForFrame,
  windCompassSvg,
} from "../format.js";
import { canvasEventToCell, renderGridCanvas } from "../gridRenderer.js";

function renderLegend() {
  return `
    <div class="legend-grid">
      <div class="legend-item"><span class="swatch" style="background:#f97316"></span>Burning</div>
      <div class="legend-item"><span class="swatch" style="background:#181e26"></span>Burnt ash</div>
      <div class="legend-item"><span class="swatch" style="background:#4ea8c4"></span>Firebreak / Suppressed</div>
      <div class="legend-item"><span class="swatch" style="background:#1b2c3b"></span>Water / Non-burnable</div>
      <div class="legend-item"><span class="swatch" style="background:#e8eef5;border-radius:50%"></span>Ground Crew</div>
      <div class="legend-item"><span class="swatch" style="background:#8fd3e6"></span>Engine</div>
      <div class="legend-item"><span class="swatch" style="background:#d4a759;transform:rotate(45deg) scale(0.8)"></span>Dozer</div>
      <div class="legend-item"><span class="swatch" style="background:#8fd3e6;clip-path:polygon(50% 0%,100% 100%,0% 100%)"></span>Air Tanker</div>
    </div>
  `;
}

function renderInspector(replay, frameIdx, hovered) {
  if (!hovered || !replay?.grid_static) {
    return `<div style="color:var(--text-muted);font-size:12px;">Hover any cell on the 64×64 grid to inspect terrain, fuel, risk, and state. Click in Ignite mode to add an ignition point.</div>`;
  }
  const { x, y } = hovered;
  const gs = replay.grid_static;
  const state = replay.frames?.[frameIdx]?.state?.[y]?.[x] ?? 0;
  const riskGrid = getLatestRisk(replay, frameIdx);
  const risk = riskGrid?.[y]?.[x];
  const fc = gs.fuel_class?.[y]?.[x] ?? 0;
  const unitHere = (replay.frames?.[frameIdx]?.units || []).find((u) => u.x === x && u.y === y);

  return `
    <div class="inspector-grid">
      <div class="inspector-kv"><span class="inspector-k">Cell (x, y)</span><span class="inspector-v">${x}, ${y}</span></div>
      <div class="inspector-kv"><span class="inspector-k">State</span><span class="inspector-v">${escapeHtml(STATE_LABELS[state] ?? state)}</span></div>
      <div class="inspector-kv"><span class="inspector-k">Elevation</span><span class="inspector-v">${fmtNum(gs.elevation_m?.[y]?.[x], 1)} m</span></div>
      <div class="inspector-kv"><span class="inspector-k">Slope</span><span class="inspector-v">${fmtNum(gs.slope_deg?.[y]?.[x], 1)}°</span></div>
      <div class="inspector-kv"><span class="inspector-k">Fuel Class</span><span class="inspector-v">${escapeHtml(FUEL_LABELS[fc] ?? fc)}</span></div>
      <div class="inspector-kv"><span class="inspector-k">Fuel Density</span><span class="inspector-v">${fmtNum(gs.fuel_density?.[y]?.[x], 2)}</span></div>
      <div class="inspector-kv"><span class="inspector-k">Risk</span><span class="inspector-v">${risk !== undefined ? fmtNum(risk, 2) : "—"}</span></div>
      <div class="inspector-kv"><span class="inspector-k">Unit</span><span class="inspector-v">${unitHere ? escapeHtml(unitHere.id) : "—"}</span></div>
    </div>
  `;
}

export function renderLiveReplayScreen(root, state, actions) {
  const replay = state.replay;
  const frames = replay?.frames || [];
  const maxIdx = Math.max(0, frames.length - 1);
  const idx = Math.min(state.frameIdx, maxIdx);
  const frame = frames[idx];
  const counts = countStates(frame?.state);
  const burnedHa = counts.burning + counts.burnt;
  const weather = getWeatherForFrame(replay, idx);
  const shiftStep = replay?.meta?.wind_shift_step;
  const shifted = typeof shiftStep === "number" && idx >= shiftStep;
  const scenarioLabel = SCENARIO_LABELS[replay?.meta?.scenario] || replay?.meta?.scenario || "—";

  const runOptions = state.runs.map((r) => {
    const label = `${r.run_id} · ${SCENARIO_LABELS[r.scenario] || r.scenario} (seed ${r.seed})`;
    return `<option value="${escapeHtml(r.run_id)}" ${r.run_id === state.activeRunId ? "selected" : ""}>${escapeHtml(label)}</option>`;
  }).join("");

  root.innerHTML = `
    <div class="screen-header">
      <div>
        <h1 class="screen-title">Live Fire Replay</h1>
        <p class="screen-subtitle">
          64×64 grid (100 m/cell, 10 min/step) · Hillshade topography · ${escapeHtml(scenarioLabel)}
          ${replay?.meta?.fake ? `<span class="badge badge-warn" style="margin-left:8px;">Preview Sim</span>` : ""}
        </p>
      </div>
      <div class="toolbar">
        <select id="live-run-select" aria-label="Select run">
          ${runOptions || `<option value="">No runs found</option>`}
        </select>
        <button class="btn ${state.clickIgniteMode ? "btn-primary" : ""}" id="btn-ignite-mode" title="Click a cell on the grid to add an ignition point">
          ${state.clickIgniteMode ? "Click Grid to Ignite" : "Add Ignition"}
        </button>
      </div>
    </div>

    ${!replay ? `
      <div class="panel empty-state">
        <p>No replay loaded yet. Run <code>python -m fireline.testworld</code> or trigger a simulation from <strong>Controls</strong>.</p>
      </div>
    ` : `
      <div class="live-layout">
        <div class="panel">
          <div class="panel-header" style="margin-bottom:10px;flex-wrap:wrap;">
            <div style="display:flex;gap:14px;flex-wrap:wrap;align-items:center;">
              <label class="toggle"><input type="checkbox" id="chk-risk" ${state.showRisk ? "checked" : ""}/> Risk Heatmap</label>
              <label class="toggle"><input type="checkbox" id="chk-trails" ${state.showTrails ? "checked" : ""}/> Unit Trails</label>
              <label class="toggle"><input type="checkbox" id="chk-fuel" ${state.showFuelTint ? "checked" : ""}/> Fuel Tint</label>
              <label class="toggle"><input type="checkbox" id="chk-grid" ${state.showGridlines ? "checked" : ""}/> Gridlines</label>
            </div>
            <span class="badge">${escapeHtml(replay.meta?.run_id || "")}</span>
          </div>

          <div class="canvas-stage">
            <canvas id="live-canvas"></canvas>
            <div class="canvas-hud">
              <div class="hud-chip wind-compass ${shifted ? "shift-active" : ""}" id="live-wind-hud">
                ${windCompassSvg(weather.wind_dir_deg, weather.wind_speed_ms, shifted)}
                <div>
                  <div><strong>${fmtNum(weather.wind_speed_ms, 1)} m/s</strong> · from ${Math.round(weather.wind_dir_deg)}° (${degToCompass(weather.wind_dir_deg)})</div>
                  <div style="font-size:11px;color:${shifted ? "#fb923c" : "#9fb0c3"}">
                    ${shifted ? "WIND SHIFT ACTIVE · " : ""}${fmtNum(weather.temp_c, 0)}°C · RH ${fmtNum(weather.rh_pct, 0)}%
                  </div>
                </div>
              </div>
              <div class="hud-chip" id="live-step-hud">
                t = <strong>${frame ? fmtMinutes(frame.t) : "0h 00m"}</strong> · step ${idx}/${maxIdx}
              </div>
            </div>
          </div>

          <div class="playback-bar">
            <div class="playback-row">
              <button class="btn btn-sm" id="btn-step-back" aria-label="Step back">◀ Prev</button>
              <button class="btn btn-primary btn-sm" id="btn-play" style="min-width:86px;">${state.playing ? "Pause" : "Play"}</button>
              <button class="btn btn-sm" id="btn-step-fwd" aria-label="Step forward">Next ▶</button>
              <button class="btn btn-sm" id="btn-reset" aria-label="Reset">Reset</button>

              <div class="scrubber-wrap">
                <input id="live-scrubber" type="range" min="0" max="${maxIdx}" value="${idx}" />
                ${typeof shiftStep === "number" && maxIdx > 0
                  ? `<div class="shift-marker" style="left:${((shiftStep / maxIdx) * 100).toFixed(2)}%" title="Wind shift at step ${shiftStep}"></div>`
                  : ""}
              </div>

              <select id="live-speed" aria-label="Playback speed">
                ${[0.5, 1, 2, 4, 8].map((sp) => `<option value="${sp}" ${Number(state.speed) === sp ? "selected" : ""}>${sp}×</option>`).join("")}
              </select>
              <span class="time-readout" id="live-time-readout">${frame ? fmtMinutes(frame.t) : "0h 00m"}</span>
            </div>
            <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--text-muted);">
              <span>Space: Play/Pause · ←/→: Step</span>
              ${typeof shiftStep === "number" ? `<span style="color:var(--fire-bright);">Orange tick marks mid-run wind shift (step ${shiftStep}, ${fmtMinutes(shiftStep * (replay.meta?.dt_min ?? 10))})</span>` : ""}
            </div>
          </div>
        </div>

        <div class="side-stack">
          <div class="panel">
            <div class="panel-header">
              <h2 class="panel-title">Live Telemetry</h2>
              <span class="badge ${counts.burning > 0 ? "badge-fire" : "badge-ok"}" id="live-status-badge">${counts.burning > 0 ? "Active Fire" : "Contained"}</span>
            </div>
            <div class="kpi-grid">
              <div class="kpi-card">
                <div class="kpi-label">Active Burning</div>
                <div class="kpi-value fire" id="live-kpi-burning">${counts.burning}<span class="kpi-unit">ha</span></div>
              </div>
              <div class="kpi-card">
                <div class="kpi-label">Cumulative Burned</div>
                <div class="kpi-value" id="live-kpi-burned">${burnedHa}<span class="kpi-unit">ha</span></div>
              </div>
              <div class="kpi-card">
                <div class="kpi-label">Firebreak / Supp.</div>
                <div class="kpi-value suppress" id="live-kpi-supp">${counts.suppressed}<span class="kpi-unit">cells</span></div>
              </div>
              <div class="kpi-card">
                <div class="kpi-label">Final Containment</div>
                <div class="kpi-value">${Math.round(replay.metrics?.containment_time_min ?? 0)}<span class="kpi-unit">min</span></div>
              </div>
            </div>
            <div class="sparkline-box" style="margin-top:10px;">
              <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--text-muted);margin-bottom:4px;">
                <span>BURNED AREA TRAJECTORY</span>
                <span>FINAL ${fmtNum(replay.metrics?.burned_area_ha, 1)} ha</span>
              </div>
              <div id="live-sparkline">${renderBurnedSparklineSvg(replay, idx)}</div>
            </div>
          </div>

          <div class="panel">
            <div class="panel-header">
              <h2 class="panel-title" id="live-units-title">Active Units (${frame?.units?.length || 0})</h2>
              <span class="badge">${fmtNum(replay.metrics?.total_travel_km, 1)} km</span>
            </div>
            <div class="unit-list" id="live-unit-list">
              ${(frame?.units || []).length === 0
                ? `<div style="color:var(--text-muted);font-size:12px;">No units deployed in this scenario.</div>`
                : (frame.units).map((u) => `
                  <div class="unit-row">
                    <div class="unit-name">
                      <span>${escapeHtml(u.id)}</span>
                      <span style="color:var(--text-muted);font-family:var(--font-sans);font-size:11px;">${escapeHtml(UNIT_LABELS[u.type] || u.type)}</span>
                    </div>
                    <span class="unit-coords">(${u.x},${u.y})</span>
                    <span class="badge ${u.action === "direct_attack" ? "badge-fire" : u.action === "firebreak" || u.action === "wet_line" ? "badge-suppress" : ""}">${escapeHtml(u.action)}</span>
                  </div>
                `).join("")}
            </div>
          </div>

          <div class="panel">
            <div class="panel-header"><h2 class="panel-title">Cell Inspector</h2></div>
            <div id="live-inspector">${renderInspector(replay, idx, state.hoveredCell)}</div>
          </div>

          <div class="panel">
            <div class="panel-header"><h2 class="panel-title">Legend</h2></div>
            ${renderLegend()}
          </div>
        </div>
      </div>
    `}
  `;

  // Wire events
  root.querySelector("#live-run-select")?.addEventListener("change", (e) => {
    actions.loadRun(e.target.value);
  });
  root.querySelector("#btn-ignite-mode")?.addEventListener("click", () => {
    actions.toggleIgniteMode();
  });

  if (!replay) return;

  const canvas = root.querySelector("#live-canvas");
  const draw = () => {
    renderGridCanvas(canvas, {
      replay,
      frameIdx: state.frameIdx,
      showRisk: state.showRisk,
      showTrails: state.showTrails,
      showFuelTint: state.showFuelTint,
      showGridlines: state.showGridlines,
      hoveredCell: state.hoveredCell,
      ignitions: state.clickIgniteMode ? state.controls.ignitions : null,
      pulsePhase: performance.now() / 1000,
    });
  };
  draw();

  canvas.addEventListener("mousemove", (ev) => {
    const cell = canvasEventToCell(canvas, ev, replay.grid_static?.n || 64);
    if (!cell) return;
    if (!state.hoveredCell || state.hoveredCell.x !== cell.x || state.hoveredCell.y !== cell.y) {
      state.hoveredCell = cell;
      const insp = root.querySelector("#live-inspector");
      if (insp) insp.innerHTML = renderInspector(replay, state.frameIdx, cell);
      draw();
    }
  });
  canvas.addEventListener("mouseleave", () => {
    state.hoveredCell = null;
    const insp = root.querySelector("#live-inspector");
    if (insp) insp.innerHTML = renderInspector(replay, state.frameIdx, null);
    draw();
  });
  canvas.addEventListener("click", (ev) => {
    if (!state.clickIgniteMode) return;
    const cell = canvasEventToCell(canvas, ev, replay.grid_static?.n || 64);
    if (cell) actions.addIgnitionAndJump(cell.x, cell.y);
  });

  root.querySelector("#chk-risk")?.addEventListener("change", (e) => actions.setFlag("showRisk", e.target.checked));
  root.querySelector("#chk-trails")?.addEventListener("change", (e) => actions.setFlag("showTrails", e.target.checked));
  root.querySelector("#chk-fuel")?.addEventListener("change", (e) => actions.setFlag("showFuelTint", e.target.checked));
  root.querySelector("#chk-grid")?.addEventListener("change", (e) => actions.setFlag("showGridlines", e.target.checked));

  root.querySelector("#btn-play")?.addEventListener("click", () => actions.togglePlay());
  root.querySelector("#btn-step-back")?.addEventListener("click", () => actions.stepFrame(-1));
  root.querySelector("#btn-step-fwd")?.addEventListener("click", () => actions.stepFrame(1));
  root.querySelector("#btn-reset")?.addEventListener("click", () => actions.setFrame(0));
  root.querySelector("#live-scrubber")?.addEventListener("input", (e) => actions.setFrame(Number(e.target.value)));
  root.querySelector("#live-speed")?.addEventListener("change", (e) => actions.setSpeed(Number(e.target.value)));
}

export function updateLiveCanvasOnly(root, state) {
  const canvas = root.querySelector("#live-canvas");
  if (!canvas || !state.replay) return;
  renderGridCanvas(canvas, {
    replay: state.replay,
    frameIdx: state.frameIdx,
    showRisk: state.showRisk,
    showTrails: state.showTrails,
    showFuelTint: state.showFuelTint,
    showGridlines: state.showGridlines,
    hoveredCell: state.hoveredCell,
    ignitions: state.clickIgniteMode ? state.controls.ignitions : null,
    pulsePhase: performance.now() / 1000,
  });
}

export function syncLiveReplayDom(root, state) {
  const replay = state.replay;
  if (!root || !replay) return;
  const frames = replay.frames || [];
  const maxIdx = Math.max(0, frames.length - 1);
  const idx = Math.min(state.frameIdx, maxIdx);
  const frame = frames[idx];
  const counts = countStates(frame?.state);
  const weather = getWeatherForFrame(replay, idx);
  const shiftStep = replay?.meta?.wind_shift_step;
  const shifted = typeof shiftStep === "number" && idx >= shiftStep;

  updateLiveCanvasOnly(root, state);

  const scrubber = root.querySelector("#live-scrubber");
  if (scrubber && Number(scrubber.value) !== idx) scrubber.value = String(idx);

  const playBtn = root.querySelector("#btn-play");
  if (playBtn) playBtn.textContent = state.playing ? "Pause" : "Play";

  const timeEl = root.querySelector("#live-time-readout");
  if (timeEl) timeEl.textContent = frame ? fmtMinutes(frame.t) : "0h 00m";

  const stepHud = root.querySelector("#live-step-hud");
  if (stepHud) stepHud.innerHTML = `t = <strong>${frame ? fmtMinutes(frame.t) : "0h 00m"}</strong> · step ${idx}/${maxIdx}`;

  const windHud = root.querySelector("#live-wind-hud");
  if (windHud) {
    windHud.className = `hud-chip wind-compass ${shifted ? "shift-active" : ""}`;
    windHud.innerHTML = `
      ${windCompassSvg(weather.wind_dir_deg, weather.wind_speed_ms, shifted)}
      <div>
        <div><strong>${fmtNum(weather.wind_speed_ms, 1)} m/s</strong> · from ${Math.round(weather.wind_dir_deg)}° (${degToCompass(weather.wind_dir_deg)})</div>
        <div style="font-size:11px;color:${shifted ? "#fb923c" : "#9fb0c3"}">
          ${shifted ? "WIND SHIFT ACTIVE · " : ""}${fmtNum(weather.temp_c, 0)}°C · RH ${fmtNum(weather.rh_pct, 0)}%
        </div>
      </div>
    `;
  }

  const badge = root.querySelector("#live-status-badge");
  if (badge) {
    badge.className = `badge ${counts.burning > 0 ? "badge-fire" : "badge-ok"}`;
    badge.textContent = counts.burning > 0 ? "Active Fire" : "Contained";
  }
  const kb = root.querySelector("#live-kpi-burning");
  if (kb) kb.innerHTML = `${counts.burning}<span class="kpi-unit">ha</span>`;
  const kcum = root.querySelector("#live-kpi-burned");
  if (kcum) kcum.innerHTML = `${counts.burning + counts.burnt}<span class="kpi-unit">ha</span>`;
  const ks = root.querySelector("#live-kpi-supp");
  if (ks) ks.innerHTML = `${counts.suppressed}<span class="kpi-unit">cells</span>`;

  const sp = root.querySelector("#live-sparkline");
  if (sp) sp.innerHTML = renderBurnedSparklineSvg(replay, idx);

  const uTitle = root.querySelector("#live-units-title");
  if (uTitle) uTitle.textContent = `Active Units (${frame?.units?.length || 0})`;
  const uList = root.querySelector("#live-unit-list");
  if (uList) {
    uList.innerHTML = (frame?.units || []).length === 0
      ? `<div style="color:var(--text-muted);font-size:12px;">No units deployed in this scenario.</div>`
      : frame.units.map((u) => `
        <div class="unit-row">
          <div class="unit-name">
            <span>${escapeHtml(u.id)}</span>
            <span style="color:var(--text-muted);font-family:var(--font-sans);font-size:11px;">${escapeHtml(UNIT_LABELS[u.type] || u.type)}</span>
          </div>
          <span class="unit-coords">(${u.x},${u.y})</span>
          <span class="badge ${u.action === "direct_attack" ? "badge-fire" : u.action === "firebreak" || u.action === "wet_line" ? "badge-suppress" : ""}">${escapeHtml(u.action)}</span>
        </div>
      `).join("");
  }

  const insp = root.querySelector("#live-inspector");
  if (insp && state.hoveredCell) {
    insp.innerHTML = renderInspector(replay, idx, state.hoveredCell);
  }
}
