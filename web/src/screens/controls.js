import { SCENARIO_LABELS, UNIT_LABELS, degToCompass, escapeHtml, fmtMinutes } from "../format.js";
import { canvasEventToCell, renderGridCanvas } from "../gridRenderer.js";

const UNIT_KEYS = ["ground_crew", "engine", "dozer", "air_tanker"];

export function renderControlsScreen(root, state, actions) {
  const c = state.controls;
  const gridStatic = state.replay?.grid_static || state.sbsOptimised?.grid_static;
  const totalUnits = UNIT_KEYS.reduce((acc, k) => acc + (c.unit_counts[k] || 0), 0);

  const ignChips = (c.ignitions || []).map(([x, y], i) => `
    <button class="chip-remove" data-remove-ign="${i}" title="Remove ignition (${x}, ${y})">
      (${x}, ${y}) ×
    </button>
  `).join("");

  root.innerHTML = `
    <div class="screen-header">
      <div>
        <h1 class="screen-title">Scenario Controls</h1>
        <p class="screen-subtitle">
          Adjust weather, mid-run wind shift, ignition points, and fleet size, then rerun via <code>POST /simulate</code>.
        </p>
      </div>
      <div class="toolbar">
        <button class="btn" id="btn-ctrl-pair" ${state.simRunning ? "disabled" : ""}>Rerun Matched Pair</button>
        <button class="btn btn-primary" id="btn-ctrl-run" ${state.simRunning ? "disabled" : ""}>
          ${state.simRunning ? "Simulating..." : "Rerun Simulation"}
        </button>
      </div>
    </div>

    ${state.simMessage ? `
      <div class="notice-banner">
        <span>${escapeHtml(state.simMessage)}</span>
        <span class="badge badge-ok">Updated</span>
      </div>
    ` : ""}

    <div class="controls-layout">
      <div class="side-stack">
        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title">Scenario &amp; Weather</h2>
            <span class="badge">Seed ${c.seed}</span>
          </div>
          <div class="form-grid">
            <div class="field">
              <label for="ctrl-scenario">Scenario</label>
              <select id="ctrl-scenario">
                ${["optimised", "baseline_greedy", "no_intervention"].map((sc) =>
                  `<option value="${sc}" ${c.scenario === sc ? "selected" : ""}>${SCENARIO_LABELS[sc]}</option>`
                ).join("")}
              </select>
            </div>
            <div class="field">
              <label for="ctrl-seed">Random Seed</label>
              <input id="ctrl-seed" type="number" min="0" max="99999" value="${c.seed}"/>
            </div>
            <div class="field">
              <label for="ctrl-wind-speed">Wind Speed <span class="val" id="val-ws">${c.wind_speed_ms} m/s</span></label>
              <input id="ctrl-wind-speed" type="range" min="0" max="20" step="0.5" value="${c.wind_speed_ms}"/>
            </div>
            <div class="field">
              <label for="ctrl-wind-dir">Wind From Direction <span class="val" id="val-wd">${c.wind_dir_deg}° (${degToCompass(c.wind_dir_deg)})</span></label>
              <input id="ctrl-wind-dir" type="range" min="0" max="355" step="5" value="${c.wind_dir_deg}"/>
            </div>
            <div class="field">
              <label for="ctrl-temp">Temperature <span class="val" id="val-temp">${c.temp_c}°C</span></label>
              <input id="ctrl-temp" type="range" min="5" max="45" step="1" value="${c.temp_c}"/>
            </div>
            <div class="field">
              <label for="ctrl-rh">Relative Humidity <span class="val" id="val-rh">${c.rh_pct}%</span></label>
              <input id="ctrl-rh" type="range" min="10" max="95" step="1" value="${c.rh_pct}"/>
            </div>
            <div class="field full">
              <label for="ctrl-steps">Horizon (10-min steps) <span class="val" id="val-steps">${c.n_steps} steps (${fmtMinutes(c.n_steps * 10)})</span></label>
              <input id="ctrl-steps" type="range" min="24" max="144" step="6" value="${c.n_steps}"/>
            </div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title">Mid-Run Wind Shift</h2>
            <label class="toggle"><input type="checkbox" id="ctrl-shift-en" ${c.enable_shift ? "checked" : ""}/> Enable</label>
          </div>
          <div class="form-grid" style="${c.enable_shift ? "" : "opacity:0.45;pointer-events:none;"}">
            <div class="field full">
              <label for="ctrl-shift-step">Shift Step <span class="val" id="val-ss">Step ${c.shift_at_step} (${fmtMinutes(c.shift_at_step * 10)})</span></label>
              <input id="ctrl-shift-step" type="range" min="6" max="${Math.max(12, c.n_steps - 6)}" step="2" value="${Math.min(c.shift_at_step, c.n_steps - 6)}"/>
            </div>
            <div class="field">
              <label for="ctrl-shift-dir">New Direction (FROM) <span class="val" id="val-sd">${c.shift_dir_deg}° (${degToCompass(c.shift_dir_deg)})</span></label>
              <input id="ctrl-shift-dir" type="range" min="0" max="355" step="5" value="${c.shift_dir_deg}"/>
            </div>
            <div class="field">
              <label for="ctrl-shift-spd">New Wind Speed <span class="val" id="val-ssp">${c.shift_speed_ms} m/s</span></label>
              <input id="ctrl-shift-spd" type="range" min="0" max="20" step="0.5" value="${c.shift_speed_ms}"/>
            </div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title">Containment Units</h2>
            <span class="badge">${totalUnits} Total</span>
          </div>
          <div class="form-grid">
            ${UNIT_KEYS.map((k) => `
              <div class="stepper-row">
                <div>
                  <div style="font-weight:500;">${UNIT_LABELS[k]}</div>
                  <div style="font-size:11px;color:var(--text-muted);font-family:var(--font-mono);">${k}</div>
                </div>
                <div class="stepper">
                  <button class="btn btn-sm" data-unit-dec="${k}" aria-label="Decrease ${k}">−</button>
                  <span class="stepper-val">${c.unit_counts[k] || 0}</span>
                  <button class="btn btn-sm" data-unit-inc="${k}" aria-label="Increase ${k}">+</button>
                </div>
              </div>
            `).join("")}
          </div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <h2 class="panel-title">Ignition Placement (Click Grid)</h2>
          <button class="btn btn-sm" id="btn-clear-ign">Clear All</button>
        </div>
        <div class="canvas-stage" style="max-width:420px;">
          <canvas id="ctrl-canvas"></canvas>
        </div>
        <div style="margin-top:12px;">
          <div style="font-size:12px;color:var(--text-secondary);margin-bottom:6px;">
            Selected ignitions (${c.ignitions.length}): click any cell to toggle an ignition point. If empty, a high-risk cell is chosen deterministically from the seed.
          </div>
          <div class="ignition-chips">
            ${ignChips || `<span class="badge">Seed-based auto ignition</span>`}
          </div>
        </div>
      </div>
    </div>
  `;

  const canvas = root.querySelector("#ctrl-canvas");
  if (gridStatic && canvas) {
    renderGridCanvas(canvas, {
      replay: null,
      gridStaticOverride: gridStatic,
      showRisk: true,
      showFuelTint: true,
      showGridlines: true,
      ignitions: c.ignitions,
    });
    canvas.addEventListener("click", (ev) => {
      const cell = canvasEventToCell(canvas, ev, gridStatic.n || 64);
      if (cell) actions.toggleIgnition(cell.x, cell.y);
    });
  }

  root.querySelector("#ctrl-scenario")?.addEventListener("change", (e) => actions.updateControl("scenario", e.target.value));
  root.querySelector("#ctrl-seed")?.addEventListener("change", (e) => actions.updateControl("seed", Number(e.target.value) || 0));

  const bindRange = (id, key, labelId, fmt) => {
    root.querySelector(id)?.addEventListener("input", (e) => {
      const v = Number(e.target.value);
      state.controls[key] = v;
      const lbl = root.querySelector(labelId);
      if (lbl) lbl.textContent = fmt(v);
    });
  };
  bindRange("#ctrl-wind-speed", "wind_speed_ms", "#val-ws", (v) => `${v} m/s`);
  bindRange("#ctrl-wind-dir", "wind_dir_deg", "#val-wd", (v) => `${v}° (${degToCompass(v)})`);
  bindRange("#ctrl-temp", "temp_c", "#val-temp", (v) => `${v}°C`);
  bindRange("#ctrl-rh", "rh_pct", "#val-rh", (v) => `${v}%`);
  bindRange("#ctrl-steps", "n_steps", "#val-steps", (v) => `${v} steps (${fmtMinutes(v * 10)})`);
  bindRange("#ctrl-shift-step", "shift_at_step", "#val-ss", (v) => `Step ${v} (${fmtMinutes(v * 10)})`);
  bindRange("#ctrl-shift-dir", "shift_dir_deg", "#val-sd", (v) => `${v}° (${degToCompass(v)})`);
  bindRange("#ctrl-shift-spd", "shift_speed_ms", "#val-ssp", (v) => `${v} m/s`);

  root.querySelector("#ctrl-shift-en")?.addEventListener("change", (e) => {
    actions.updateControl("enable_shift", e.target.checked, true);
  });

  root.querySelectorAll("[data-unit-dec]").forEach((btn) => {
    btn.addEventListener("click", () => actions.stepUnitCount(btn.dataset.unitDec, -1));
  });
  root.querySelectorAll("[data-unit-inc]").forEach((btn) => {
    btn.addEventListener("click", () => actions.stepUnitCount(btn.dataset.unitInc, 1));
  });
  root.querySelectorAll("[data-remove-ign]").forEach((btn) => {
    btn.addEventListener("click", () => actions.removeIgnition(Number(btn.dataset.removeIgn)));
  });

  root.querySelector("#btn-clear-ign")?.addEventListener("click", () => actions.updateControl("ignitions", [], true));
  root.querySelector("#btn-ctrl-run")?.addEventListener("click", () => actions.runFromControls());
  root.querySelector("#btn-ctrl-pair")?.addEventListener("click", () => actions.runPairFromControls());
}
