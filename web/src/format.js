export const CELL_STATE = {
  UNBURNT: 0,
  BURNING: 1,
  BURNT: 2,
  SUPPRESSED: 3,
};

export const STATE_LABELS = {
  0: "Unburnt",
  1: "Burning",
  2: "Burnt",
  3: "Firebreak / Suppressed",
};

export const FUEL_LABELS = {
  0: "Water / Non-burnable",
  1: "Grass",
  2: "Shrub",
  3: "Tree",
  4: "Crop",
  5: "Wetland",
};

export const UNIT_LABELS = {
  ground_crew: "Ground Crew",
  engine: "Engine",
  dozer: "Dozer",
  air_tanker: "Air Tanker",
};

export const SCENARIO_LABELS = {
  no_intervention: "No Intervention",
  baseline_greedy: "Baseline (Greedy)",
  optimised: "Optimised",
};

export const METRIC_META = {
  burned_area_ha: { label: "Burned Area", unit: "ha", lowerBetter: true, digits: 1 },
  containment_time_min: { label: "Containment Time", unit: "min", lowerBetter: true, digits: 0 },
  resources_used: { label: "Resources Used", unit: "pts", lowerBetter: true, digits: 1 },
  total_travel_km: { label: "Total Travel", unit: "km", lowerBetter: true, digits: 2 },
  cells_saved_high_risk: { label: "High-Risk Saved", unit: "cells", lowerBetter: false, digits: 0 },
};

export function fmtNum(val, digits = 1) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(digits);
}

export function fmtMinutes(min) {
  const m = Math.max(0, Math.round(Number(min) || 0));
  const h = Math.floor(m / 60);
  const rem = m % 60;
  return `${h}h ${String(rem).padStart(2, "0")}m`;
}

export function degToCompass(deg) {
  const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  const idx = Math.round(((Number(deg) || 0) % 360) / 45) % 8;
  return dirs[idx];
}

export function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

export function countStates(stateGrid) {
  let unburnt = 0, burning = 0, burnt = 0, suppressed = 0;
  if (!stateGrid) return { unburnt, burning, burnt, suppressed };
  for (let r = 0; r < stateGrid.length; r++) {
    const row = stateGrid[r];
    for (let c = 0; c < row.length; c++) {
      const v = row[c];
      if (v === 1) burning++;
      else if (v === 2) burnt++;
      else if (v === 3) suppressed++;
      else unburnt++;
    }
  }
  return { unburnt, burning, burnt, suppressed };
}

export function getWeatherForFrame(replay, frameIdx) {
  const series = replay?.meta?.weather;
  if (Array.isArray(series) && series[frameIdx]) {
    return series[frameIdx];
  }
  const shiftStep = replay?.meta?.wind_shift_step;
  const shifted = typeof shiftStep === "number" && frameIdx >= shiftStep;
  return {
    t: replay?.frames?.[frameIdx]?.t ?? frameIdx * (replay?.meta?.dt_min ?? 10),
    wind_speed_ms: shifted ? (replay?.meta?.wind_shift_speed_ms ?? 5.0) : (replay?.meta?.overrides?.wind_speed_ms ?? 5.0),
    wind_dir_deg: shifted ? (replay?.meta?.wind_shift_dir_deg ?? 45.0) : (replay?.meta?.overrides?.wind_dir_deg ?? 270.0),
    temp_c: replay?.meta?.overrides?.temp_c ?? 22.0,
    rh_pct: replay?.meta?.overrides?.rh_pct ?? 35.0,
  };
}

export function getLatestRisk(replay, frameIdx) {
  const frames = replay?.frames;
  if (!frames) return null;
  for (let i = Math.min(frameIdx, frames.length - 1); i >= 0; i--) {
    if (frames[i] && frames[i].risk) return frames[i].risk;
  }
  return replay?.grid_static?.ignition_prob || null;
}

export function windCompassSvg(fromDeg, speedMs, shifted = false) {
  const toDeg = (Number(fromDeg) + 180) % 360;
  const color = shifted ? "#fb923c" : "#8fd3e6";
  return `
    <svg viewBox="0 0 40 40" aria-label="Wind direction">
      <circle cx="20" cy="20" r="17" fill="none" stroke="${shifted ? "rgba(249,115,22,0.55)" : "#334458"}" stroke-width="1.5"/>
      <text x="20" y="7" text-anchor="middle" fill="#6c7f95" font-size="6" font-family="monospace">N</text>
      <g transform="rotate(${toDeg} 20 20)">
        <line x1="20" y1="30" x2="20" y2="11" stroke="${color}" stroke-width="2.4" stroke-linecap="round"/>
        <polygon points="20,8 15.5,15.5 24.5,15.5" fill="${color}"/>
      </g>
      <circle cx="20" cy="20" r="2" fill="#0b1016" stroke="${color}" stroke-width="1.2"/>
    </svg>
  `;
}
