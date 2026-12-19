/**
 * Crisp inline SVG charts (zero external libraries, projector-readable).
 * Handles real `runner.py` summary CI format `{mean, lo, hi}` as well as `{ci95_low, ci95_high}`.
 */

const BAR_COLORS = {
  no_intervention: "#435266",
  baseline_greedy: "#7e91a8",
  optimised: "#5bb4cb",
};

const WIND_BAR_COLORS = {
  no_intervention: "#435266",
  baseline_greedy: "#7e91a8",
  optimised: "#f97316",
};

function normCi(item) {
  const mean = Number(item?.mean ?? 0);
  const lo = Number(item?.lo ?? item?.ci95_low ?? mean);
  const hi = Number(item?.hi ?? item?.ci95_high ?? mean);
  const half = item?.ci95_half !== undefined ? Number(item.ci95_half) : Math.max(0, (hi - lo) / 2);
  return { mean, lo: Math.max(0, lo), hi: Math.max(mean, hi), half };
}

export function renderGroupedBarChartSvg({ title, unit, items, colors = BAR_COLORS }) {
  const W = 520;
  const H = 264;
  const pad = { top: 28, right: 20, bottom: 54, left: 62 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const normed = items.map((it) => ({ ...it, ...normCi(it) }));
  let maxVal = 0;
  for (const it of normed) {
    const top = Math.max(it.hi, it.mean);
    if (top > maxVal) maxVal = top;
  }
  maxVal = maxVal <= 0 ? 10 : maxVal * 1.18;

  const yPos = (v) => pad.top + plotH - (Math.max(0, v) / maxVal) * plotH;

  const ticks = 4;
  let gridSvg = "";
  for (let i = 0; i <= ticks; i++) {
    const val = (maxVal * i) / ticks;
    const y = yPos(val);
    const label = val >= 100 ? Math.round(val) : val >= 10 ? val.toFixed(0) : val.toFixed(1);
    gridSvg += `
      <line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}" stroke="#223041" stroke-width="1"/>
      <text x="${pad.left - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="#7c90a6" font-size="11" font-family="Cascadia Mono, Consolas, monospace">${label}</text>
    `;
  }

  const slotW = plotW / Math.max(normed.length, 1);
  const barW = Math.min(82, slotW * 0.56);

  let barsSvg = "";
  normed.forEach((it, idx) => {
    const cx = pad.left + slotW * idx + slotW / 2;
    const bx = cx - barW / 2;
    const by = yPos(it.mean);
    const bh = Math.max(1, pad.top + plotH - by);
    const fill = colors[it.key] || "#6e8096";
    const errLowY = yPos(it.lo);
    const errHighY = yPos(it.hi);
    const meanText = it.mean >= 100 ? Math.round(it.mean) : it.mean >= 10 ? it.mean.toFixed(1) : it.mean.toFixed(2);
    const hasErr = Math.abs(errLowY - errHighY) > 1.5;

    barsSvg += `
      <rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="4" fill="${fill}" fill-opacity="0.9"/>
      ${hasErr ? `
        <line x1="${cx.toFixed(1)}" y1="${errHighY.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${errLowY.toFixed(1)}" stroke="#e8eef5" stroke-width="2"/>
        <line x1="${(cx - 8).toFixed(1)}" y1="${errHighY.toFixed(1)}" x2="${(cx + 8).toFixed(1)}" y2="${errHighY.toFixed(1)}" stroke="#e8eef5" stroke-width="2"/>
        <line x1="${(cx - 8).toFixed(1)}" y1="${errLowY.toFixed(1)}" x2="${(cx + 8).toFixed(1)}" y2="${errLowY.toFixed(1)}" stroke="#e8eef5" stroke-width="2"/>
      ` : ""}
      <text x="${cx.toFixed(1)}" y="${(Math.min(by, errHighY) - 8).toFixed(1)}" text-anchor="middle" fill="#e8eef5" font-size="12" font-weight="600" font-family="Cascadia Mono, Consolas, monospace">${meanText}</text>
      <text x="${cx.toFixed(1)}" y="${(pad.top + plotH + 20).toFixed(1)}" text-anchor="middle" fill="#b4c4d6" font-size="12">${it.label}</text>
      ${it.half > 0 ? `<text x="${cx.toFixed(1)}" y="${(pad.top + plotH + 37).toFixed(1)}" text-anchor="middle" fill="#6c7f95" font-size="10" font-family="Cascadia Mono, Consolas, monospace">[${it.lo.toFixed(1)}, ${it.hi.toFixed(1)}]</text>` : ""}
    `;
  });

  return `
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${title}">
      ${gridSvg}
      <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${W - pad.right}" y2="${pad.top + plotH}" stroke="#334458" stroke-width="1.2"/>
      ${barsSvg}
      <text x="${W - pad.right}" y="16" text-anchor="end" fill="#6c7f95" font-size="11" font-family="Cascadia Mono, Consolas, monospace">mean [95% CI] (${unit})</text>
    </svg>
  `;
}

export function renderWindShiftComparisonSvg(windShift) {
  const scData = windShift?.scenarios || windShift || {};
  const scOrder = ["no_intervention", "baseline_greedy", "optimised"].filter((s) => scData[s]);
  if (scOrder.length === 0) return "";

  const keys = [
    { key: "burned_area_ha", label: "Burned Area", unit: "ha" },
    { key: "containment_time_min", label: "Containment", unit: "min" },
    { key: "cells_saved_high_risk", label: "High-Risk Saved", unit: "cells" },
  ];

  const blocks = keys.map((meta) => {
    const items = scOrder
      .filter((sc) => scData[sc]?.[meta.key])
      .map((sc) => ({
        key: sc,
        label: sc === "no_intervention" ? "No Interv." : sc === "baseline_greedy" ? "Baseline" : "Optimised",
        ...scData[sc][meta.key],
      }));
    if (items.length === 0) return "";
    return `
      <div class="panel chart-panel">
        <div class="panel-header">
          <h3 class="panel-title">${meta.label} — Wind Shift</h3>
          <span class="badge badge-fire">n = ${windShift.n_seeds ?? 30}</span>
        </div>
        ${renderGroupedBarChartSvg({
          title: `${meta.label} under wind shift`,
          unit: meta.unit,
          items,
          colors: WIND_BAR_COLORS,
        })}
      </div>
    `;
  });

  return `<div class="charts-grid" style="grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));">${blocks.join("")}</div>`;
}

export function renderBurnedSparklineSvg(replay, currentIdx) {
  const frames = replay?.frames || [];
  if (frames.length < 2) return "";
  const W = 320;
  const H = 64;
  const pad = 6;
  const series = [];
  let maxHa = 10;
  for (let i = 0; i < frames.length; i++) {
    const st = frames[i].state;
    let b = 0;
    for (let r = 0; r < st.length; r++) {
      for (let c = 0; c < st[r].length; c++) {
        if (st[r][c] === 1 || st[r][c] === 2) b++;
      }
    }
    series.push(b);
    if (b > maxHa) maxHa = b;
  }
  const xOf = (i) => pad + (i / (frames.length - 1)) * (W - pad * 2);
  const yOf = (v) => H - pad - (v / maxHa) * (H - pad * 2);

  const path = series.map((v, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
  const cx = xOf(Math.min(currentIdx, frames.length - 1));
  const cy = yOf(series[Math.min(currentIdx, frames.length - 1)] || 0);
  const shiftStep = replay?.meta?.wind_shift_step;
  const shiftLine = typeof shiftStep === "number" && shiftStep > 0 && shiftStep < frames.length
    ? `<line x1="${xOf(shiftStep).toFixed(1)}" y1="${pad}" x2="${xOf(shiftStep).toFixed(1)}" y2="${H - pad}" stroke="rgba(249,115,22,0.5)" stroke-dasharray="3 2" stroke-width="1"/>`
    : "";

  return `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:64px;display:block;">
      ${shiftLine}
      <path d="${path}" fill="none" stroke="#f97316" stroke-width="2" stroke-opacity="0.9"/>
      <line x1="${cx.toFixed(1)}" y1="${pad}" x2="${cx.toFixed(1)}" y2="${H - pad}" stroke="#e8eef5" stroke-width="1" stroke-opacity="0.4"/>
      <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.5" fill="#fb923c" stroke="#0b1016" stroke-width="1.2"/>
    </svg>
  `;
}
