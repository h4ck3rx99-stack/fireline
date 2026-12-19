/**
 * Crisp inline SVG charts (zero external libraries, projector-readable).
 */

const BAR_COLORS = {
  no_intervention: "#435266",
  baseline_greedy: "#7e91a8",
  optimised: "#5bb4cb",
};

const WIND_BAR_COLORS = {
  baseline_greedy: "#7e91a8",
  optimised: "#f97316",
};

export function renderGroupedBarChartSvg({ title, unit, items, colors = BAR_COLORS }) {
  // items: [{ key, label, mean, ci95_low, ci95_high, ci95_half }]
  const W = 520;
  const H = 260;
  const pad = { top: 28, right: 20, bottom: 52, left: 60 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  let maxVal = 0;
  for (const it of items) {
    const top = Math.max(Number(it.ci95_high ?? it.mean ?? 0), Number(it.mean ?? 0));
    if (top > maxVal) maxVal = top;
  }
  maxVal = maxVal <= 0 ? 10 : maxVal * 1.18;

  const yPos = (v) => pad.top + plotH - (Math.max(0, v) / maxVal) * plotH;

  // 4 clean horizontal gridlines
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

  const slotW = plotW / Math.max(items.length, 1);
  const barW = Math.min(82, slotW * 0.56);

  let barsSvg = "";
  items.forEach((it, idx) => {
    const cx = pad.left + slotW * idx + slotW / 2;
    const bx = cx - barW / 2;
    const by = yPos(it.mean);
    const bh = Math.max(1, pad.top + plotH - by);
    const fill = colors[it.key] || "#6e8096";
    const errLowY = yPos(it.ci95_low ?? it.mean);
    const errHighY = yPos(it.ci95_high ?? it.mean);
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
      ${it.ci95_half ? `<text x="${cx.toFixed(1)}" y="${(pad.top + plotH + 36).toFixed(1)}" text-anchor="middle" fill="#6c7f95" font-size="10" font-family="Cascadia Mono, Consolas, monospace">±${Number(it.ci95_half).toFixed(1)} ${unit}</text>` : ""}
    `;
  });

  return `
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${title}">
      ${gridSvg}
      <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${W - pad.right}" y2="${pad.top + plotH}" stroke="#334458" stroke-width="1.2"/>
      ${barsSvg}
      <text x="${W - pad.right}" y="16" text-anchor="end" fill="#6c7f95" font-size="11" font-family="Cascadia Mono, Consolas, monospace">mean ± 95% CI (${unit})</text>
    </svg>
  `;
}

export function renderWindShiftComparisonSvg(windShift) {
  const keys = [
    { key: "burned_area_ha", label: "Burned Area (ha)", lowerBetter: true },
    { key: "containment_time_min", label: "Containment (min)", lowerBetter: true },
    { key: "cells_saved_high_risk", label: "High-Risk Saved", lowerBetter: false },
  ];

  const blocks = keys.map((meta) => {
    const b = windShift.baseline_greedy?.[meta.key];
    const o = windShift.optimised?.[meta.key];
    if (!b || !o) return "";
    return `
      <div class="panel chart-panel">
        <div class="panel-header">
          <h3 class="panel-title">${meta.label} — Wind Shift</h3>
          <span class="badge badge-fire">Shift @ Step ${windShift.shift_step ?? 36}</span>
        </div>
        ${renderGroupedBarChartSvg({
          title: `${meta.label} under wind shift`,
          unit: meta.key === "burned_area_ha" ? "ha" : meta.key === "containment_time_min" ? "min" : "cells",
          items: [
            { key: "baseline_greedy", label: "Baseline (Greedy)", ...b },
            { key: "optimised", label: "Optimised", ...o },
          ],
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
