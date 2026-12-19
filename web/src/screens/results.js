import { renderGroupedBarChartSvg, renderWindShiftComparisonSvg } from "../charts.js";
import { METRIC_META, SCENARIO_LABELS, escapeHtml, fmtNum } from "../format.js";

function fmtCiCell(v, digits) {
  if (!v) return `<td class="mono">—</td>`;
  const mean = v.mean;
  const lo = v.lo ?? v.ci95_low ?? mean;
  const hi = v.hi ?? v.ci95_high ?? mean;
  return `<td class="mono">${fmtNum(mean, digits)} <span style="color:var(--text-muted)">[${fmtNum(lo, digits)}, ${fmtNum(hi, digits)}]</span></td>`;
}

function renderPairedTable(paired, title) {
  if (!paired || Object.keys(paired).length === 0) return "";
  const rows = Object.keys(METRIC_META).map((key) => {
    const meta = METRIC_META[key];
    const v = paired[key];
    if (!v) return "";
    const lo = v.lo ?? v.ci95_low ?? v.mean;
    const hi = v.hi ?? v.ci95_high ?? v.mean;
    const improved = meta.lowerBetter ? v.mean < 0 : v.mean > 0;
    const sign = v.mean > 0 ? "+" : "";
    return `
      <tr>
        <td><strong>${escapeHtml(meta.label)}</strong> <span style="color:var(--text-muted);font-size:12px;">(${meta.unit})</span></td>
        <td class="mono" style="color:${improved ? "var(--ok)" : "var(--fire-bright)"};">
          ${sign}${fmtNum(v.mean, meta.digits)}
        </td>
        <td class="mono" style="color:var(--text-secondary);">[${fmtNum(lo, meta.digits)}, ${fmtNum(hi, meta.digits)}]</td>
        <td><span class="badge ${improved ? "badge-ok" : "badge-warn"}">${improved ? "Improved" : "Trade-off"}</span></td>
      </tr>
    `;
  }).join("");

  return `
    <div class="panel" style="margin-top:16px;">
      <div class="panel-header">
        <h2 class="panel-title">${escapeHtml(title)}</h2>
        <span class="badge">optimised − baseline_greedy</span>
      </div>
      <div style="overflow-x:auto;">
        <table class="results-summary-table">
          <thead><tr><th>Metric</th><th>Paired Mean Δ</th><th>95% CI</th><th>Direction</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    </div>
  `;
}

export function renderResultsScreen(root, state, actions) {
  const res = state.results;
  const steady = res?.steady || res;
  const scenarios = steady?.scenarios || res?.scenarios || {};
  const metricKeys = (res?.metric_keys || Object.keys(METRIC_META)).filter((k) => METRIC_META[k]);
  const scOrder = ["no_intervention", "baseline_greedy", "optimised"].filter((s) => scenarios[s]);
  const availRuns = res?.available_runs || [];
  const replayMap = res?.replays || {};

  const chartCards = metricKeys.slice(0, 4).map((key) => {
    const meta = METRIC_META[key];
    const items = scOrder.map((sc) => ({
      key: sc,
      label: SCENARIO_LABELS[sc] || sc,
      ...(scenarios[sc]?.[key] || { mean: 0, lo: 0, hi: 0 }),
    }));
    return `
      <div class="panel chart-panel">
        <div class="panel-header">
          <h2 class="panel-title">${escapeHtml(meta.label)}</h2>
          <span class="badge">${meta.lowerBetter ? "Lower is better" : "Higher is better"}</span>
        </div>
        ${renderGroupedBarChartSvg({ title: meta.label, unit: meta.unit, items })}
      </div>
    `;
  }).join("");

  const tableRows = metricKeys.map((key) => {
    const meta = METRIC_META[key];
    return `
      <tr>
        <td><strong>${escapeHtml(meta.label)}</strong> <span style="color:var(--text-muted);font-size:12px;">(${meta.unit})</span></td>
        ${scOrder.map((sc) => fmtCiCell(scenarios[sc]?.[key], meta.digits)).join("")}
      </tr>
    `;
  }).join("");

  const replayButtons = Object.entries(replayMap).map(([suffix, rid]) =>
    `<button class="btn btn-sm" data-open-replay="${escapeHtml(rid)}">Open ${escapeHtml(suffix)}</button>`
  ).join("");

  root.innerHTML = `
    <div class="screen-header">
      <div>
        <h1 class="screen-title">Monte Carlo Results &amp; Adaptability</h1>
        <p class="screen-subtitle">
          Run: <strong>${escapeHtml(res?.run || state.resultsRun || "real")}</strong> ·
          N = ${res?.n_seeds ?? 30} seeds · mean [95% CI]
          ${res?.world ? ` · world=${escapeHtml(res.world)}` : ""}
          ${res?.fake
            ? `<span class="badge badge-warn" style="margin-left:8px;">Preview Fallback</span>`
            : `<span class="badge badge-ok" style="margin-left:8px;">Real Eval Output</span>`}
        </p>
      </div>
      <div class="toolbar">
        ${availRuns.length > 0 ? `
          <select id="results-run-select" aria-label="Select eval run">
            ${availRuns.map((r) => `<option value="${escapeHtml(r)}" ${r === (res?.run || state.resultsRun) ? "selected" : ""}>${escapeHtml(r)}</option>`).join("")}
          </select>
        ` : ""}
        <button class="btn" id="btn-refresh-results" ${state.resultsLoading ? "disabled" : ""}>
          ${state.resultsLoading ? "Refreshing..." : "Refresh Results"}
        </button>
      </div>
    </div>

    ${!res ? `
      <div class="panel empty-state">Loading Monte Carlo evaluation results...</div>
    ` : `
      ${res.fake ? `
        <div class="notice-banner warn">
          <span>No real <code>runs/real/summary_steady.json</code> found yet. Run <code>python -m fireline.pipeline</code> to replace this preview with real 30-seed results.</span>
          <span class="badge badge-warn">Fallback</span>
        </div>
      ` : ""}

      ${replayButtons ? `
        <div class="panel" style="margin-bottom:16px;padding:10px 14px;display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <span class="panel-title" style="margin-right:6px;">Saved Replays</span>
          ${replayButtons}
        </div>
      ` : ""}

      <div class="charts-grid">
        ${chartCards}
      </div>

      <div class="panel" style="margin-top:18px;">
        <div class="panel-header">
          <h2 class="panel-title">Steady Weather Summary (Mean [95% CI])</h2>
          <span class="badge">N = ${res.n_seeds ?? 30} seeds</span>
        </div>
        <div style="overflow-x:auto;">
          <table class="results-summary-table">
            <thead>
              <tr>
                <th>Metric</th>
                ${scOrder.map((sc) => `<th>${escapeHtml(SCENARIO_LABELS[sc] || sc)}</th>`).join("")}
              </tr>
            </thead>
            <tbody>${tableRows}</tbody>
          </table>
        </div>
      </div>

      ${renderPairedTable(steady?.paired_opt_minus_base || res.paired_opt_minus_base, "Paired Difference — Steady Weather")}

      ${res.wind_shift ? `
        <div style="margin-top:24px;">
          <div class="screen-header" style="margin-bottom:12px;">
            <div>
              <h2 class="screen-title" style="font-size:18px;">Wind-Shift Adaptability Scenario</h2>
              <p class="screen-subtitle">${escapeHtml(res.wind_shift.description || "Abrupt mid-run wind shift during active spread (summary_wind_shift.json)")}</p>
            </div>
            <span class="badge badge-fire">Dynamic Re-planning</span>
          </div>
          ${renderWindShiftComparisonSvg(res.wind_shift)}
          ${renderPairedTable(res.wind_shift.paired_opt_minus_base, "Paired Difference — Wind-Shift Scenario")}
        </div>
      ` : ""}
    `}
  `;

  root.querySelector("#btn-refresh-results")?.addEventListener("click", () => actions.loadResults(state.resultsRun));
  root.querySelector("#results-run-select")?.addEventListener("change", (e) => actions.loadResults(e.target.value));
  root.querySelectorAll("[data-open-replay]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await actions.loadRun(btn.dataset.openReplay);
      actions.setTab("live");
    });
  });
}
