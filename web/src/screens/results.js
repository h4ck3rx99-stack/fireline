import { renderGroupedBarChartSvg, renderWindShiftComparisonSvg } from "../charts.js";
import { METRIC_META, SCENARIO_LABELS, escapeHtml, fmtNum } from "../format.js";

export function renderResultsScreen(root, state, actions) {
  const res = state.results;
  const scenarios = res?.scenarios || {};
  const metricKeys = (res?.metric_keys || Object.keys(METRIC_META)).filter((k) => METRIC_META[k]);
  const scOrder = ["no_intervention", "baseline_greedy", "optimised"].filter((s) => scenarios[s]);

  const chartCards = metricKeys.slice(0, 4).map((key) => {
    const meta = METRIC_META[key];
    const items = scOrder.map((sc) => ({
      key: sc,
      label: SCENARIO_LABELS[sc] || sc,
      ...(scenarios[sc]?.[key] || { mean: 0, ci95_low: 0, ci95_high: 0, ci95_half: 0 }),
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
    const cells = scOrder.map((sc) => {
      const v = scenarios[sc]?.[key];
      if (!v) return `<td class="mono">—</td>`;
      return `<td class="mono">${fmtNum(v.mean, meta.digits)} <span style="color:var(--text-muted)">± ${fmtNum(v.ci95_half, meta.digits)}</span></td>`;
    }).join("");
    return `
      <tr>
        <td><strong>${escapeHtml(meta.label)}</strong> <span style="color:var(--text-muted);font-size:12px;">(${meta.unit})</span></td>
        ${cells}
      </tr>
    `;
  }).join("");

  root.innerHTML = `
    <div class="screen-header">
      <div>
        <h1 class="screen-title">Monte Carlo Results &amp; Adaptability</h1>
        <p class="screen-subtitle">
          N = ${res?.n_seeds ?? 30} seeds per scenario · mean ± 95% confidence interval
          ${res?.fake ? `<span class="badge badge-warn" style="margin-left:8px;">Preview Data (awaiting runs/eval_summary.json)</span>` : `<span class="badge badge-ok" style="margin-left:8px;">Live Eval Results</span>`}
        </p>
      </div>
      <div class="toolbar">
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
          <span>Showing deterministic preview summary from the API until <code>fireline.eval</code> writes <code>runs/eval_summary.json</code>.</span>
          <span class="badge badge-warn">Fallback</span>
        </div>
      ` : ""}

      <div class="charts-grid">
        ${chartCards}
      </div>

      <div class="panel" style="margin-top:18px;">
        <div class="panel-header">
          <h2 class="panel-title">Summary Statistics (Mean ± 95% CI)</h2>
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

      ${res.wind_shift ? `
        <div style="margin-top:22px;">
          <div class="screen-header" style="margin-bottom:12px;">
            <div>
              <h2 class="screen-title" style="font-size:18px;">Wind-Shift Adaptability Scenario</h2>
              <p class="screen-subtitle">${escapeHtml(res.wind_shift.description || "Abrupt mid-run wind shift during active spread")}</p>
            </div>
            <span class="badge badge-fire">Dynamic Re-planning</span>
          </div>
          ${renderWindShiftComparisonSvg(res.wind_shift)}
        </div>
      ` : ""}
    `}
  `;

  root.querySelector("#btn-refresh-results")?.addEventListener("click", () => actions.loadResults());
}
