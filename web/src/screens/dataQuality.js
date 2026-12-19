import { escapeHtml } from "../format.js";

function extractScalarCards(report) {
  if (!report || typeof report !== "object") return [];
  const cards = [];
  for (const [k, v] of Object.entries(report)) {
    if (typeof v === "number" || typeof v === "string" || typeof v === "boolean") {
      cards.push({ key: k, value: String(v) });
    }
  }
  return cards.slice(0, 12);
}

function extractNestedSections(report) {
  if (!report || typeof report !== "object") return [];
  const sections = [];
  for (const [k, v] of Object.entries(report)) {
    if (v && typeof v === "object") {
      sections.push({ key: k, value: v });
    }
  }
  return sections;
}

function renderSectionBody(val) {
  if (Array.isArray(val)) {
    if (val.length === 0) return `<div style="color:var(--text-muted);font-size:12px;">None reported.</div>`;
    if (val.every((item) => item && typeof item === "object")) {
      const cols = Array.from(new Set(val.flatMap((item) => Object.keys(item)))).slice(0, 8);
      return `
        <div style="overflow-x:auto;">
          <table class="results-summary-table">
            <thead><tr>${cols.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}</tr></thead>
            <tbody>
              ${val.slice(0, 50).map((row) => `
                <tr>${cols.map((c) => `<td class="mono">${escapeHtml(typeof row[c] === "object" ? JSON.stringify(row[c]) : row[c] ?? "—")}</td>`).join("")}</tr>
              `).join("")}
            </tbody>
          </table>
        </div>
      `;
    }
    return `<ul style="margin:0;padding-left:18px;color:var(--text-secondary);font-size:13px;">${val.map((x) => `<li>${escapeHtml(x)}</li>`).join("")}</ul>`;
  }

  const entries = Object.entries(val);
  if (entries.length === 0) return `<div style="color:var(--text-muted);font-size:12px;">Empty.</div>`;
  return `
    <div style="overflow-x:auto;">
      <table class="results-summary-table">
        <thead><tr><th>Field</th><th>Value</th></tr></thead>
        <tbody>
          ${entries.map(([k, v]) => `
            <tr>
              <td class="mono" style="color:var(--text-secondary);">${escapeHtml(k)}</td>
              <td class="mono">${escapeHtml(typeof v === "object" ? JSON.stringify(v) : v)}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    </div>
  `;
}

export function renderDataQualityScreen(root, state, actions) {
  const payload = state.cleaningReport;
  const activeReport = state.cleaningLocalOverride || (payload?.available ? payload.report : null);

  root.innerHTML = `
    <div class="screen-header">
      <div>
        <h1 class="screen-title">Data Quality Report</h1>
        <p class="screen-subtitle">
          Renders <code>runs/cleaning_report.json</code> from the data pipeline (missing values, outliers, coverage, warnings).
        </p>
      </div>
      <div class="toolbar">
        <label class="btn" style="cursor:pointer;">
          Load Local JSON
          <input id="dq-file" type="file" accept=".json,application/json" style="display:none;"/>
        </label>
        <button class="btn" id="btn-dq-raw">${state.showRawJson ? "Structured View" : "Raw JSON"}</button>
        <button class="btn btn-primary" id="btn-dq-refresh" ${state.cleaningLoading ? "disabled" : ""}>
          ${state.cleaningLoading ? "Checking..." : "Refresh"}
        </button>
      </div>
    </div>

    ${!activeReport ? `
      <div class="panel empty-state">
        <div class="badge badge-warn" style="margin-bottom:10px;">Pending Data Pipeline</div>
        <h2 style="margin:6px 0 8px;font-size:18px;">No <code>runs/cleaning_report.json</code> found yet</h2>
        <p style="max-width:560px;margin:0 auto;color:var(--text-secondary);">
          ${escapeHtml(payload?.message || "Once the data agent generates runs/cleaning_report.json, click Refresh or drop a local JSON report above to inspect it.")}
        </p>
      </div>
    ` : state.showRawJson ? `
      <div class="panel">
        <div class="panel-header">
          <h2 class="panel-title">Raw cleaning_report.json</h2>
          <span class="badge badge-ok">${state.cleaningLocalOverride ? "Local Upload" : escapeHtml(payload?.path || "runs/cleaning_report.json")}</span>
        </div>
        <pre class="json-viewer">${escapeHtml(JSON.stringify(activeReport, null, 2))}</pre>
      </div>
    ` : `
      <div class="dq-metrics">
        ${extractScalarCards(activeReport).map((c) => `
          <div class="kpi-card">
            <div class="kpi-label">${escapeHtml(c.key.replaceAll("_", " "))}</div>
            <div class="kpi-value" style="font-size:20px;word-break:break-word;">${escapeHtml(c.value)}</div>
          </div>
        `).join("")}
      </div>

      <div class="side-stack">
        ${extractNestedSections(activeReport).map((sec) => `
          <div class="panel">
            <div class="panel-header">
              <h2 class="panel-title">${escapeHtml(sec.key.replaceAll("_", " "))}</h2>
              <span class="badge">${Array.isArray(sec.value) ? `${sec.value.length} items` : `${Object.keys(sec.value).length} keys`}</span>
            </div>
            ${renderSectionBody(sec.value)}
          </div>
        `).join("")}
      </div>
    `}
  `;

  root.querySelector("#btn-dq-refresh")?.addEventListener("click", () => {
    state.cleaningLocalOverride = null;
    actions.loadCleaningReport();
  });
  root.querySelector("#btn-dq-raw")?.addEventListener("click", () => {
    actions.setFlag("showRawJson", !state.showRawJson);
  });
  root.querySelector("#dq-file")?.addEventListener("change", (ev) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result));
        actions.setLocalCleaningReport(parsed);
      } catch (err) {
        actions.setError(`Invalid JSON file: ${err.message}`);
      }
    };
    reader.readAsText(file);
  });
}
