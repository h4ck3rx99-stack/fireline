import { escapeHtml, fmtNum } from "../format.js";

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

function renderAdaptionQualityPanel(aq) {
  if (!aq) {
    return `
      <div class="panel" style="margin-bottom:16px;">
        <div class="panel-header"><h2 class="panel-title">Adaptive Data Quality (Adaption AI)</h2></div>
        <div style="color:var(--text-muted);font-size:13px;">Loading <code>GET /adaption/quality</code>...</div>
      </div>
    `;
  }

  const statusBadge =
    aq.status === "completed" ? "badge-ok" :
    aq.status === "not_started" || aq.status === "unavailable" ? "badge-warn" :
    "badge-suppress";

  return `
    <div class="panel" style="margin-bottom:18px;">
      <div class="panel-header">
        <h2 class="panel-title">Adaptive Data Quality (Adaption AI)</h2>
        <span class="badge ${statusBadge}">${escapeHtml(aq.status || "unknown")}</span>
      </div>
      <div class="dq-metrics" style="margin-bottom:0;">
        <div class="kpi-card">
          <div class="kpi-label">Score Before</div>
          <div class="kpi-value">${aq.score_before != null ? fmtNum(aq.score_before, 2) : "—"}<span class="kpi-unit">${escapeHtml(aq.grade_before || "")}</span></div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Score After</div>
          <div class="kpi-value suppress">${aq.score_after != null ? fmtNum(aq.score_after, 2) : "—"}<span class="kpi-unit">${escapeHtml(aq.grade_after || "")}</span></div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Improvement</div>
          <div class="kpi-value" style="color:${(aq.improvement_percent || 0) > 0 ? "var(--ok)" : "var(--text)"};">${aq.improvement_percent != null ? `${aq.improvement_percent > 0 ? "+" : ""}${fmtNum(aq.improvement_percent, 1)}%` : "—"}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Source Rows</div>
          <div class="kpi-value">${aq.row_count != null ? Number(aq.row_count).toLocaleString() : "—"}</div>
        </div>
      </div>
      ${aq.source || aq.actual_credits_spent != null || aq.estimated_credits != null ? `
        <div style="margin-top:10px;display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--text-secondary);font-family:var(--font-mono);">
          ${aq.source ? `<span>source: ${escapeHtml(aq.source)}</span>` : ""}
          ${aq.evaluation_status ? `<span>eval: ${escapeHtml(aq.evaluation_status)}</span>` : ""}
          ${aq.actual_credits_spent != null ? `<span>credits: ${escapeHtml(aq.actual_credits_spent)}</span>` : ""}
          ${aq.estimated_credits != null ? `<span>est_credits: ${escapeHtml(aq.estimated_credits)}</span>` : ""}
        </div>
      ` : ""}
    </div>
  `;
}

export function renderDataQualityScreen(root, state, actions) {
  const payload = state.cleaningReport;
  const activeReport = state.cleaningLocalOverride || (payload?.available ? payload.report : null);

  root.innerHTML = `
    <div class="screen-header">
      <div>
        <h1 class="screen-title">Data Quality &amp; Adaptive Data</h1>
        <p class="screen-subtitle">
          Adaption AI dataset scores (<code>/adaption/quality</code>) and pipeline report (<code>runs/cleaning_report.json</code>).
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

    ${renderAdaptionQualityPanel(state.adaptionQuality)}

    ${!activeReport ? `
      <div class="panel empty-state">
        <div class="badge badge-warn" style="margin-bottom:10px;">Pending Data Pipeline</div>
        <h2 style="margin:6px 0 8px;font-size:18px;">No <code>runs/cleaning_report.json</code> found yet</h2>
        <p style="max-width:560px;margin:0 auto;color:var(--text-secondary);">
          ${escapeHtml(payload?.message || "Once the data pipeline generates runs/cleaning_report.json, click Refresh or drop a local JSON report above to inspect it.")}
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
