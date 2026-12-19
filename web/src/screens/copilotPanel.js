import { escapeHtml, fmtMinutes, fmtNum } from "../format.js";

function renderMetricsCompare(scenarioMetrics, currentMetrics) {
  if (!scenarioMetrics) return "";
  const keys = [
    ["burned_area_ha", "Burned (ha)", 1],
    ["containment_time_min", "Containment (min)", 0],
    ["resources_used", "Resources", 1],
    ["total_travel_km", "Travel (km)", 2],
    ["cells_saved_high_risk", "High-Risk Saved", 0],
  ];
  return `
    <div style="margin-top:8px;overflow-x:auto;">
      <table class="results-summary-table" style="font-size:12px;">
        <thead>
          <tr>
            <th>Metric</th>
            <th>What-If</th>
            ${currentMetrics ? `<th>Current</th>` : ""}
          </tr>
        </thead>
        <tbody>
          ${keys.map(([k, label, d]) => `
            <tr>
              <td>${label}</td>
              <td class="mono" style="color:var(--fire-bright);">${fmtNum(scenarioMetrics[k], d)}</td>
              ${currentMetrics ? `<td class="mono">${fmtNum(currentMetrics[k], d)}</td>` : ""}
            </tr>
          `).join("")}
        </tbody>
      </table>
    </div>
  `;
}

export function renderCopilotDrawer(state) {
  if (!state.copilotOpen) return "";
  const frameT = state.replay?.frames?.[state.frameIdx]?.t ?? 0;
  const ctxLabel = state.activeRunId
    ? `${state.activeRunId} · t=${fmtMinutes(frameT)}`
    : "No active replay";

  const messagesHtml = (state.copilotMessages || []).map((msg) => `
    <div class="copilot-msg ${msg.role === "user" ? "user" : "assistant"}">
      <div class="copilot-msg-role">${msg.role === "user" ? "You" : "Incident Commander"}</div>
      <div class="copilot-msg-text">${escapeHtml(msg.text)}</div>
      ${msg.scenario_metrics ? renderMetricsCompare(msg.scenario_metrics, msg.current_metrics) : ""}
    </div>
  `).join("");

  return `
    <aside class="copilot-drawer" aria-label="Copilot Incident Commander">
      <div class="copilot-header">
        <div>
          <h2 class="panel-title" style="color:var(--text);">Copilot — Incident Commander</h2>
          <div style="font-size:11px;color:var(--text-muted);font-family:var(--font-mono);margin-top:2px;">${escapeHtml(ctxLabel)}</div>
        </div>
        <div style="display:flex;align-items:center;gap:6px;">
          <span class="badge">Offline-Safe</span>
          <button class="btn btn-sm" id="btn-copilot-close" aria-label="Close copilot">×</button>
        </div>
      </div>

      <div class="copilot-body">
        <div class="panel" style="padding:12px;">
          <div class="panel-header" style="margin-bottom:8px;">
            <span class="panel-title">Live SITREP</span>
            <button class="btn btn-sm btn-primary" id="btn-copilot-sitrep" ${state.copilotSitrepLoading ? "disabled" : ""}>
              ${state.copilotSitrepLoading ? "Generating..." : "Refresh SITREP"}
            </button>
          </div>
          ${state.copilotSitrep
            ? `<pre class="copilot-sitrep">${escapeHtml(state.copilotSitrep)}</pre>`
            : `<div style="color:var(--text-muted);font-size:12px;">Click <strong>Refresh SITREP</strong> to generate a grounded 6-line brief from <code>situation_summary</code>.</div>`}
        </div>

        <div class="copilot-prompts">
          <button class="btn btn-sm" data-copilot-q="Why are units assigned to their current targets?">Why these assignments?</button>
          <button class="btn btn-sm" data-copilot-q="What if wind shifts north-east at 40 km/h?">What-if: NE 40 km/h</button>
        </div>

        <div class="copilot-thread">
          ${messagesHtml || `<div style="color:var(--text-muted);font-size:12px;">Ask a grounded question or run a wind what-if via the local simulator.</div>`}
        </div>
      </div>

      <form class="copilot-input-row" id="copilot-form">
        <input id="copilot-input" type="text" placeholder="Ask or type 'What if wind is NE at 40 km/h?'" value="${escapeHtml(state.copilotDraft || "")}" />
        <button class="btn btn-primary btn-sm" type="submit" ${state.copilotAsking ? "disabled" : ""}>
          ${state.copilotAsking ? "..." : "Ask"}
        </button>
      </form>
    </aside>
  `;
}

export function bindCopilotDrawer(container, state, actions) {
  if (!state.copilotOpen) return;
  container.querySelector("#btn-copilot-close")?.addEventListener("click", () => actions.toggleCopilot(false));
  container.querySelector("#btn-copilot-sitrep")?.addEventListener("click", () => actions.fetchSitrep());
  container.querySelectorAll("[data-copilot-q]").forEach((btn) => {
    btn.addEventListener("click", () => actions.askCopilot(btn.dataset.copilotQ));
  });
  const input = container.querySelector("#copilot-input");
  input?.addEventListener("input", (e) => {
    state.copilotDraft = e.target.value;
  });
  container.querySelector("#copilot-form")?.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = (input?.value || "").trim();
    if (q) actions.askCopilot(q);
  });
}
