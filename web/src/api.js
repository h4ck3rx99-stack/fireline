async function requestJson(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = typeof body.detail === "string" ? body.detail : body.detail.map((d) => (d.loc ? d.loc.slice(1).join(".") + ": " : "") + d.msg).join("; ");
    } catch {
      // keep status text
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  health: () => requestJson("/health"),
  listRuns: () => requestJson("/runs"),
  getReplay: (runId) => requestJson(`/runs/${encodeURIComponent(runId)}/replay`),
  simulate: (payload) =>
    requestJson("/simulate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  simulatePair: (payload) =>
    requestJson("/simulate/pair", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getResults: (run = "real") => requestJson(`/results?run=${encodeURIComponent(run)}`),
  getCleaningReport: () => requestJson("/cleaning-report"),
  getAdaptionQuality: () => requestJson("/adaption/quality"),
  listBlackout: () => requestJson("/blackout/scenarios"),
  getBlackout: (id) => requestJson(`/blackout/${encodeURIComponent(id)}`),
  getRunMetrics: (id) => requestJson(`/runs/${encodeURIComponent(id)}/metrics`),
  simulateBatch: (payload) => requestJson("/simulate/batch", { method: "POST", body: JSON.stringify(payload) }),
  uploadCsv: (payload) => requestJson("/data/upload", { method: "POST", body: JSON.stringify(payload) }),
  setCopilotContext: (runId, frameIdx, scenario) =>
    requestJson("/copilot/context", {
      method: "POST",
      body: JSON.stringify({ run_id: runId, frame_idx: frameIdx, scenario: scenario || null }),
    }),
  getSitrep: () => requestJson("/copilot/sitrep"),
  askCopilot: (question) =>
    requestJson("/copilot/ask", {
      method: "POST",
      body: JSON.stringify({ question }),
    }),
};
