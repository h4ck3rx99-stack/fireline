async function requestJson(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = body.detail;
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
  getResults: () => requestJson("/results"),
  getCleaningReport: () => requestJson("/cleaning-report"),
};
