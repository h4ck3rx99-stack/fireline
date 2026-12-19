import { api } from "./api.js";
import { escapeHtml } from "./format.js";
import { renderControlsScreen } from "./screens/controls.js";
import { bindCopilotDrawer, renderCopilotDrawer } from "./screens/copilotPanel.js";
import { renderDataQualityScreen } from "./screens/dataQuality.js";
import { renderLiveReplayScreen, syncLiveReplayDom, updateLiveCanvasOnly } from "./screens/liveReplay.js";
import { renderResultsScreen } from "./screens/results.js";
import { renderSideBySideScreen, syncSideBySideDom } from "./screens/sideBySide.js";
import { store } from "./state.js";

const TABS = [
  { id: "live", label: "Live Replay" },
  { id: "side-by-side", label: "Side-by-Side" },
  { id: "results", label: "Results" },
  { id: "controls", label: "Controls" },
  { id: "data-quality", label: "Data Quality" },
];

const appRoot = document.getElementById("app");
let playTimer = null;
let sbsTimer = null;
let pulseRaf = null;

function stopPlaybackTimers() {
  if (playTimer) {
    clearInterval(playTimer);
    playTimer = null;
  }
  if (sbsTimer) {
    clearInterval(sbsTimer);
    sbsTimer = null;
  }
}

function syncLiveTimer() {
  if (playTimer) {
    clearInterval(playTimer);
    playTimer = null;
  }
  const s = store.data;
  if (!s.playing || !s.replay || s.tab !== "live") return;
  const intervalMs = Math.max(40, Math.round(320 / Math.max(0.25, s.speed)));
  playTimer = setInterval(() => {
    const cur = store.data;
    const maxIdx = Math.max(0, (cur.replay?.frames?.length || 1) - 1);
    if (cur.frameIdx >= maxIdx) {
      cur.playing = false;
      syncLiveTimer();
    } else {
      cur.frameIdx += 1;
    }
    const screenRoot = appRoot.querySelector("#screen-root");
    if (screenRoot) syncLiveReplayDom(screenRoot, cur);
  }, intervalMs);
}

function syncSbsTimer() {
  if (sbsTimer) {
    clearInterval(sbsTimer);
    sbsTimer = null;
  }
  const s = store.data;
  if (!s.sbsPlaying || !s.sbsBaseline || !s.sbsOptimised || s.tab !== "side-by-side") return;
  const intervalMs = Math.max(40, Math.round(320 / Math.max(0.25, s.sbsSpeed)));
  sbsTimer = setInterval(() => {
    const cur = store.data;
    const maxIdx = Math.max(0, Math.min(cur.sbsBaseline.frames.length, cur.sbsOptimised.frames.length) - 1);
    if (cur.sbsFrameIdx >= maxIdx) {
      cur.sbsPlaying = false;
      syncSbsTimer();
    } else {
      cur.sbsFrameIdx += 1;
    }
    const screenRoot = appRoot.querySelector("#screen-root");
    if (screenRoot) syncSideBySideDom(screenRoot, cur);
  }, intervalMs);
}

function startPulseLoop() {
  if (pulseRaf) cancelAnimationFrame(pulseRaf);
  let last = 0;
  const tick = (ts) => {
    if (store.data.tab === "live" && store.data.replay && ts - last > 180) {
      last = ts;
      const main = appRoot.querySelector("#screen-root");
      if (main) updateLiveCanvasOnly(main, store.data);
    }
    pulseRaf = requestAnimationFrame(tick);
  };
  pulseRaf = requestAnimationFrame(tick);
}

function buildOverridesFromControls() {
  const c = store.data.controls;
  return {
    n_steps: c.n_steps,
    wind_speed_ms: c.wind_speed_ms,
    wind_dir_deg: c.wind_dir_deg,
    temp_c: c.temp_c,
    rh_pct: c.rh_pct,
    shift_at_step: c.enable_shift ? c.shift_at_step : null,
    shift_dir_deg: c.shift_dir_deg,
    shift_speed_ms: c.shift_speed_ms,
    ignitions: c.ignitions.length ? c.ignitions : null,
    unit_counts: { ...c.unit_counts },
  };
}

const actions = {
  setTab(tab) {
    store.data.tab = tab;
    syncLiveTimer();
    syncSbsTimer();
    if (tab === "results" && !store.data.results) actions.loadResults();
    if (tab === "data-quality" && !store.data.cleaningReport) actions.loadCleaningReport();
    if (tab === "side-by-side" && (!store.data.sbsBaseline || !store.data.sbsOptimised)) {
      actions.loadInitialPair();
    }
    render();
  },
  setError(msg) {
    store.data.error = msg;
    render();
  },
  setFlag(key, value) {
    store.data[key] = value;
    render();
  },
  async refreshRuns() {
    const res = await api.listRuns();
    store.data.runs = res.runs || [];
  },
  async loadRun(runId) {
    if (!runId) return;
    try {
      const replay = await api.getReplay(runId);
      store.data.activeRunId = runId;
      store.data.replay = replay;
      store.data.frameIdx = 0;
      store.data.playing = false;
      store.data.error = null;
      syncLiveTimer();
      render();
    } catch (err) {
      store.data.error = `Failed to load run '${runId}': ${err.message}`;
      render();
    }
  },
  togglePlay() {
    const s = store.data;
    if (!s.replay) return;
    const maxIdx = Math.max(0, s.replay.frames.length - 1);
    if (!s.playing && s.frameIdx >= maxIdx) s.frameIdx = 0;
    s.playing = !s.playing;
    syncLiveTimer();
    render();
  },
  setFrame(idx) {
    if (!store.data.replay) return;
    const maxIdx = Math.max(0, store.data.replay.frames.length - 1);
    store.data.frameIdx = Math.max(0, Math.min(maxIdx, idx));
    const screenRoot = appRoot.querySelector("#screen-root");
    if (store.data.tab === "live" && screenRoot?.querySelector("#live-canvas")) {
      syncLiveReplayDom(screenRoot, store.data);
    } else {
      render();
    }
  },
  stepFrame(delta) {
    store.data.playing = false;
    syncLiveTimer();
    actions.setFrame(store.data.frameIdx + delta);
  },
  setSpeed(sp) {
    store.data.speed = sp;
    syncLiveTimer();
    render();
  },
  toggleIgniteMode() {
    store.data.clickIgniteMode = !store.data.clickIgniteMode;
    render();
  },
  addIgnitionAndJump(x, y) {
    const list = store.data.controls.ignitions;
    if (!list.some(([ix, iy]) => ix === x && iy === y)) {
      list.push([x, y]);
    }
    store.data.clickIgniteMode = false;
    store.data.simMessage = `Added ignition at (${x}, ${y}). Review settings and click Rerun Simulation.`;
    store.data.tab = "controls";
    render();
  },

  // Side-by-side
  setSbsFlag(key, value) {
    store.data[key] = value;
    render();
  },
  setSbsSeed(seed) {
    store.data.sbsSeed = seed;
  },
  toggleSbsPlay() {
    const s = store.data;
    if (!s.sbsBaseline || !s.sbsOptimised) return;
    const maxIdx = Math.max(0, Math.min(s.sbsBaseline.frames.length, s.sbsOptimised.frames.length) - 1);
    if (!s.sbsPlaying && s.sbsFrameIdx >= maxIdx) s.sbsFrameIdx = 0;
    s.sbsPlaying = !s.sbsPlaying;
    syncSbsTimer();
    render();
  },
  setSbsFrame(idx) {
    if (!store.data.sbsBaseline || !store.data.sbsOptimised) return;
    const maxIdx = Math.max(0, Math.min(store.data.sbsBaseline.frames.length, store.data.sbsOptimised.frames.length) - 1);
    store.data.sbsFrameIdx = Math.max(0, Math.min(maxIdx, idx));
    const screenRoot = appRoot.querySelector("#screen-root");
    if (store.data.tab === "side-by-side" && screenRoot?.querySelector("#sbs-canvas-base")) {
      syncSideBySideDom(screenRoot, store.data);
    } else {
      render();
    }
  },
  stepSbsFrame(delta) {
    store.data.sbsPlaying = false;
    syncSbsTimer();
    actions.setSbsFrame(store.data.sbsFrameIdx + delta);
  },
  setSbsSpeed(sp) {
    store.data.sbsSpeed = sp;
    syncSbsTimer();
    render();
  },
  async loadInitialPair() {
    const runs = store.data.runs;
    const baseRun =
      runs.find((r) => r.run_id === "real__baseline_greedy") ||
      runs.find((r) => r.run_id === "testworld__baseline_greedy") ||
      runs.find((r) => r.scenario === "baseline_greedy");
    const optRun =
      runs.find((r) => r.run_id === "real__optimised") ||
      runs.find((r) => r.run_id === "testworld__optimised") ||
      runs.find((r) => r.scenario === "optimised");
    if (baseRun && optRun && baseRun.seed === optRun.seed) {
      try {
        const [b, o] = await Promise.all([api.getReplay(baseRun.run_id), api.getReplay(optRun.run_id)]);
        store.data.sbsBaseline = b;
        store.data.sbsOptimised = o;
        store.data.sbsSeed = b.meta?.seed ?? 0;
        store.data.sbsFrameIdx = 0;
        render();
        return;
      } catch {
        // fall through to simulate pair
      }
    }
    await actions.runSbsPair();
  },
  async runSbsPair(overridesOverride = null) {
    store.data.sbsLoading = true;
    store.data.error = null;
    render();
    try {
      const pair = await api.simulatePair({
        seed: store.data.sbsSeed,
        overrides: overridesOverride || buildOverridesFromControls(),
        save: true,
      });
      store.data.sbsBaseline = pair.baseline_greedy;
      store.data.sbsOptimised = pair.optimised;
      store.data.sbsFrameIdx = 0;
      store.data.sbsPlaying = false;
      await actions.refreshRuns();
    } catch (err) {
      store.data.error = `Matched pair simulation failed: ${err.message}`;
    } finally {
      store.data.sbsLoading = false;
      render();
    }
  },

  // Results
  async loadResults(run = null) {
    const targetRun = run || store.data.resultsRun || "real";
    store.data.resultsRun = targetRun;
    store.data.resultsLoading = true;
    render();
    try {
      store.data.results = await api.getResults(targetRun);
      if (store.data.results?.run) store.data.resultsRun = store.data.results.run;
    } catch (err) {
      store.data.error = `Failed to load results: ${err.message}`;
    } finally {
      store.data.resultsLoading = false;
      render();
    }
  },

  // Controls
  updateControl(key, val, rerender = false) {
    store.data.controls[key] = val;
    if (rerender) render();
  },
  stepUnitCount(type, delta) {
    const cur = store.data.controls.unit_counts[type] || 0;
    store.data.controls.unit_counts[type] = Math.max(0, Math.min(12, cur + delta));
    render();
  },
  toggleIgnition(x, y) {
    const list = store.data.controls.ignitions;
    const idx = list.findIndex(([ix, iy]) => ix === x && iy === y);
    if (idx >= 0) list.splice(idx, 1);
    else list.push([x, y]);
    render();
  },
  removeIgnition(idx) {
    store.data.controls.ignitions.splice(idx, 1);
    render();
  },
  async runFromControls() {
    store.data.simRunning = true;
    store.data.simMessage = null;
    store.data.error = null;
    render();
    try {
      const resp = await api.simulate({
        scenario: store.data.controls.scenario,
        seed: store.data.controls.seed,
        overrides: buildOverridesFromControls(),
        save: true,
      });
      await actions.refreshRuns();
      store.data.activeRunId = resp.run_id;
      store.data.replay = resp.replay;
      store.data.frameIdx = 0;
      store.data.playing = false;
      store.data.simMessage = `Saved ${resp.run_id} (burned ${resp.metrics.burned_area_ha} ha).`;
      store.data.tab = "live";
      syncLiveTimer();
    } catch (err) {
      store.data.error = `Simulation failed: ${err.message}`;
    } finally {
      store.data.simRunning = false;
      render();
    }
  },
  async runPairFromControls() {
    store.data.sbsSeed = store.data.controls.seed;
    store.data.simRunning = true;
    store.data.error = null;
    render();
    try {
      await actions.runSbsPair(buildOverridesFromControls());
      store.data.tab = "side-by-side";
    } finally {
      store.data.simRunning = false;
      render();
    }
  },

  // Data quality + Adaptive Data
  async loadCleaningReport() {
    store.data.cleaningLoading = true;
    render();
    try {
      const [cr, aq] = await Promise.all([
        api.getCleaningReport(),
        api.getAdaptionQuality().catch(() => ({ status: "unavailable" })),
      ]);
      store.data.cleaningReport = cr;
      store.data.adaptionQuality = aq;
    } catch (err) {
      store.data.error = `Failed to load cleaning report: ${err.message}`;
    } finally {
      store.data.cleaningLoading = false;
      render();
    }
  },
  setLocalCleaningReport(obj) {
    store.data.cleaningLocalOverride = obj;
    store.data.error = null;
    render();
  },

  // Copilot side panel
  toggleCopilot(force) {
    store.data.copilotOpen = typeof force === "boolean" ? force : !store.data.copilotOpen;
    if (store.data.copilotOpen && !store.data.copilotSitrep && !store.data.copilotSitrepLoading) {
      actions.fetchSitrep();
      return;
    }
    render();
  },
  async syncCopilotContext() {
    if (!store.data.activeRunId) return;
    try {
      await api.setCopilotContext(store.data.activeRunId, store.data.frameIdx);
    } catch {
      // non-fatal
    }
  },
  async fetchSitrep() {
    store.data.copilotSitrepLoading = true;
    render();
    try {
      await actions.syncCopilotContext();
      const res = await api.getSitrep();
      store.data.copilotSitrep = res.sitrep || "";
    } catch (err) {
      store.data.copilotSitrep = `SITREP unavailable: ${err.message}`;
    } finally {
      store.data.copilotSitrepLoading = false;
      render();
    }
  },
  async askCopilot(question) {
    store.data.copilotMessages.push({ role: "user", text: question });
    store.data.copilotDraft = "";
    store.data.copilotAsking = true;
    render();
    try {
      await actions.syncCopilotContext();
      const res = await api.askCopilot(question);
      store.data.copilotMessages.push({
        role: "assistant",
        text: res.answer || "No response.",
        scenario_metrics: res.scenario_metrics || null,
        current_metrics: res.current_metrics || null,
      });
    } catch (err) {
      store.data.copilotMessages.push({
        role: "assistant",
        text: `Copilot request failed: ${err.message}`,
      });
    } finally {
      store.data.copilotAsking = false;
      render();
    }
  },
};

function renderHeader() {
  const s = store.data;
  return `
    <header class="topbar">
      <div class="brand">
        <div class="brand-mark" aria-hidden="true">
          <svg viewBox="0 0 24 24" fill="none">
            <path d="M12 2.5C12.2 6.8 17.5 8.5 17.5 14a5.5 5.5 0 1 1-11 0c0-2.4 1.1-4.3 2.5-5.7-.1 1.6.7 2.5 1.8 2.8-.6-3.2.1-6.2 1.2-8.6Z" fill="#f97316"/>
          </svg>
        </div>
        <div>
          <span class="brand-name">FIRELINE</span>
          <span class="brand-sub">Ops Console</span>
        </div>
      </div>

      <nav class="nav-tabs" aria-label="Primary navigation">
        ${TABS.map((t) => `
          <button class="nav-tab ${s.tab === t.id ? "active" : ""}" data-tab="${t.id}">
            ${t.label}
          </button>
        `).join("")}
      </nav>

      <div class="topbar-status">
        <button class="btn btn-sm ${s.copilotOpen ? "btn-active" : ""}" id="btn-toggle-copilot">Copilot</button>
        <span class="status-pill">
          <span class="dot ${s.apiOnline ? "ok" : "warn"}"></span>
          ${s.apiOnline ? "Offline Local API" : "API Unavailable"}
        </span>
        <span class="status-pill">${s.runs.length} runs</span>
      </div>
    </header>
  `;
}

function render() {
  const s = store.data;
  appRoot.innerHTML = `
    ${renderHeader()}
    <main class="main-content">
      ${s.error ? `
        <div class="notice-banner warn">
          <span>${escapeHtml(s.error)}</span>
          <button class="btn btn-sm" id="btn-dismiss-err">Dismiss</button>
        </div>
      ` : ""}
      <div id="screen-root"></div>
    </main>
    ${renderCopilotDrawer(s)}
  `;

  appRoot.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => actions.setTab(btn.dataset.tab));
  });
  appRoot.querySelector("#btn-toggle-copilot")?.addEventListener("click", () => actions.toggleCopilot());
  appRoot.querySelector("#btn-dismiss-err")?.addEventListener("click", () => actions.setError(null));
  bindCopilotDrawer(appRoot, s, actions);

  const screenRoot = appRoot.querySelector("#screen-root");
  if (s.tab === "live") renderLiveReplayScreen(screenRoot, s, actions);
  else if (s.tab === "side-by-side") renderSideBySideScreen(screenRoot, s, actions);
  else if (s.tab === "results") renderResultsScreen(screenRoot, s, actions);
  else if (s.tab === "controls") renderControlsScreen(screenRoot, s, actions);
  else if (s.tab === "data-quality") renderDataQualityScreen(screenRoot, s, actions);
}

async function bootstrap() {
  render();
  try {
    const h = await api.health();
    store.data.health = h;
    store.data.apiOnline = true;
    await actions.refreshRuns();
    const preferred =
      store.data.runs.find((r) => r.run_id === "real__optimised") ||
      store.data.runs.find((r) => r.run_id === "real") ||
      store.data.runs.find((r) => r.run_id === "testworld__optimised") ||
      store.data.runs.find((r) => r.run_id === "testworld") ||
      store.data.runs[0];
    if (preferred) {
      await actions.loadRun(preferred.run_id);
    } else {
      // Auto-generate one initial replay if runs/ is empty
      const sim = await api.simulate({ scenario: "optimised", seed: 0, overrides: {}, save: true });
      await actions.refreshRuns();
      store.data.activeRunId = sim.run_id;
      store.data.replay = sim.replay;
      render();
    }
  } catch (err) {
    store.data.apiOnline = false;
    store.data.error = `Could not reach FIRELINE API (${err.message}). Start it with: python -m fireline.api --serve`;
    render();
  }
  startPulseLoop();
}

// Keyboard shortcuts for projector demos
window.addEventListener("keydown", (ev) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
  if (store.data.tab === "live") {
    if (ev.code === "Space") {
      ev.preventDefault();
      actions.togglePlay();
    } else if (ev.code === "ArrowRight") {
      ev.preventDefault();
      actions.stepFrame(1);
    } else if (ev.code === "ArrowLeft") {
      ev.preventDefault();
      actions.stepFrame(-1);
    }
  } else if (store.data.tab === "side-by-side") {
    if (ev.code === "Space") {
      ev.preventDefault();
      actions.toggleSbsPlay();
    } else if (ev.code === "ArrowRight") {
      ev.preventDefault();
      actions.stepSbsFrame(1);
    } else if (ev.code === "ArrowLeft") {
      ev.preventDefault();
      actions.stepSbsFrame(-1);
    }
  }
});

window.addEventListener("beforeunload", stopPlaybackTimers);
bootstrap();
