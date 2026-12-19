const INITIAL_STATE = {
  tab: "live",
  apiOnline: false,
  health: null,
  runs: [],
  activeRunId: null,
  replay: null,
  frameIdx: 0,
  playing: false,
  speed: 2,
  showRisk: false,
  showTrails: true,
  showFuelTint: true,
  showGridlines: false,
  clickIgniteMode: false,
  hoveredCell: null,

  // Side-by-side
  sbsBaseline: null,
  sbsOptimised: null,
  sbsSeed: 0,
  sbsFrameIdx: 0,
  sbsPlaying: false,
  sbsSpeed: 2,
  sbsShowRisk: false,
  sbsShowTrails: true,
  sbsLoading: false,

  // Results
  results: null,
  resultsLoading: false,

  // Controls
  controls: {
    scenario: "optimised",
    seed: 0,
    n_steps: 72,
    wind_speed_ms: 5.5,
    wind_dir_deg: 270,
    temp_c: 24,
    rh_pct: 35,
    enable_shift: true,
    shift_at_step: 36,
    shift_dir_deg: 45,
    shift_speed_ms: 7.5,
    ignitions: [[28, 30]],
    unit_counts: {
      ground_crew: 2,
      engine: 2,
      dozer: 1,
      air_tanker: 1,
    },
  },
  simRunning: false,
  simMessage: null,

  // Data quality
  cleaningReport: null,
  cleaningLoading: false,
  cleaningLocalOverride: null,
  showRawJson: false,

  // Global notice / errors
  error: null,
};

export const store = {
  data: structuredClone(INITIAL_STATE),
  listeners: new Set(),
  subscribe(fn) {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  },
  emit(reason = "update") {
    for (const fn of this.listeners) fn(this.data, reason);
  },
  set(patch, reason = "update") {
    Object.assign(this.data, patch);
    this.emit(reason);
  },
};
