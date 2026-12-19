/* Compare tab: greedy vs optimised, synced playback, headline from results summary. */
function headlineHtml(weather) {
  const r = S.results && S.results[weather];
  if (!r || !r.paired_opt_minus_base) return '<div class="headline muted">Results summary not available. Run the pipeline to generate it.</div>';
  const p = r.paired_opt_minus_base, base = r.scenarios.baseline_greedy;
  const pct = (k) => (p[k].mean / base[k].mean) * 100;
  const sgn = (v, d) => (v < 0 ? "\u2212" : "+") + num(Math.abs(v), d);
  const ci = (k) => sgn((p[k].lo / base[k].mean) * 100, 0) + "% to " + sgn((p[k].hi / base[k].mean) * 100, 0) + "%";
  return '<div class="headline"><div class="hl-main"><span class="hl-n ' + (pct("burned_area_ha") < 0 ? "good" : "bad") + '">' + sgn(pct("burned_area_ha"), 0) + "%</span> burned area, " +
    '<span class="hl-n ' + (p.containment_time_min.mean < 0 ? "good" : "bad") + '">' + sgn(p.containment_time_min.mean, 0) + " min</span> containment " +
    '<span class="muted">(' + r.n_seeds + " seeds, 95% CI)</span></div>" +
    '<div class="muted">Optimised vs greedy, paired by seed. Burned area CI ' + ci("burned_area_ha") + "; containment CI " + sgn(p.containment_time_min.lo, 0) + " to " + sgn(p.containment_time_min.hi, 0) + " min.</div></div>";
}
const CompareView = {
  async mount(root) {
    root.innerHTML = '<div class="compare"><div id="cmp-head"></div><div class="cmp-tools"><div class="seg" id="cmp-weather">' +
      '<button data-w="steady">Steady wind</button><button data-w="wind_shift">Wind shift</button></div><span class="muted">Same seed and initial conditions. Playback is synced to the top bar. Cards show the single seed-0 replay; the headline is the paired mean over all seeds.</span></div>' +
      '<div class="cmp-grid">' + ["baseline_greedy", "optimised"].map((s) =>
        '<section class="panel cmp-col"><div class="panel-h"><h2>' + SCEN[s] + '</h2><span class="muted" id="c-clk-' + s + '"></span></div><div class="map-wrap sq"><canvas id="c-map-' + s + '"></canvas></div>' +
        '<div class="cards four" id="c-cards-' + s + '"></div></section>').join("") + "</div></div>";
    root.querySelectorAll("#cmp-weather button").forEach((b) => b.addEventListener("click", async () => { S.weather = b.dataset.w; await CompareView.load(); }));
    await CompareView.load();
  },
  async load() {
    const a = runEntry("baseline_greedy", S.weather), b = runEntry("optimised", S.weather);
    await Promise.all([ensureReplay(a && a.run_id), ensureReplay(b && b.run_id)]);
    CompareView.ids = { baseline_greedy: a && a.run_id, optimised: b && b.run_id };
    document.querySelectorAll("#cmp-weather button").forEach((x) => x.classList.toggle("on", x.dataset.w === S.weather));
    document.getElementById("cmp-head").innerHTML = headlineHtml(S.weather);
    const g = S.replays[CompareView.ids.baseline_greedy];
    for (const s of ["baseline_greedy", "optimised"]) {
      const rp = S.replays[CompareView.ids[s]];
      if (rp) document.getElementById("c-cards-" + s).innerHTML = metricCards(rp.metrics, g && g.metrics, s === "baseline_greedy");
    }
    CompareView.update();
  },
  update() {
    for (const s of ["baseline_greedy", "optimised"]) {
      const rp = S.replays[(CompareView.ids || {})[s]];
      const cv = document.getElementById("c-map-" + s);
      if (!rp || !cv) continue;
      const fi = Math.min(S.fi, rp.frames.length - 1);
      renderMap(cv, { replay: rp, fi, showRisk: false, pulse: performance.now() / 1000 });
      const c = fireCounts(rp.frames[fi]);
      document.getElementById("c-clk-" + s).textContent = clock(rp.frames[fi].t) + " \u00B7 " + num(c.burning + c.burnt, 0) + " ha affected";
    }
  },
};
