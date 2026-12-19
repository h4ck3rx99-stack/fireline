/* Results tab: grouped bars with 95% CI whiskers + table. */
const RES_SCEN = [["no_intervention", "No intervention", "#484F58"], ["baseline_greedy", "Greedy baseline", "#8B949E"], ["optimised", "Optimised", "#FF6A1A"]];
const RES_METRICS = [["burned_area_ha", "Burned area (ha)", 0], ["containment_time_min", "Containment time (min)", 0], ["resources_used", "Resources used", 0], ["total_travel_km", "Travel (km)", 1]];

function niceMax(v) {
  const p = Math.pow(10, Math.floor(Math.log10(v || 1))); const f = v / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p;
}
function barChart(key, title, d) {
  const W = 460, H = 270, L = 52, R = 8, T = 12, B = 54;
  const groups = [["steady", "Steady wind"], ["wind_shift", "Wind shift"]];
  let mx = 0;
  for (const [g] of groups) for (const [s] of RES_SCEN) { const x = S.results[g] && S.results[g].scenarios[s] && S.results[g].scenarios[s][key]; if (x) mx = Math.max(mx, x.hi); }
  mx = niceMax(mx);
  const y = (v) => T + (H - T - B) * (1 - v / mx);
  let svg = '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="' + esc(title) + '">';
  for (let i = 0; i <= 4; i++) {
    const v = (mx * i) / 4;
    svg += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + y(v) + '" y2="' + y(v) + '" stroke="#262C36"/><text x="' + (L - 6) + '" y="' + (y(v) + 4) + '" text-anchor="end" fill="#8B949E" font-size="12">' + num(v, mx < 10 ? 1 : 0) + "</text>";
  }
  const gw = (W - L - R) / groups.length, bw = Math.min(40, (gw - 24) / 3);
  groups.forEach(([g, gl], gi) => {
    const x0 = L + gi * gw + (gw - bw * 3 - 8) / 2;
    RES_SCEN.forEach(([s, , col], si) => {
      const m = S.results[g] && S.results[g].scenarios[s] && S.results[g].scenarios[s][key];
      if (!m) return;
      const x = x0 + si * (bw + 4), cx = x + bw / 2;
      svg += '<rect x="' + x + '" y="' + y(m.mean) + '" width="' + bw + '" height="' + Math.max(0, y(0) - y(m.mean)) + '" fill="' + col + '" rx="2"><title>' + SCEN[s] + ": " + num(m.mean, d) + " [" + num(m.lo, d) + ", " + num(m.hi, d) + "]</title></rect>";
      svg += '<line x1="' + cx + '" x2="' + cx + '" y1="' + y(Math.max(0, m.lo)) + '" y2="' + y(m.hi) + '" stroke="#E6E8EB" stroke-width="1.5"/>' +
        '<line x1="' + (cx - 5) + '" x2="' + (cx + 5) + '" y1="' + y(m.hi) + '" y2="' + y(m.hi) + '" stroke="#E6E8EB" stroke-width="1.5"/>' +
        '<line x1="' + (cx - 5) + '" x2="' + (cx + 5) + '" y1="' + y(Math.max(0, m.lo)) + '" y2="' + y(Math.max(0, m.lo)) + '" stroke="#E6E8EB" stroke-width="1.5"/>';
    });
    svg += '<text x="' + (L + gi * gw + gw / 2) + '" y="' + (H - 12) + '" text-anchor="middle" fill="#E6E8EB" font-size="14">' + gl + "</text>";
  });
  return svg + "</svg>";
}
function resultsTable() {
  let h = '<table class="tbl"><thead><tr><th>Metric</th><th>Wind</th>' + RES_SCEN.map((s) => '<th class="r">' + s[1] + "</th>").join("") + '<th class="r">Paired opt \u2212 greedy [95% CI]</th></tr></thead><tbody>';
  for (const [k, label, d] of RES_METRICS) {
    for (const [g, gl] of [["steady", "Steady"], ["wind_shift", "Shift"]]) {
      const r = S.results[g]; if (!r) continue;
      const p = r.paired_opt_minus_base && r.paired_opt_minus_base[k];
      const sig = p && (p.lo > 0 || p.hi < 0);
      h += "<tr><td>" + label + "</td><td>" + gl + "</td>" + RES_SCEN.map(([s]) => {
        const m = r.scenarios[s][k]; return '<td class="r">' + num(m.mean, d) + ' <span class="muted">\u00B1' + num((m.hi - m.lo) / 2, d) + "</span></td>";
      }).join("") + '<td class="r">' + (p ? num(p.mean, d) + ' <span class="muted">[' + num(p.lo, d) + ", " + num(p.hi, d) + "]</span>" + (sig ? ' <b class="sig">sig.</b>' : "") : "\u2014") + "</td></tr>";
    }
  }
  return h + "</tbody></table>";
}
const ResultsView = {
  mount(root) {
    if (!S.results) { root.innerHTML = '<div class="panel pad muted">No results summary found. Run the pipeline to create runs/&lt;run&gt;/summary_steady.json.</div>'; return; }
    const ns = (S.results.steady || {}).n_seeds, nw = (S.results.wind_shift || {}).n_seeds;
    root.innerHTML = '<div class="results"><div class="panel pad"><div class="panel-h"><h2>Mean with 95% CI whiskers</h2><span class="muted">' + ns + " seeds steady, " + nw + " seeds wind shift. Lower is better.</span></div>" +
      '<div class="rlegend">' + RES_SCEN.map((s) => '<span><i class="sw" style="background:' + s[2] + '"></i>' + s[1] + "</span>").join("") + "</div>" +
      '<div class="charts">' + RES_METRICS.map(([k, t, d]) => '<div><div class="ct">' + t + "</div>" + barChart(k, t, d) + "</div>").join("") + "</div></div>" +
      '<div class="panel pad"><div class="panel-h"><h2>All metrics</h2><span class="muted">mean \u00B1 half-width of 95% CI</span></div>' + resultsTable() + "</div></div>";
  },
  update() {},
};
