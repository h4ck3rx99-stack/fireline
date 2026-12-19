/* Data quality tab: cleaning report cards + Adaption quality scores. */
function sumVals(o) { return Object.values(o || {}).reduce((a, b) => a + (Number(b) || 0), 0); }
function cleaningTotals(c) {
  const t = c.terrain_cleaning || {}, w = c.weather_cleaning || {}, f = c.firms_cleaning || {};
  return {
    rowsIn: (t.raw_rows || 0) + (w.raw_rows || 0) + (f.raw_rows_total || 0),
    dups: (t.exact_duplicates_removed || 0) + (t.duplicate_cell_rows_removed || 0) + (w.exact_duplicate_rows_removed || 0) + (w.duplicate_timestamp_rows_collapsed || 0) +
      sumVals(f.exact_duplicate_rows_removed_per_file) + (f.exact_duplicates_removed_after_harmonization || 0) + (f.archive_preferred_over_nrt_duplicates_removed || 0) + (f.cross_satellite_duplicates_removed || 0),
    units: sumVals(w.unit_conversions),
    imputed: (t.spatial_elevation_cells_filled || 0) + sumVals(t.spatial_cells_filled_by_column) + sumVals(w.missing_values_before_impute) + sumVals(w.all_missing_cells_filled_with_default) + (f.missing_nrt_type_values_defaulted_to_vegetation || 0),
    clipped: sumVals(w.out_of_range_values_clipped) + (t.elevation_out_of_range_cells_clipped || 0) + sumVals(t.fraction_out_of_range_cells_clipped),
  };
}
function srcRow(name, rawIn, rowsOut, note) {
  return "<tr><td>" + name + '</td><td class="r">' + num(rawIn) + '</td><td class="r">' + num(rowsOut) + "</td><td>" + note + "</td></tr>";
}
function adaptionHtml() {
  const a = S.adaption || {};
  const ok = a.score_before !== null && a.score_before !== undefined && a.score_after !== null && a.score_after !== undefined;
  const bar = (label, v, cls) => '<div class="qrow"><span>' + label + '</span><span class="qbar"><i class="' + cls + '" style="width:' + Math.max(0, Math.min(100, Number(v) * (Number(v) <= 1 ? 100 : 1))) + '%"></i></span><b>' + num(v, 1) + "</b></div>";
  return '<section class="panel pad"><div class="panel-h"><h2>Adaption quality score</h2><span class="status-tag">' + esc(a.status || "unavailable") + "</span></div>" +
    (ok ? bar("Before" + (a.grade_before ? " (" + esc(a.grade_before) + ")" : ""), a.score_before, "before") + bar("After" + (a.grade_after ? " (" + esc(a.grade_after) + ")" : ""), a.score_after, "after") +
      '<div class="muted">' + (a.improvement_percent != null ? "Improvement " + num(a.improvement_percent, 1) + "%. " : "") + (a.row_count ? num(a.row_count) + " rows. " : "") + (a.source ? "Source: " + esc(a.source) + "." : "") + "</div>"
      : '<div class="muted">No Adaption scores yet (status: ' + esc(a.status || "unavailable") + "). Scores appear after the Adaptive Data step has run; cached results are used offline. The local cleaning report on this page is unaffected.</div>") + "</section>";
}
const QualityView = {
  mount(root) {
    const c = S.cleaning;
    if (!c) { root.innerHTML = '<div class="panel pad muted">No cleaning report found (runs/cleaning_report.json).</div>'; return; }
    const t = cleaningTotals(c), tc = c.terrain_cleaning || {}, wc = c.weather_cleaning || {}, fc = c.firms_cleaning || {};
    const card = (l, v, s) => '<div class="card"><div class="lbl">' + l + '</div><div class="big">' + num(v) + '</div><span class="delta flat">' + s + "</span></div>";
    root.innerHTML = '<div class="quality"><div class="cards four wide">' + card("Rows in", t.rowsIn, "terrain + weather + fire detections") + card("Duplicates removed", t.dups, "exact, per-cell, per-timestamp, cross-satellite") +
      card("Unit fixes", t.units, "km/h to m/s, local time to UTC") + card("Imputed values", t.imputed, "missing values filled, " + num(t.clipped) + " out-of-range clipped") + "</div>" +
      '<div class="q2"><section class="panel pad"><div class="panel-h"><h2>Per source</h2></div><table class="tbl"><thead><tr><th>Source</th><th class="r">Rows in</th><th class="r">Rows out</th><th>Notes</th></tr></thead><tbody>' +
      srcRow("Terrain grid", tc.raw_rows, tc.rows_after, "invalid row/col removed: " + num(tc.invalid_row_col_rows_removed)) +
      srcRow("Weather hourly", wc.raw_rows, wc.rows_after, esc(wc.source_file || "") + (wc.range_utc ? ", " + esc(String(wc.range_utc[0]).slice(0, 10)) + " to " + esc(String(wc.range_utc[1]).slice(0, 10)) : "")) +
      srcRow("Fire detections (FIRMS)", fc.raw_rows_total, fc.final_rows, "low-confidence removed: " + num(fc.low_confidence_detections_removed) + ", non-vegetation removed: " + num(fc.nonvegetation_type_detections_removed)) +
      "</tbody></table></section>" + adaptionHtml() + "</div></div>";
  },
  update() {},
};
