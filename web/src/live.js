/* Live tab: hero map + right rail (metrics, units, copilot). */
const LiveView = {
  mount(root) {
    root.innerHTML = '<div class="live' + (SCN.open ? " dr-open" : "") + '"><div id="drawer-slot">' + (SCN.open ? drawerHtml() : "") + '</div><div class="map-col"><div class="map-wrap" id="map-wrap"><canvas id="map"></canvas>' +
      '<div class="ov tl" id="ov-counts"></div><div class="ov tc" id="ov-whatif"></div><div class="ov tr" id="ov-wind"></div>' +
      '<div class="ov bl legend"><div><i class="sw" style="background:#FF6A1A"></i>Burning</div><div><i class="sw" style="background:#2A2522;border:1px solid #555"></i>Burnt</div>' +
      '<div><i class="sw" style="background:#3FD0E0"></i>Firebreak / wet line</div><div><i class="sw" style="background:#2c4a68"></i>Water</div><div><i class="sw" style="background:#F0B429"></i>Risk overlay</div></div>' +
      '<div class="ov br" id="ov-scale"><div class="scalebar" id="scalebar"></div><div>1 km</div></div></div>' +
      '<div class="map-tools"><button class="btn sm' + (SCN.open ? " primary" : "") + '" id="btn-builder">Scenario builder</button><label class="chk"><input type="checkbox" id="risk-toggle"> Risk overlay</label><label class="chk" id="arr-wrap" style="display:none"><input type="checkbox" id="arr-toggle"> Arrival-time overlay</label><span class="muted" id="map-sub"></span></div></div>' +
      '<div class="rail"><section class="panel"><div class="panel-h"><h2>Live metrics</h2><span class="muted" id="m-sub"></span></div><div class="cards" id="m-cards"></div></section>' +
      '<section class="panel units"><div class="panel-h"><h2>Units</h2></div><div id="u-rows"></div></section>' + copilotHtml() + "</div></div>";
    const rt = document.getElementById("risk-toggle");
    rt.checked = S.showRisk;
    rt.addEventListener("change", () => { S.showRisk = rt.checked; LiveView.update(); });
    document.getElementById("arr-toggle").addEventListener("change", (e) => { S.showArrival = e.target.checked; LiveView.update(); });
    copilotBind(); scnBind();
    const cv = document.getElementById("map");
    cv.addEventListener("click", scnMapClick); cv.addEventListener("dblclick", scnMapDbl);
    cv.addEventListener("mousedown", scnMapDown); cv.addEventListener("mousemove", scnMapMove); window.addEventListener("mouseup", scnMapUp);
    document.getElementById("btn-builder").addEventListener("click", () => { SCN.open = !SCN.open; if (!SCN.open) { SCN.tool = null; SCN.draft = []; } scnRefresh(); });
    LiveView.update(true);
  },
  update(full) {
    const rp = activeReplay();
    if (!rp) return;
    const fr = rp.frames[S.fi];
    renderMap(document.getElementById("map"), { replay: rp, fi: S.fi, showRisk: S.showRisk, showArrival: !!S.showArrival, builder: SCN.open || SCN.whatIf || SCN.ign.length || SCN.polys.length || SCN.lines.length ? scnBuilderView() : null, pulse: performance.now() / 1000 });
    if (rp._riskMax === undefined) {
      let mx = 0;
      for (const row of (fr.risk || rp.grid_static.ignition_prob || [])) for (const v of row) if (v > mx) mx = v;
      rp._riskMax = mx;
      const rt = document.getElementById("risk-toggle");
      rt.disabled = mx <= 0; rt.parentElement.title = mx <= 0 ? "This replay carries no risk values" : "";
      rt.parentElement.lastChild.textContent = mx <= 0 ? " Risk overlay (no risk values in this replay)" : " Risk overlay";
    }
    document.getElementById("arr-wrap").style.display = rp.grid_static.arrival ? "" : "none"; /* hook: appears once the backend ships grid_static.arrival */
    const c = fireCounts(fr);
    document.getElementById("ov-counts").innerHTML = '<b>' + clock(fr.t) + "</b> \u00B7 " + c.burning + " burning \u00B7 " + num(c.burning + c.burnt, 0) + " ha affected";
    const wf = document.getElementById("ov-whatif");
    wf.style.display = SCN.whatIf ? "" : "none";
    wf.innerHTML = SCN.whatIf ? "<b>WHAT-IF RUN</b> \u00B7 not the stored run" : "";
    const w = windAt(rp, S.fi, runWeather(S.runId));
    document.getElementById("ov-wind").innerHTML = w ? windSvg(w.dir) + '<div><b>' + num(w.speed, 1) + " m/s</b><br>from " + compass(w.dir) + " " + Math.round(w.dir) + "\u00B0</div>" : "";
    const sb = document.getElementById("scalebar");
    sb.style.width = (10 / (rp.grid_static.n || 64)) * document.getElementById("map").getBoundingClientRect().width + "px";
    if (full || S.fi === 0 || !LiveView._cards) {
      const meta = S.runs.find((r) => r.run_id === S.runId);
      const gr = S.replays[(runEntry("baseline_greedy", runWeather(S.runId)) || {}).run_id];
      const isBase = rp.meta.scenario === "baseline_greedy";
      const sg = SCN.whatIf && SCN.set && SCN.set.baseline_greedy && S.replays[SCN.set.baseline_greedy];
      const st = SCN.whatIf && S.replays[SCN.storedId];
      document.getElementById("m-cards").innerHTML = sg ? metricCards(rp.metrics, sg.metrics, rp.meta.scenario === "baseline_greedy") : st ? metricCards(rp.metrics, st.metrics, false, "stored") : metricCards(rp.metrics, gr && gr.metrics, isBase);
      document.getElementById("m-sub").textContent = (SCN.whatIf ? "what-if, live preview" : "final") + ", seed " + rp.meta.seed + " \u00B7 " + (SCEN[rp.meta.scenario] || rp.meta.scenario);
      document.getElementById("map-sub").textContent = (meta && meta.weather_mode === "wind_shift" ? "Wind-shift scenario" : "Steady wind") + " \u00B7 64\u00D764 \u00B7 100 m cells \u00B7 10 min steps";
      LiveView._cards = true;
    }
    const ids = rp.frames[0].units.map((u) => u.id);
    document.getElementById("u-rows").innerHTML = ids.map((id) => {
      const st = unitStatus(rp, id, S.fi);
      const u = st.u || rp.frames[0].units.find((q) => q.id === id);
      let busy = 0;
      for (let i = 0; i <= S.fi; i++) { const q = rp.frames[i].units.find((z) => z.id === id); if (q && q.action !== "idle") busy++; }
      const pct = Math.round((busy / (S.fi + 1)) * 100);
      const bar = st.status === "cooldown" ? Math.round(st.cool * 100) : st.status === "working" || st.status === "refill" ? 100 : pct;
      return '<div class="urow"><span class="ug">' + unitGlyphSvg(u.type) + '</span><span class="un">' + esc(id.replace(/_/g, " ")) + '</span><span class="us s-' + st.status + '">' + st.status + '</span>' +
        '<span class="ut">' + esc(st.task) + ' <span class="muted">(' + u.x + "," + u.y + ')</span></span><span class="pbar"><i style="width:' + bar + '%"></i></span></div>';
    }).join("");
  },
};
function unitGlyphSvg(type) {
  const sh = type === "ground_crew" ? '<circle cx="8" cy="8" r="5"/>' : type === "engine" ? '<rect x="3" y="3" width="10" height="10"/>'
    : type === "dozer" ? '<polygon points="8,1.5 14.5,8 8,14.5 1.5,8"/>' : '<polygon points="8,1.5 14,13 8,10 2,13"/>';
  return '<svg viewBox="0 0 16 16" width="16" height="16" fill="#fff" stroke="#0E1116" stroke-width="1.5" stroke-linejoin="round">' + sh + "</svg>";
}
