/* Shell: topbar, hash routing, playback loop, data bootstrap. */
const TABS = [["live", "Live"], ["compare", "Compare"], ["results", "Results"], ["quality", "Data quality"], ["blackout", "Blackout"]];
const VIEWS = { live: LiveView, compare: CompareView, results: ResultsView, quality: QualityView, blackout: BlackoutView };
const SCEN_OPTS = [["optimised", "steady"], ["baseline_greedy", "steady"], ["no_intervention", "steady"], ["optimised", "wind_shift"], ["baseline_greedy", "wind_shift"], ["no_intervention", "wind_shift"]];
const root = document.getElementById("app");
let timer = null, raf = null;

function nFrames() { const r = activeReplay(); return r ? r.frames.length : 1; }
function parseHash() {
  const [path, q] = (location.hash.replace(/^#/, "") || "live").split("?");
  const p = new URLSearchParams(q || "");
  return { tab: VIEWS[path] ? path : "live", p };
}
function topbarHtml() {
  return '<header class="topbar"><div class="brand">FIRELINE <span class="sep">\u00B7</span> <span class="loc">Nilgiris Sector 1</span></div>' +
    '<div class="ctl" id="ctl-live"><select id="sel-scen" aria-label="Scenario"></select><select id="sel-seed" aria-label="Seed"></select>' +
    '<button class="btn icon" id="btn-play" aria-label="Play or pause"></button><select id="sel-speed" aria-label="Speed">' +
    [1, 2, 4, 8].map((s) => '<option value="' + s + '">' + s + "\u00D7</option>").join("") + '</select></div>' +
    '<div class="scrub"><input type="range" id="scrub" min="0" max="0" value="0" aria-label="Timeline"><span class="clk" id="clk">T+00:00</span></div>' +
    '<div class="status"><span class="dot" id="dot"></span><span id="dot-t">Connecting</span></div></header>' +
    '<nav class="tabs">' + TABS.map(([id, l]) => '<a href="#' + id + '" data-t="' + id + '">' + l + "</a>").join("") + '</nav><main id="view"></main>';
}
function syncTopbar() {
  const rp = activeReplay();
  document.querySelectorAll(".tabs a").forEach((a) => a.classList.toggle("on", a.dataset.t === S.tab));
  document.getElementById("ctl-live").style.visibility = S.tab === "live" || S.tab === "compare" ? "visible" : "hidden";
  document.getElementById("sel-scen").style.display = S.tab === "live" ? "" : "none";
  document.querySelector(".scrub").style.visibility = S.tab === "blackout" ? "hidden" : "visible";
  const sc = document.getElementById("sel-scen");
  if (!sc.options.length) {
    sc.innerHTML = SCEN_OPTS.filter(([s, w]) => runEntry(s, w)).map(([s, w]) => '<option value="' + s + "|" + w + '">' + SCEN[s] + (w === "wind_shift" ? " \u00B7 wind shift" : "") + "</option>").join("");
    const seeds = [...new Set(S.runs.map((r) => r.seed))];
    document.getElementById("sel-seed").innerHTML = seeds.map((s) => '<option>Seed ' + s + "</option>").join("");
  }
  const re = S.runs.find((r) => r.run_id === "real_event" || r.folder === "real_event");
  if (re && !sc.querySelector("option[value='__re']")) sc.insertAdjacentHTML("beforeend", '<option value="__re">Real event replay</option>'); /* hook: runs/real_event/replay.json */
  const wo = sc.querySelector("option[value='__wi']"); if (wo) wo.remove();
  if (rp && typeof SCN !== "undefined" && SCN.whatIf) { sc.insertAdjacentHTML("beforeend", '<option value="__wi">What-if run</option>'); sc.value = "__wi"; }
  else if (rp && Array.isArray(rp.meta.observations)) sc.value = "__re";
  else if (rp) sc.value = rp.meta.scenario + "|" + runWeather(S.runId);
  document.getElementById("sel-speed").value = String(S.speed);
  const sr = document.getElementById("scrub"); sr.max = Math.max(0, nFrames() - 1); sr.value = S.fi;
  const t = rp ? rp.frames[Math.min(S.fi, rp.frames.length - 1)].t : 0;
  document.getElementById("clk").textContent = clock(t);
  document.getElementById("btn-play").innerHTML = S.playing ? '<svg viewBox="0 0 16 16" width="16" height="16"><rect x="3" y="2" width="3.5" height="12" fill="currentColor"/><rect x="9.5" y="2" width="3.5" height="12" fill="currentColor"/></svg>' : '<svg viewBox="0 0 16 16" width="16" height="16"><polygon points="3,1.5 14,8 3,14.5" fill="currentColor"/></svg>';
  document.getElementById("dot").className = "dot " + (S.online ? "ok" : "bad");
  document.getElementById("dot-t").textContent = S.online ? "Live \u00B7 local API" : "Offline \u00B7 API unreachable";
}
function frame() {
  syncTopbar();
  const v = VIEWS[S.tab]; if (v && v.update) v.update();
}
function setPlaying(on) {
  S.playing = on; clearInterval(timer);
  if (on) timer = setInterval(() => { if (S.fi >= nFrames() - 1) { S.playing = false; clearInterval(timer); } else S.fi++; frame(); }, Math.round(360 / S.speed));
  syncTopbar();
}
async function showTab(tab) {
  S.tab = tab;
  const view = document.getElementById("view");
  syncTopbar();
  await VIEWS[tab].mount(view);
  syncTopbar();
  if (tab === "live" && S.sitrep === null && S.online) copilotFetchSitrep();
}
async function selectRun(id) {
  await ensureReplay(id);
  if (Array.isArray(S.replays[id].meta.observations) && !S.eventMetrics) { try { S.eventMetrics = await api.getRunMetrics(id); } catch (e) { S.eventMetrics = null; } } S.runId = id; S.fi = Math.min(S.fi, S.replays[id].frames.length - 1);
  const g = runEntry("baseline_greedy", runWeather(id)); if (g) await ensureReplay(g.run_id);
  LiveView._cards = false;
}
function bind() {
  document.getElementById("btn-play").addEventListener("click", () => { if (!S.playing && S.fi >= nFrames() - 1) S.fi = 0; setPlaying(!S.playing); frame(); });
  document.getElementById("scrub").addEventListener("input", (e) => { S.fi = +e.target.value; frame(); });
  document.getElementById("sel-speed").addEventListener("change", (e) => { S.speed = +e.target.value; if (S.playing) setPlaying(true); });
  document.getElementById("sel-scen").addEventListener("change", async (e) => {
    if (e.target.value === "__wi") return;
    if (e.target.value === "__re") { const re = S.runs.find((r) => r.run_id === "real_event" || r.folder === "real_event"); if (re) { SCN.whatIf = null; SCN.set = null; await selectRun(re.run_id); await showTab("live"); } return; }
    const [s, w] = e.target.value.split("|"); SCN.whatIf = null; SCN.set = null; SCN.summary = null; const r = runEntry(s, w); S.weather = w;
    if (r) { await selectRun(r.run_id); S.sitrep = null; await showTab("live"); }
  });
  window.addEventListener("keydown", (e) => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement && document.activeElement.tagName)) return;
    if (e.code === "Space") { e.preventDefault(); document.getElementById("btn-play").click(); }
    else if (e.code === "ArrowRight") { setPlaying(false); S.fi = Math.min(nFrames() - 1, S.fi + 1); frame(); }
    else if (e.code === "ArrowLeft") { setPlaying(false); S.fi = Math.max(0, S.fi - 1); frame(); }
  });
  window.addEventListener("hashchange", () => { const h = parseHash(); if (h.tab !== S.tab) showTab(h.tab); });
  window.addEventListener("resize", () => frame());
  const loop = (ts) => { if (S.tab === "live" || S.tab === "compare") { if (!raf || ts - raf > 200) { raf = ts; const v = VIEWS[S.tab]; if (v.update && !S.playing) v.update(); } } requestAnimationFrame(loop); };
  requestAnimationFrame(loop);
}
async function boot() {
  root.innerHTML = topbarHtml();
  bind();
  const h = parseHash();
  S.tab = h.tab; syncTopbar();
  try {
    await api.health(); S.online = true;
    S.runs = (await api.listRuns()).runs || [];
    if (h.p.get("weather")) S.weather = h.p.get("weather");
    const want = h.p.get("runid") ? S.runs.find((r) => r.run_id === h.p.get("runid")) : h.p.get("scenario") === "real_event" ? S.runs.find((r) => r.run_id === "real_event") : runEntry(h.p.get("scenario") || "optimised", S.weather) || S.runs[0];
    if (want) { await selectRun(want.run_id); S.weather = runWeather(want.run_id); }
    if (h.p.get("t")) S.fi = Math.max(0, Math.min(nFrames() - 1, +h.p.get("t")));
    S.showRisk = h.p.get("risk") === "1";
    const [res, cl, aq] = await Promise.allSettled([api.getResults("real"), api.getCleaningReport(), api.getAdaptionQuality()]);
    S.results = res.status === "fulfilled" ? res.value : null;
    S.cleaning = cl.status === "fulfilled" ? (cl.value.report || (cl.value.terrain_cleaning ? cl.value : null)) : null;
    S.adaption = aq.status === "fulfilled" ? aq.value : { status: "unavailable" };
  } catch (e) { S.online = false; }
  if (h.p.get("scn") === "1") SCN.open = true;
  if (h.p.get("preset")) { scnSeed(); scnPreset(h.p.get("preset")); }
  if (h.p.get("ign")) SCN.ign = h.p.get("ign").split(";").map((q) => q.split(",").map(Number));
  if (h.p.get("nogo")) SCN.polys = [h.p.get("nogo").split(";").map((q) => q.split(",").map(Number))];
  if (h.p.get("cut")) SCN.lines = [h.p.get("cut").split(";").map((q) => q.split(",").map(Number))];
  if (h.p.get("layer")) S.layer = h.p.get("layer");
  if (h.p.get("strat")) SCN.strat = h.p.get("strat");
  await showTab(S.tab);
  if (h.p.get("run") === "1") { await scnRun(); setPlaying(false); S.fi = h.p.get("t") ? +h.p.get("t") : 0; frame(); }
  if (h.p.get("play") === "1") setPlaying(true);
}

window.__fl = { S, SCN, setPlaying, frame, scnOverrides }; /* debug/test hook */
boot();
