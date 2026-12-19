/* Copilot panel (rail). SITREP + what-if, via existing /copilot endpoints. */
function copilotHtml() {
  return '<section class="panel copilot"><div class="panel-h"><h2>Copilot</h2><button class="btn sm" id="cp-refresh">Refresh SITREP</button></div>' +
    '<div class="sitrep" id="cp-sitrep"></div><div class="thread" id="cp-thread"></div>' +
    '<form class="ask" id="cp-form"><input id="cp-q" type="text" autocomplete="off" placeholder="What if we add a second dozer?" /><button class="btn sm primary" type="submit">Ask</button></form></section>';
}
const SRC_LABEL = { online: "Adaption online", offline_commander: "offline commander (Adaption-trained)", cache: "cached", template: "offline template" };
function srcBadge(src) { return SRC_LABEL[src] ? '<span class="src-badge" title="source: ' + esc(src) + '">' + SRC_LABEL[src] + "</span>" : ""; }
function copilotRender() {
  const sr = document.getElementById("cp-sitrep");
  if (!sr) return;
  const t = activeReplay() ? clock(activeReplay().frames[S.fi].t) : "";
  sr.innerHTML = S.sitrepBusy ? '<div class="muted">Generating SITREP\u2026</div>'
    : S.sitrep ? '<div class="stamp"><span>SITREP \u00B7 ' + esc(S.sitrepAt || t) + "</span>" + srcBadge(S.sitrepSource) + "</div><div>" + esc(S.sitrep) + "</div>"
    : '<div class="muted">No SITREP yet. Press Refresh SITREP.</div>';
  const th = document.getElementById("cp-thread");
  th.innerHTML = S.thread.map((m) => '<div class="msg ' + m.role + '">' + esc(m.text) + (m.role === "assistant" ? srcBadge(m.source) : "") + "</div>").join("") + (S.asking ? '<div class="msg assistant muted">Thinking\u2026</div>' : "");
  th.scrollTop = th.scrollHeight;
}
async function copilotSync(fi) {
  if (S.runId) { try { await api.setCopilotContext(S.runId, fi === undefined ? S.fi : fi, SCN.whatIf ? scnOverrides() : null); } catch (e) { /* non-fatal */ } }
}
async function copilotFetchSitrep() {
  S.sitrepBusy = true; copilotRender();
  /* frame/run the SITREP is generated for, captured before any await (playback keeps advancing) */
  const fi = S.fi, rp = activeReplay(), tag = SCN.whatIf ? " \u00B7 what-if" : "";
  const frameT = rp ? rp.frames[Math.min(fi, rp.frames.length - 1)].t : 0;
  try {
    await copilotSync(fi);
    const r = await api.getSitrep();
    S.sitrep = r.sitrep || "";
    S.sitrepSource = r.source || null;
    S.sitrepAt = clock(frameT) + tag + " \u00B7 " + new Date().toLocaleTimeString("en-GB");
  } catch (e) {
    S.sitrep = "SITREP unavailable (" + e.message + "). Core simulation is unaffected.";
    S.sitrepAt = null; S.sitrepSource = null;
  }
  S.sitrepBusy = false; copilotRender();
}
async function copilotAsk(q) {
  S.thread.push({ role: "user", text: q }); S.asking = true; copilotRender();
  try {
    await copilotSync();
    const r = await api.askCopilot(q);
    let txt = r.answer || "No response.";
    const m = r.scenario_metrics;
    if (m) txt += "\n\nWhat-if: " + num(m.burned_area_ha, 0) + " ha burned, containment " + num(m.containment_time_min, 0) + " min, " + num(m.resources_used, 0) + " resources.";
    S.thread.push({ role: "assistant", text: txt, source: r.source || null });
  } catch (e) {
    S.thread.push({ role: "assistant", text: "Copilot unavailable: " + e.message });
  }
  S.asking = false; copilotRender();
}
function copilotBind() {
  document.getElementById("cp-refresh").addEventListener("click", copilotFetchSitrep);
  document.getElementById("cp-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const i = document.getElementById("cp-q"); const q = i.value.trim();
    if (q) { i.value = ""; copilotAsk(q); }
  });
  copilotRender();
}
