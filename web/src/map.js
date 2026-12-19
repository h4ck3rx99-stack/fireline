/* Map renderer: hillshade + 50 m contours (cached), fire state, risk overlay, units. */
const MAP_STATIC = new WeakMap();

function mapClamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }

function buildTerrain(gs) {
  const n = gs.n || 64, elev = gs.elevation_m, fc = gs.fuel_class, cellM = gs.cell_m || 100;
  const off = document.createElement("canvas");
  off.width = n; off.height = n;
  const ctx = off.getContext("2d");
  const img = ctx.createImageData(n, n);
  const az = (315 * Math.PI) / 180, zen = Math.PI / 2 - (40 * Math.PI) / 180;
  const S = (r, c) => elev[mapClamp(r, 0, n - 1)][mapClamp(c, 0, n - 1)];
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const a = S(r - 1, c - 1), b = S(r - 1, c), cc = S(r - 1, c + 1);
      const d = S(r, c - 1), f = S(r, c + 1);
      const g = S(r + 1, c - 1), h = S(r + 1, c), i = S(r + 1, c + 1);
      const dx = ((cc + 2 * f + i) - (a + 2 * d + g)) / (8 * cellM);
      const dy = ((g + 2 * h + i) - (a + 2 * b + cc)) / (8 * cellM);
      const slope = Math.atan(2.2 * Math.hypot(dx, dy));
      const asp = Math.atan2(dy, -dx);
      let hs = Math.cos(zen) * Math.cos(slope) + Math.sin(zen) * Math.sin(slope) * Math.cos(az - asp);
      hs = mapClamp(hs, 0, 1);
      const v = Math.round(70 + 95 * hs);
      const k = (r * n + c) * 4;
      const water = !gs.burnable[r][c] && fc && fc[r][c] === 0;
      if (water) {
        px(img.data, k, 44 + 0.25 * v, 72 + 0.35 * v, 104 + 0.4 * v);
      } else if (!gs.burnable[r][c]) {
        px(img.data, k, 0.55 * v, 0.55 * v, 0.58 * v);
      } else {
        px(img.data, k, v, v, v);
      }
    }
  }
  ctx.putImageData(img, 0, 0);
  return off;
}
function px(d, k, r, g, b) { d[k] = r; d[k + 1] = g; d[k + 2] = b; d[k + 3] = 255; }

function drawContours(ctx, gs, cell) {
  const n = gs.n || 64, e = gs.elevation_m;
  let lo = Infinity, hi = -Infinity;
  for (const row of e) for (const v of row) { if (v < lo) lo = v; if (v > hi) hi = v; }
  ctx.lineWidth = 0.7;
  for (let lv = Math.ceil(lo / 50) * 50; lv <= hi; lv += 50) {
    ctx.strokeStyle = lv % 100 === 0 ? "rgba(255,255,255,0.20)" : "rgba(255,255,255,0.11)";
    ctx.beginPath();
    for (let r = 0; r < n - 1; r++) {
      for (let c = 0; c < n - 1; c++) {
        const v = [e[r][c], e[r][c + 1], e[r + 1][c + 1], e[r + 1][c]]; // tl tr br bl
        const pts = [];
        const edge = (a, b, ax, ay, bx, by) => {
          if ((v[a] < lv) !== (v[b] < lv)) {
            const t = (lv - v[a]) / (v[b] - v[a]);
            pts.push([(c + 0.5 + ax + (bx - ax) * t) * cell, (r + 0.5 + ay + (by - ay) * t) * cell]);
          }
        };
        edge(0, 1, 0, 0, 1, 0); edge(1, 2, 1, 0, 1, 1); edge(3, 2, 0, 1, 1, 1); edge(0, 3, 0, 0, 0, 1);
        if (pts.length === 2) { ctx.moveTo(pts[0][0], pts[0][1]); ctx.lineTo(pts[1][0], pts[1][1]); }
        else if (pts.length === 4) { ctx.moveTo(pts[0][0], pts[0][1]); ctx.lineTo(pts[1][0], pts[1][1]); ctx.moveTo(pts[2][0], pts[2][1]); ctx.lineTo(pts[3][0], pts[3][1]); }
      }
    }
    ctx.stroke();
  }
}

function staticLayer(gs, size) {
  let ent = MAP_STATIC.get(gs);
  if (!ent) { ent = { terrain: buildTerrain(gs), byKey: {} }; MAP_STATIC.set(gs, ent); }
  if (!ent.byKey[size]) {
    const cv = document.createElement("canvas");
    cv.width = size; cv.height = size;
    const x = cv.getContext("2d");
    x.imageSmoothingEnabled = true;
    x.drawImage(ent.terrain, 0, 0, size, size);
    drawContours(x, gs, size / (gs.n || 64));
    ent.byKey[size] = cv;
  }
  return ent.byKey[size];
}

/* Unit status derived from the action stream (the replay has no cooldown field). */
const UNIT_COOLDOWN_STEPS = 3;
function unitStatus(replay, id, fi) {
  const f = replay.frames[fi];
  const u = f.units.find((q) => q.id === id);
  if (!u) return { status: "idle", cool: 0, task: "" };
  if (u.action === "move") return { status: "moving", cool: 0, task: "Repositioning", u };
  if (u.action === "refill") return { status: "refill", cool: 0, task: "Refilling", u };
  if (u.action && u.action !== "idle") return { status: "working", cool: 0, task: ACTION_TEXT[u.action] || u.action, u };
  for (let k = 1; k <= UNIT_COOLDOWN_STEPS && fi - k >= 0; k++) {
    const p = replay.frames[fi - k].units.find((q) => q.id === id);
    if (p && p.action && p.action !== "idle" && p.action !== "move") {
      return { status: "cooldown", cool: 1 - k / (UNIT_COOLDOWN_STEPS + 1), task: "After " + (ACTION_TEXT[p.action] || p.action).toLowerCase(), u };
    }
  }
  return { status: "idle", cool: 0, task: "Standing by", u };
}
const ACTION_TEXT = { direct_attack: "Direct attack", firebreak: "Cutting firebreak", wet_line: "Wet line", refill: "Refilling" };

function glyph(ctx, type, x, y, s) {
  ctx.save();
  ctx.translate(x, y);
  ctx.lineJoin = "round";
  ctx.beginPath();
  if (type === "ground_crew") ctx.arc(0, 0, s * 0.5, 0, 6.2832);
  else if (type === "engine") ctx.rect(-s * 0.46, -s * 0.46, s * 0.92, s * 0.92);
  else if (type === "dozer") { ctx.moveTo(0, -s * 0.62); ctx.lineTo(s * 0.62, 0); ctx.lineTo(0, s * 0.62); ctx.lineTo(-s * 0.62, 0); ctx.closePath(); }
  else { ctx.moveTo(0, -s * 0.62); ctx.lineTo(s * 0.58, s * 0.5); ctx.lineTo(0, s * 0.2); ctx.lineTo(-s * 0.58, s * 0.5); ctx.closePath(); }
  ctx.lineWidth = 3; ctx.strokeStyle = "#0E1116"; ctx.stroke();
  ctx.fillStyle = "#FFFFFF"; ctx.fill();
  ctx.restore();
}

function renderMap(canvas, o) {
  const { replay, fi, showRisk, pulse = 0 } = o;
  const gs = replay && replay.grid_static;
  if (!canvas || !gs) return;
  const css = Math.max(200, Math.round(canvas.getBoundingClientRect().width || 512));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const size = Math.round(css * dpr);
  if (canvas.width !== size) { canvas.width = size; canvas.height = size; }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.drawImage(staticLayer(gs, size), 0, 0);
  ctx.scale(dpr, dpr);
  const n = gs.n || 64, cell = css / n;
  const frame = replay.frames[Math.min(fi, replay.frames.length - 1)];

  if (showRisk) {
    let risk = frame.risk || gs.ignition_prob;
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      const v = risk[r][c];
      if (v > 0.05 && gs.burnable[r][c]) {
        ctx.fillStyle = "rgba(240,180,41," + Math.min(0.62, v * 0.75).toFixed(3) + ")";
        ctx.fillRect(c * cell, r * cell, cell + 0.4, cell + 0.4);
      }
    }
  }

  if (o.layer && o.layer !== "none") drawLayer(ctx, gs, cell, o.layer);
  const burning = [];
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    const s = frame.state[r][c];
    if (s === 2) { ctx.fillStyle = "rgba(42,37,34,0.92)"; ctx.fillRect(c * cell, r * cell, cell + 0.4, cell + 0.4); }
    else if (s === 3) { ctx.fillStyle = "#3FD0E0"; ctx.fillRect(c * cell, r * cell, cell + 0.4, cell + 0.4); }
    else if (s === 1) burning.push([r, c]);
  }
  if (burning.length) {
    ctx.save();
    ctx.shadowColor = "rgba(255,106,26,0.85)";
    ctx.shadowBlur = Math.max(6, cell * 1.6) * dpr;
    ctx.fillStyle = "#FF6A1A";
    for (const [r, c] of burning) ctx.fillRect(c * cell, r * cell, cell + 0.4, cell + 0.4);
    ctx.restore();
    ctx.fillStyle = "rgba(255,200,120," + (0.5 + 0.2 * Math.sin(pulse * 4)).toFixed(2) + ")";
    const ins = cell * 0.3;
    for (const [r, c] of burning) ctx.fillRect(c * cell + ins, r * cell + ins, cell - 2 * ins, cell - 2 * ins);
  }

  if (o.builder) drawBuilder(ctx, cell, o.builder);
  if (o.observations) drawObservations(ctx, cell, o.observations, frame.t);
  // trails: last 6 steps
  const trails = {};
  for (let i = Math.max(0, fi - 6); i <= fi; i++) for (const u of replay.frames[i].units) (trails[u.id] = trails[u.id] || []).push([u.x, u.y]);
  ctx.lineWidth = Math.max(1.5, cell * 0.14);
  ctx.strokeStyle = "rgba(255,255,255,0.45)";
  ctx.lineJoin = ctx.lineCap = "round";
  for (const pts of Object.values(trails)) {
    if (pts.length < 2) continue;
    ctx.beginPath();
    pts.forEach((p, i) => (i ? ctx.lineTo((p[0] + 0.5) * cell, (p[1] + 0.5) * cell) : ctx.moveTo((p[0] + 0.5) * cell, (p[1] + 0.5) * cell)));
    ctx.stroke();
  }

  const gsz = Math.max(12, Math.min(20, cell * 1.7));
  for (const u of frame.units) {
    const st = unitStatus(replay, u.id, fi);
    const x = (u.x + 0.5) * cell, y = (u.y + 0.5) * cell;
    if (st.status === "cooldown") {
      ctx.beginPath();
      ctx.arc(x, y, gsz * 0.85, -Math.PI / 2, -Math.PI / 2 + st.cool * 2 * Math.PI);
      ctx.lineWidth = 2.5; ctx.strokeStyle = "#3FD0E0"; ctx.stroke();
    }
    glyph(ctx, u.type, x, y, gsz);
  }
}

/* Scenario-builder overlays: no-go polygons, pre-cut lines, pending ignitions, draggable unit starts. */
function drawBuilder(ctx, cell, b) {
  const P = (p) => [(p[0] + 0.5) * cell, (p[1] + 0.5) * cell];
  const path = (pts, close) => { ctx.beginPath(); pts.forEach((p, i) => { const q = P(p); i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); }); if (close) ctx.closePath(); };
  for (const poly of b.polys || []) {
    path(poly, true); ctx.fillStyle = "rgba(230,232,235,0.16)"; ctx.fill();
    ctx.setLineDash([5, 4]); ctx.lineWidth = 2; ctx.strokeStyle = "#E6E8EB"; ctx.stroke(); ctx.setLineDash([]);
  }
  for (const ln of b.lines || []) {
    path(ln, false); ctx.lineWidth = Math.max(3, cell * 0.5); ctx.strokeStyle = "rgba(63,208,224,0.55)"; ctx.setLineDash([6, 4]); ctx.lineCap = "round"; ctx.stroke(); ctx.setLineDash([]);
  }
  const d = b.draft || [];
  if (d.length) {
    const pts = b.hover ? d.concat([b.hover]) : d;
    path(pts, false); ctx.lineWidth = 2; ctx.setLineDash([3, 3]); ctx.strokeStyle = b.tool === "cut" ? "#3FD0E0" : "#E6E8EB"; ctx.stroke(); ctx.setLineDash([]);
    for (const p of d) { const q = P(p); ctx.beginPath(); ctx.arc(q[0], q[1], 3.5, 0, 6.2832); ctx.fillStyle = "#fff"; ctx.fill(); }
  }
  for (const [ix, iy] of b.ign || []) {
    const q = P([ix, iy]);
    ctx.beginPath(); ctx.arc(q[0], q[1], Math.max(6, cell * 0.9), 0, 6.2832); ctx.lineWidth = 2; ctx.strokeStyle = "#FF6A1A"; ctx.stroke();
    ctx.beginPath(); ctx.arc(q[0], q[1], Math.max(2.5, cell * 0.3), 0, 6.2832); ctx.fillStyle = "#FF6A1A"; ctx.fill();
  }
  if (b.starts) {
    const gsz = Math.max(12, Math.min(20, cell * 1.7));
    for (const [id, p] of Object.entries(b.starts)) {
      const q = P(p);
      ctx.beginPath(); ctx.arc(q[0], q[1], gsz * 0.95, 0, 6.2832); ctx.lineWidth = 2; ctx.strokeStyle = b.drag === id ? "#FF6A1A" : "rgba(255,255,255,0.6)"; ctx.setLineDash([3, 3]); ctx.stroke(); ctx.setLineDash([]);
      glyph(ctx, id.replace(/_\d+$/, ""), q[0], q[1], gsz);
    }
  }
}

/* Forecast layers (single hue, below the fire): arrival isochrone bands and burn probability. */
const LAYER_RGB = "150,160,255";
const ARR_BANDS = [[60, 0.46], [180, 0.30], [360, 0.17]];
function layerAvailable(gs, layer) {
  const a = gs && gs.arrival;
  if (!a || a.error) return false;
  return layer === "arrival" ? !!a.arrival_min : !!a["p_burn_" + layer.slice(1) + "h"];
}
function arrBand(v, cap) {
  if (v === null || v === undefined || v < 0 || (cap && v >= cap)) return -1;
  for (let i = 0; i < ARR_BANDS.length; i++) if (v <= ARR_BANDS[i][0]) return i;
  return -1;
}
function drawLayer(ctx, gs, cell, layer) {
  const a = gs.arrival; if (!layerAvailable(gs, layer)) return;
  const n = gs.n || 64;
  if (layer === "arrival") {
    const g = a.arrival_min, cap = a.horizon_min || 360, band = (r, c) => (r < 0 || c < 0 || r >= n || c >= n ? -1 : arrBand(g[r][c], cap));
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      const b = band(r, c); if (b < 0) continue;
      ctx.fillStyle = "rgba(" + LAYER_RGB + "," + ARR_BANDS[b][1] + ")"; ctx.fillRect(c * cell, r * cell, cell + 0.4, cell + 0.4);
    }
    ctx.strokeStyle = "rgba(" + LAYER_RGB + ",0.95)"; ctx.lineWidth = 1.5; ctx.beginPath();
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      const b = band(r, c);
      if (band(r, c + 1) !== b && (c + 1 < n)) { ctx.moveTo((c + 1) * cell, r * cell); ctx.lineTo((c + 1) * cell, (r + 1) * cell); }
      if (band(r + 1, c) !== b && (r + 1 < n)) { ctx.moveTo(c * cell, (r + 1) * cell); ctx.lineTo((c + 1) * cell, (r + 1) * cell); }
    }
    ctx.stroke();
  } else {
    const g = a["p_burn_" + layer.slice(1) + "h"];
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      const p = g[r][c]; if (!(p > 0.02)) continue;
      ctx.fillStyle = "rgba(" + LAYER_RGB + "," + Math.min(0.6, p * 0.62).toFixed(3) + ")"; ctx.fillRect(c * cell, r * cell, cell + 0.4, cell + 0.4);
    }
  }
}
/* Real-event FIRMS observations: outlined squares on the coarse observation grid, latest overpass bold. */
function drawObservations(ctx, cell, ob, t) {
  const k = ob.block || 4, past = ob.list.filter((o) => o.t <= t);
  past.forEach((o, i) => {
    const last = i === past.length - 1;
    ctx.lineWidth = last ? 2.5 : 1.25; ctx.strokeStyle = last ? "#FFFFFF" : "rgba(255,255,255,0.45)";
    ctx.setLineDash(last ? [] : [4, 3]);
    for (const [bx, by] of o.cells) ctx.strokeRect(bx * k * cell + 1, by * k * cell + 1, k * cell - 2, k * cell - 2);
  });
  ctx.setLineDash([]);
}
