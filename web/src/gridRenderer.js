/**
 * High-DPI 64x64 Canvas 2D renderer with Horn's elevation hillshade,
 * calm terrain tones, single ember-orange fire accent, risk heatmap overlay,
 * unit icons with movement trails, action markers, and ignition markers.
 */

const BASE_CACHE = new WeakMap();

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function buildBaseTerrain(gridStatic, showFuelTint) {
  const n = gridStatic.n || gridStatic.elevation_m.length;
  const elev = gridStatic.elevation_m;
  const burnable = gridStatic.burnable;
  const fuelClass = gridStatic.fuel_class;
  const cellM = gridStatic.cell_m || 100.0;

  let minE = Infinity;
  let maxE = -Infinity;
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const e = elev[r][c];
      if (e < minE) minE = e;
      if (e > maxE) maxE = e;
    }
  }
  const spanE = Math.max(1, maxE - minE);

  // Offscreen 1:1 terrain buffer
  const off = document.createElement("canvas");
  off.width = n;
  off.height = n;
  const ctx = off.getContext("2d");
  const img = ctx.createImageData(n, n);
  const px = img.data;

  // NW light source (azimuth 315 deg, altitude 42 deg)
  const az = (315 * Math.PI) / 180;
  const alt = (42 * Math.PI) / 180;
  const zenith = Math.PI / 2 - alt;
  const zFactor = 2.4;

  const sample = (r, c) => elev[clamp(r, 0, n - 1)][clamp(c, 0, n - 1)];

  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const a = sample(r - 1, c - 1), b = sample(r - 1, c), cc = sample(r - 1, c + 1);
      const d = sample(r, c - 1), f = sample(r, c + 1);
      const g = sample(r + 1, c - 1), h = sample(r + 1, c), ii = sample(r + 1, c + 1);

      const dzdx = ((cc + 2 * f + ii) - (a + 2 * d + g)) / (8 * cellM);
      const dzdy = ((g + 2 * h + ii) - (a + 2 * b + cc)) / (8 * cellM);
      const slopeRad = Math.atan(zFactor * Math.hypot(dzdx, dzdy));
      const aspectRad = Math.atan2(dzdy, -dzdx);

      let hs =
        Math.cos(zenith) * Math.cos(slopeRad) +
        Math.sin(zenith) * Math.sin(slopeRad) * Math.cos(az - aspectRad);
      hs = clamp(hs, 0.25, 1.0);

      const normE = (elev[r][c] - minE) / spanE;
      let R, G, B;
      if (!burnable[r][c] || (fuelClass && fuelClass[r][c] === 0)) {
        // Water / non-burnable: calm dark slate-blue
        R = 24;
        G = 42;
        B = 58;
      } else {
        // Neutral alpine olive-slate tuned for dark ops console & projector contrast
        R = 36 + normE * 28;
        G = 46 + normE * 30;
        B = 52 + normE * 22;
        if (showFuelTint && fuelClass) {
          const fc = fuelClass[r][c];
          if (fc === 3) { // Tree
            R -= 5; G += 7; B -= 4;
          } else if (fc === 1) { // Grass
            R += 8; G += 6; B -= 6;
          } else if (fc === 2) { // Shrub
            R += 5; G += 3; B -= 2;
          } else if (fc === 4) { // Crop
            R += 9; G += 5; B -= 10;
          } else if (fc === 5) { // Wetland
            R -= 4; G += 4; B += 6;
          }
        }
      }

      const shade = 0.56 + 0.72 * hs;
      const idx = (r * n + c) * 4;
      px[idx] = clamp(Math.round(R * shade), 0, 255);
      px[idx + 1] = clamp(Math.round(G * shade), 0, 255);
      px[idx + 2] = clamp(Math.round(B * shade), 0, 255);
      px[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return off;
}

function getTerrainCanvas(gridStatic, showFuelTint) {
  let entry = BASE_CACHE.get(gridStatic);
  if (!entry) {
    entry = {};
    BASE_CACHE.set(gridStatic, entry);
  }
  const key = showFuelTint ? "tint" : "plain";
  if (!entry[key]) {
    entry[key] = buildBaseTerrain(gridStatic, showFuelTint);
  }
  return entry[key];
}

function drawUnitIcon(ctx, type, px, py, size, action) {
  const half = size / 2;
  ctx.save();
  ctx.translate(px, py);

  // Subtle dark halo so units stand out over terrain, ash, and fire edges
  ctx.fillStyle = "rgba(9, 13, 19, 0.88)";
  ctx.strokeStyle = action === "refill" ? "#d4a759" : "#e8eef5";
  ctx.lineWidth = Math.max(1.4, size * 0.14);

  ctx.beginPath();
  if (type === "ground_crew") {
    ctx.arc(0, 0, half * 0.92, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#e8eef5";
    ctx.beginPath();
    ctx.arc(0, 0, half * 0.34, 0, Math.PI * 2);
    ctx.fill();
  } else if (type === "engine") {
    const s = half * 0.88;
    ctx.roundRect(-s, -s, s * 2, s * 2, 2.5);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#8fd3e6";
    ctx.fillRect(-s * 0.45, -s * 0.45, s * 0.9, s * 0.9);
  } else if (type === "dozer") {
    const s = half * 1.05;
    ctx.moveTo(0, -s);
    ctx.lineTo(s, 0);
    ctx.lineTo(0, s);
    ctx.lineTo(-s, 0);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#d4a759";
    ctx.beginPath();
    ctx.arc(0, 0, half * 0.3, 0, Math.PI * 2);
    ctx.fill();
  } else if (type === "air_tanker") {
    const s = half * 1.15;
    ctx.moveTo(0, -s);
    ctx.lineTo(s * 0.9, s * 0.78);
    ctx.lineTo(0, s * 0.34);
    ctx.lineTo(-s * 0.9, s * 0.78);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = "#8fd3e6";
    ctx.stroke();
    ctx.fillStyle = "#e8eef5";
    ctx.beginPath();
    ctx.arc(0, -s * 0.08, half * 0.2, 0, Math.PI * 2);
    ctx.fill();
  } else {
    ctx.arc(0, 0, half * 0.8, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  // Action marker ring
  if (action && action !== "move" && action !== "idle") {
    ctx.beginPath();
    ctx.strokeStyle =
      action === "direct_attack" ? "#fb923c" :
      action === "firebreak" || action === "wet_line" ? "#4ea8c4" :
      "#d4a759";
    ctx.lineWidth = Math.max(1.5, size * 0.16);
    ctx.arc(0, 0, half * 1.48, 0, Math.PI * 2);
    ctx.stroke();
  }

  ctx.restore();
}

export function renderGridCanvas(canvas, options) {
  const {
    replay,
    frameIdx = 0,
    showRisk = false,
    showTrails = true,
    showFuelTint = true,
    showGridlines = false,
    hoveredCell = null,
    ignitions = null,
    pulsePhase = 0,
    gridStaticOverride = null,
  } = options;

  const gridStatic = gridStaticOverride || replay?.grid_static;
  if (!canvas || !gridStatic) return;

  const rect = canvas.getBoundingClientRect();
  const cssSize = Math.max(200, Math.round(rect.width || 512));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const pxSize = Math.round(cssSize * dpr);
  if (canvas.width !== pxSize || canvas.height !== pxSize) {
    canvas.width = pxSize;
    canvas.height = pxSize;
  }

  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);
  const n = gridStatic.n || 64;
  const cell = cssSize / n;

  // 1. Base hillshade terrain
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(getTerrainCanvas(gridStatic, showFuelTint), 0, 0, cssSize, cssSize);

  // 2. Risk heatmap overlay (amber-orange translucent tint scaled by risk 0..1)
  if (showRisk) {
    let risk = null;
    if (replay?.frames) {
      for (let i = Math.min(frameIdx, replay.frames.length - 1); i >= 0; i--) {
        if (replay.frames[i]?.risk) {
          risk = replay.frames[i].risk;
          break;
        }
      }
    }
    risk = risk || gridStatic.ignition_prob;
    if (risk) {
      for (let r = 0; r < n; r++) {
        for (let c = 0; c < n; c++) {
          const v = risk[r][c];
          if (v > 0.18) {
            const alpha = clamp((v - 0.18) * 0.68, 0, 0.56);
            ctx.fillStyle = `rgba(249, 115, 22, ${alpha.toFixed(3)})`;
            ctx.fillRect(c * cell, r * cell, cell + 0.35, cell + 0.35);
          }
        }
      }
    }
  }

  // 3. Fire state cells
  const frame = replay?.frames?.[Math.min(frameIdx, Math.max(0, (replay?.frames?.length || 1) - 1))];
  const state = frame?.state;
  if (state) {
    const burningCoords = [];
    for (let r = 0; r < n; r++) {
      const row = state[r];
      for (let c = 0; c < n; c++) {
        const s = row[c];
        if (s === 2) {
          // Burnt ash
          ctx.fillStyle = "rgba(18, 22, 27, 0.86)";
          ctx.fillRect(c * cell, r * cell, cell + 0.3, cell + 0.3);
        } else if (s === 3) {
          // Suppressed / firebreak defensive line
          ctx.fillStyle = "rgba(78, 168, 196, 0.78)";
          ctx.fillRect(c * cell, r * cell, cell + 0.3, cell + 0.3);
        } else if (s === 1) {
          burningCoords.push([r, c]);
        }
      }
    }

    // Subtle ember glow under active burning cells
    if (burningCoords.length > 0) {
      const pulse = 0.88 + 0.12 * Math.sin(pulsePhase * 4.0);
      ctx.fillStyle = "rgba(249, 115, 22, 0.28)";
      for (const [r, c] of burningCoords) {
        ctx.fillRect((c - 0.5) * cell, (r - 0.5) * cell, cell * 2, cell * 2);
      }
      ctx.fillStyle = `rgba(249, 115, 22, ${(0.95 * pulse).toFixed(2)})`;
      for (const [r, c] of burningCoords) {
        ctx.fillRect(c * cell, r * cell, cell + 0.35, cell + 0.35);
      }
      ctx.fillStyle = "rgba(255, 214, 160, 0.78)";
      const inset = cell * 0.24;
      for (const [r, c] of burningCoords) {
        ctx.fillRect(c * cell + inset, r * cell + inset, cell - inset * 2, cell - inset * 2);
      }
    }
  }

  // 4. Optional subtle gridlines
  if (showGridlines && cell >= 5) {
    ctx.strokeStyle = "rgba(255, 255, 255, 0.06)";
    ctx.lineWidth = 0.5;
    ctx.beginPath();
    for (let i = 1; i < n; i++) {
      const p = i * cell;
      ctx.moveTo(p, 0);
      ctx.lineTo(p, cssSize);
      ctx.moveTo(0, p);
      ctx.lineTo(cssSize, p);
    }
    ctx.stroke();
  }

  // 5. Unit movement trails
  if (showTrails && replay?.frames && frameIdx > 0) {
    const startIdx = Math.max(0, frameIdx - 28);
    const trailMap = new Map();
    for (let i = startIdx; i <= frameIdx; i++) {
      const units = replay.frames[i]?.units || [];
      for (const u of units) {
        if (!trailMap.has(u.id)) trailMap.set(u.id, { type: u.type, pts: [] });
        trailMap.get(u.id).pts.push([u.x, u.y, u.action]);
      }
    }
    for (const info of trailMap.values()) {
      const pts = info.pts;
      if (pts.length < 2) continue;
      ctx.save();
      ctx.strokeStyle =
        info.type === "air_tanker" ? "rgba(143, 211, 230, 0.62)" :
        info.type === "dozer" ? "rgba(212, 167, 89, 0.58)" :
        "rgba(232, 238, 245, 0.44)";
      ctx.lineWidth = Math.max(1.2, cell * 0.16);
      if (info.type === "air_tanker") ctx.setLineDash([4, 3]);
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.beginPath();
      for (let i = 0; i < pts.length; i++) {
        const x = (pts[i][0] + 0.5) * cell;
        const y = (pts[i][1] + 0.5) * cell;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();

      // Subtle action ticks along trail
      for (const [tx, ty, act] of pts) {
        if (act === "wet_line" || act === "firebreak" || act === "direct_attack") {
          ctx.fillStyle = act === "direct_attack" ? "rgba(249,115,22,0.55)" : "rgba(78,168,196,0.55)";
          ctx.beginPath();
          ctx.arc((tx + 0.5) * cell, (ty + 0.5) * cell, Math.max(1.5, cell * 0.2), 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
  }

  // 6. Active units
  if (frame?.units) {
    const iconSize = Math.max(11, Math.min(18, cell * 1.45));
    for (const u of frame.units) {
      drawUnitIcon(ctx, u.type, (u.x + 0.5) * cell, (u.y + 0.5) * cell, iconSize, u.action);
    }
  }

  // 7. Pending ignition markers (Controls / click-to-ignite mode)
  if (Array.isArray(ignitions)) {
    for (const [ix, iy] of ignitions) {
      const px = (ix + 0.5) * cell;
      const py = (iy + 0.5) * cell;
      ctx.save();
      ctx.strokeStyle = "#fb923c";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(px, py, Math.max(6, cell * 0.9), 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = "#f97316";
      ctx.beginPath();
      ctx.arc(px, py, Math.max(3, cell * 0.42), 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }

  // 8. Hovered cell reticle
  if (hoveredCell) {
    ctx.strokeStyle = "rgba(232, 238, 245, 0.9)";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(hoveredCell.x * cell, hoveredCell.y * cell, cell, cell);
  }

  ctx.restore();
}

export function canvasEventToCell(canvas, event, n = 64) {
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return null;
  const x = Math.floor(((event.clientX - rect.left) / rect.width) * n);
  const y = Math.floor(((event.clientY - rect.top) / rect.height) * n);
  if (x < 0 || y < 0 || x >= n || y >= n) return null;
  return { x, y };
}
