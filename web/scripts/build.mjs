import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(__dirname, "..");
const SRC_DIR = path.join(WEB_DIR, "src");
const DIST_DIR = path.join(WEB_DIR, "dist");
const ASSETS_DIR = path.join(DIST_DIR, "assets");

const ENTRY_ORDER = [
  "format.js",
  "api.js",
  "state.js",
  "gridRenderer.js",
  "charts.js",
  "screens/liveReplay.js",
  "screens/sideBySide.js",
  "screens/results.js",
  "screens/controls.js",
  "screens/dataQuality.js",
  "screens/copilotPanel.js",
  "main.js",
];

// Strip ES import/export lines so modules concatenate cleanly into one offline IIFE bundle.
function stripModuleSyntax(code) {
  let out = code;
  // Remove single-line and multi-line import statements
  out = out.replace(/^\s*import\s+[\s\S]*?from\s+["'][^"']+["'];?\s*$/gm, "");
  out = out.replace(/^\s*import\s+["'][^"']+["'];?\s*$/gm, "");
  // Remove export keywords while preserving declarations
  out = out.replace(/^\s*export\s+default\s+/gm, "");
  out = out.replace(/^\s*export\s+(?=(?:async\s+)?(?:function|const|let|var|class)\b)/gm, "");
  out = out.replace(/^\s*export\s+\{[^}]*\};?\s*$/gm, "");
  return out.trim();
}

function assertOfflineOnly(label, text) {
  const forbidden = [
    /https?:\/\/fonts\.googleapis\.com/i,
    /https?:\/\/fonts\.gstatic\.com/i,
    /https?:\/\/cdn\./i,
    /https?:\/\/unpkg\.com/i,
    /https?:\/\/cdnjs\./i,
    /https?:\/\/tile\.openstreetmap\.org/i,
    /https?:\/\/api\.mapbox\.com/i,
    /https?:\/\/.*cartocdn\.com/i,
  ];
  for (const re of forbidden) {
    if (re.test(text)) {
      throw new Error(`Offline violation in ${label}: matched ${re}`);
    }
  }
}

function build() {
  fs.rmSync(DIST_DIR, { recursive: true, force: true });
  fs.mkdirSync(ASSETS_DIR, { recursive: true });

  const chunks = [];
  for (const rel of ENTRY_ORDER) {
    const abs = path.join(SRC_DIR, rel);
    if (!fs.existsSync(abs)) {
      throw new Error(`Missing source module: ${rel}`);
    }
    const raw = fs.readFileSync(abs, "utf8");
    assertOfflineOnly(rel, raw);
    chunks.push(`/* --- ${rel} --- */\n${stripModuleSyntax(raw)}`);
  }

  const bundleJs = `(() => {\n"use strict";\n\n${chunks.join("\n\n")}\n})();\n`;
  const css = fs.readFileSync(path.join(SRC_DIR, "styles.css"), "utf8");
  const html = fs.readFileSync(path.join(WEB_DIR, "index.html"), "utf8");

  assertOfflineOnly("styles.css", css);
  assertOfflineOnly("index.html", html);

  fs.writeFileSync(path.join(ASSETS_DIR, "app.js"), bundleJs, "utf8");
  fs.writeFileSync(path.join(ASSETS_DIR, "app.css"), css, "utf8");
  fs.writeFileSync(path.join(DIST_DIR, "index.html"), html, "utf8");

  const kb = (bytes) => (bytes / 1024).toFixed(1) + " KB";
  console.log(
    `fireline-web offline build ok -> web/dist/ ` +
      `(app.js ${kb(Buffer.byteLength(bundleJs))}, app.css ${kb(Buffer.byteLength(css))}, index.html ${kb(Buffer.byteLength(html))})`
  );
}

build();
