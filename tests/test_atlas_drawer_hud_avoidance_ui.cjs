"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const ROOT = path.resolve(__dirname, "..");
const PANEL_DIR = path.join(ROOT, "pages", "记忆面板");
const ATLAS_VIEW_PATH = path.join(PANEL_DIR, "atlas-view.js");
const ATLAS_CSS_PATH = path.join(PANEL_DIR, "atlas.css");
const APP_JS_PATH = path.join(PANEL_DIR, "app.js");

test("Desktop inspector drawer shifts top-right Atlas HUD clear and boot collapses stale drawer (0 geo coupling)", () => {
  const cssSrc = fs.readFileSync(ATLAS_CSS_PATH, "utf8");
  const viewSrc = fs.readFileSync(ATLAS_VIEW_PATH, "utf8");
  const appSrc = fs.readFileSync(APP_JS_PATH, "utf8");

  // 1. app.js toggles body.is-drawer-open in openDrawer / closeDrawer
  assert.ok(appSrc.includes('document.body.classList.add("is-drawer-open")'));
  assert.ok(appSrc.includes('document.body.classList.remove("is-drawer-open")'));

  // 2. atlas.css transitions right property & shifts HUD/compass/bottom/popovers when drawer opens
  assert.ok(/\.atlas-hud-top\s*\{[\s\S]*?transition:[^;]*right 0\.28s/.test(cssSrc));
  assert.ok(/\.atlas-hud-bottom\s*\{[\s\S]*?transition:[^;]*right 0\.28s/.test(cssSrc));
  for (const sel of [
    ".atlas-root.is-drawer-open .atlas-hud-top",
    ".atlas-root.is-drawer-open .atlas-view-popover",
    ".atlas-root.is-drawer-open .atlas-filters",
    ".atlas-root.is-drawer-open .atlas-probe-panel",
    ".atlas-root.is-drawer-open .atlas-hud-bottom",
    ".atlas-root.is-drawer-open .atlas-compass-3d",
    ".atlas-root.is-drawer-open .atlas-defaults-overlay",
  ]) {
    assert.ok(cssSrc.includes(sel), `atlas.css must include drawer avoidance selector ${sel}`);
  }
  assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(cssSrc), "atlas.css must contain 0 #hex colors");
  assert.ok(!cssSrc.includes("backdrop-filter:"), "atlas.css must contain 0 backdrop-filter:");
  assert.ok(
    cssSrc.lastIndexOf("@media (prefers-reduced-motion: reduce)") > cssSrc.lastIndexOf(".atlas-root.is-drawer-open"),
    "@media (prefers-reduced-motion: reduce) must remain last in atlas.css"
  );

  // 3. atlas-view.js syncs drawer state, collapses stale drawer at boot, cleans up on dispose
  assert.ok(viewSrc.includes("function syncDrawerOpenState()"));
  assert.ok(viewSrc.includes("--atlas-drawer-width"));
  assert.ok(viewSrc.includes("--atlas-hud-top-h"));
  assert.ok(viewSrc.includes("const hasExplicitBootFocus = Boolean("));
  assert.ok(viewSrc.includes('document.body.classList.remove("is-drawer-open")'));
});
