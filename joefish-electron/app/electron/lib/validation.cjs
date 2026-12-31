'use strict';

const path = require('path');

const VALID_CLASSES = new Set(['min', 'mid', 'big', 'dragon', 'toad']);

function clampNum(v, dflt, min, max) {
  const n = Number(v);
  return Number.isFinite(n) ? Math.min(max, Math.max(min, n)) : dflt;
}

function clampInt(v, dflt, min, max) {
  return Math.round(clampNum(v, dflt, min, max));
}

/** Sanitize a renderer-supplied tank array before it reaches the daemon. */
function sanitizeTank(tank, maxFish = 500) {
  if (!Array.isArray(tank)) return [];
  const out = [];
  for (const it of tank.slice(0, maxFish)) {
    if (!it || typeof it !== 'object') continue;
    const item = {
      fid: clampInt(it.fid, 0, 0, 1000000000),
      cls: VALID_CLASSES.has(it.cls) ? it.cls : 'min',
      odds: clampNum(it.odds, 1, 0.0001, 1000000),
      x: clampInt(it.x, 0, -100000, 100000),
      y: clampInt(it.y, 0, -100000, 100000),
    };
    if (Number.isFinite(Number(it.mu))) item.mu = Number(it.mu);
    if (Number.isFinite(Number(it.sigma))) item.sigma = Number(it.sigma);
    out.push(item);
  }
  return out;
}

/** Sanitize observed-damage deltas: {fid: [dmg, ...]} with hard caps. */
function sanitizeObservedDmg(obs, maxFids = 500, maxPerFid = 100) {
  if (!obs || typeof obs !== 'object' || Array.isArray(obs)) return {};
  const out = {};
  for (const [k, v] of Object.entries(obs).slice(0, maxFids)) {
    const fid = clampInt(k, -1, 0, 1000000000);
    if (fid < 0) continue;
    const vals = Array.isArray(v) ? v : [v];
    const clean = vals
      .slice(0, maxPerFid)
      .map((d) => clampNum(d, 0, 0, 1000000))
      .filter((d) => d > 0);
    if (clean.length) out[String(fid)] = clean;
  }
  return out;
}

function sanitizeFlashes(flashes, max = 500) {
  if (!Array.isArray(flashes)) return [];
  const out = [];
  for (const f of flashes.slice(0, max)) {
    if (!f || typeof f !== 'object') continue;
    out.push({
      tick: clampInt(f.tick, 0, 0, 1000000000),
      seat: clampInt(f.seat, 0, -1000, 1000),
      x: clampInt(f.x, 0, -100000, 100000),
      y: clampInt(f.y, 0, -100000, 100000),
    });
  }
  return out;
}

/**
 * Resolve a renderer-supplied report path, refusing anything outside the
 * engine state directory. Returns null for anything out of bounds.
 */
function resolveReportPath(stateDir, p) {
  if (typeof p !== 'string' || !p.trim() || !stateDir) return null;
  const root = path.resolve(stateDir);
  const resolved = path.resolve(p);
  const rel = path.relative(root, resolved);
  if (rel.startsWith('..') || path.isAbsolute(rel)) return null;
  return resolved;
}

class RateLimiter {
  constructor(maxPerWindow = 10, windowMs = 1000) {
    this._max = maxPerWindow;
    this._windowMs = windowMs;
    this._stamps = [];
  }
  tryAcquire(now = Date.now()) {
    const cut = now - this._windowMs;
    this._stamps = this._stamps.filter((t) => t > cut);
    if (this._stamps.length >= this._max) return false;
    this._stamps.push(now);
    return true;
  }
}

module.exports = {
  VALID_CLASSES,
  clampNum,
  clampInt,
  sanitizeTank,
  sanitizeObservedDmg,
  sanitizeFlashes,
  resolveReportPath,
  RateLimiter,
};
