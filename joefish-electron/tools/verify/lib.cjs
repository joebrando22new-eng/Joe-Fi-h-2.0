'use strict';

const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawn } = require('child_process');

const ROOT = path.resolve(__dirname, '..', '..');
const BRIDGE_JS = path.join(ROOT, 'app', 'dist', 'assets', 'section3-bridge.js');
const DEFAULT_ENGINE_EXE = path.join(ROOT, 'resources-bin', 'engine', 'joefish-engine.exe');

function resolveEngineExe() {
  const exePath = process.env.JOEFISH_ENGINE_EXE || DEFAULT_ENGINE_EXE;
  if (!fs.existsSync(exePath)) {
    throw new Error(
      `Engine executable missing at ${exePath}. Run "npm run build:engine" first or set JOEFISH_ENGINE_EXE.`
    );
  }
  return exePath;
}

function loadBridgeModule() {
  const code = fs.readFileSync(BRIDGE_JS, 'utf8');
  const mod = { exports: {} };
  new Function('module', 'exports', code)(mod, mod.exports);
  return mod.exports;
}

function makeTempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function rmSafe(dir) {
  if (!dir) return;
  try {
    fs.rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
  } catch {
    // Temp cleanup is best effort on Windows if a just-exited process still holds a handle.
  }
}

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Minimal newline-delimited JSON client around the frozen engine daemon.
 * Tracks protocol errors, stderr, and exit status so tests can assert clean shutdown.
 */
class DaemonProcess {
  constructor({ exePath = resolveEngineExe(), cwd, stateDir, env } = {}) {
    this.exePath = exePath;
    this.stateDir = stateDir || null;
    this.cwd = cwd || stateDir || ROOT;
    this.stderrText = '';
    this.protocolErrors = [];
    this.exitInfo = null;
    this.buf = '';
    this.nextId = 1;
    this.pending = new Map();

    this.proc = spawn(exePath, [], {
      cwd: this.cwd,
      env: { ...process.env, ...(env || {}) },
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
    });

    this.proc.stdout.on('data', (chunk) => this._onStdout(chunk));
    this.proc.stderr.on('data', (chunk) => {
      this.stderrText = (this.stderrText + chunk.toString('utf8')).slice(-20000);
    });
    this.proc.on('error', (err) => {
      this.protocolErrors.push(`process error: ${err && err.message ? err.message : err}`);
      this._rejectAll(err instanceof Error ? err : new Error(String(err)));
    });
    this.proc.on('exit', (code, signal) => {
      this.exitInfo = { code, signal };
      this._rejectAll(new Error(`daemon exited (code=${code}, signal=${signal})`));
    });
  }

  _onStdout(chunk) {
    this.buf += chunk.toString('utf8');
    let idx;
    while ((idx = this.buf.indexOf('\n')) !== -1) {
      const line = this.buf.slice(0, idx).trim();
      this.buf = this.buf.slice(idx + 1);
      if (!line) continue;
      let msg;
      try {
        msg = JSON.parse(line);
      } catch (err) {
        this.protocolErrors.push(`non-JSON daemon line: ${line.slice(0, 200)}`);
        continue;
      }
      if (msg.id !== undefined && this.pending.has(msg.id)) {
        const pending = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        clearTimeout(pending.timer);
        pending.resolve(msg);
      } else {
        this.protocolErrors.push(`unmatched daemon response: ${line.slice(0, 200)}`);
      }
    }
  }

  _rejectAll(err) {
    for (const [, pending] of this.pending) {
      clearTimeout(pending.timer);
      pending.reject(err);
    }
    this.pending.clear();
  }

  request(payload, timeoutMs = 20000) {
    return new Promise((resolve, reject) => {
      if (this.exitInfo) {
        reject(new Error(`daemon already exited: ${JSON.stringify(this.exitInfo)}`));
        return;
      }
      const id = this.nextId++;
      const msg = { ...(payload || {}), id };
      if (this.stateDir && msg.stateDir === undefined) msg.stateDir = this.stateDir;
      const timer = setTimeout(() => {
        if (this.pending.has(id)) {
          this.pending.delete(id);
          reject(new Error(`timeout waiting for daemon cmd=${payload && payload.cmd} id=${id}`));
        }
      }, timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
      try {
        this.proc.stdin.write(JSON.stringify(msg) + '\n');
      } catch (err) {
        clearTimeout(timer);
        this.pending.delete(id);
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  async shutdown(timeoutMs = 5000) {
    if (!this.exitInfo) {
      try {
        await this.request({ cmd: 'shutdown' }, timeoutMs);
      } catch {
        // Fall through to wait/kill below; callers still inspect exitInfo.
      }
    }
    return this.waitForExit(timeoutMs);
  }

  waitForExit(timeoutMs = 5000) {
    if (this.exitInfo) return Promise.resolve(this.exitInfo);
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        try {
          this.proc.kill();
        } catch {
          // ignore
        }
        resolve(this.exitInfo || { code: null, signal: 'KILL_TIMEOUT' });
      }, timeoutMs);
      this.proc.once('exit', (code, signal) => {
        clearTimeout(timer);
        resolve({ code, signal });
      });
    });
  }

  kill() {
    if (this.exitInfo) return;
    try {
      this.proc.kill();
    } catch {
      // ignore
    }
  }
}

module.exports = {
  ROOT,
  BRIDGE_JS,
  DEFAULT_ENGINE_EXE,
  resolveEngineExe,
  loadBridgeModule,
  makeTempDir,
  rmSafe,
  delay,
  DaemonProcess,
};
