'use strict';

const { spawn } = require('child_process');
const fs = require('fs');

/**
 * Newline-delimited JSON stdio client for the Section 3 Python engine daemon.
 * One in-flight request per id with a strict timeout; every failure resolves
 * with `{ ok: false, error }` so IPC callers stay fail-closed.
 */
class EngineClient {
  constructor({ isSupported, resolveExecutable, getStateDir, spawnImpl = spawn, logger = console }) {
    this._isSupported = isSupported;
    this._resolveExecutable = resolveExecutable;
    this._getStateDir = getStateDir;
    this._spawn = spawnImpl;
    this._logger = logger;

    this._proc = null;
    this._stdoutBuf = '';
    this._nextId = 1;
    this._pending = new Map();
    this._stderrTail = '';
    this._stopping = false;
    this._spawnFailures = 0;
    this._nextSpawnAt = 0;
  }

  _scheduleBackoff(child) {
    if (child && child._jfBackoffCounted) return;
    if (child) child._jfBackoffCounted = true;
    this._spawnFailures += 1;
    const delayMs = Math.min(5000, 250 * 2 ** (this._spawnFailures - 1));
    this._nextSpawnAt = Date.now() + delayMs;
  }

  _appendStderr(chunk) {
    this._stderrTail = (this._stderrTail + chunk.toString('utf8')).slice(-4000);
  }

  getStderrTail() {
    return this._stderrTail;
  }

  isRunning() {
    return Boolean(this._proc && !this._proc.killed && this._proc.exitCode === null);
  }

  _flushPending(errMsg) {
    for (const [, item] of this._pending) {
      clearTimeout(item.timer);
      item.resolve({ ok: false, error: errMsg || 'Engine daemon terminated' });
    }
    this._pending.clear();
  }

  ensureRunning() {
    if (this._stopping) return false;
    if (this.isRunning()) return true;
    if (Date.now() < this._nextSpawnAt) return false;
    if (!this._isSupported()) return false;

    const exePath = this._resolveExecutable();
    if (!exePath) {
      this._logger.warn('[S3Engine] joefish-engine.exe not found');
      return false;
    }

    const stateDir = this._getStateDir();
    try {
      fs.mkdirSync(stateDir, { recursive: true });
    } catch {
      // Best effort; the daemon also creates its state directory on reset.
    }

    let child;
    try {
      child = this._spawn(exePath, [], {
        windowsHide: true,
        stdio: ['pipe', 'pipe', 'pipe'],
        cwd: stateDir,
        env: { ...process.env, JOEFISH_ENGINE_STATE_DIR: stateDir },
      });
    } catch (err) {
      this._logger.error('[S3Engine] Failed to spawn engine daemon:', err);
      this._proc = null;
      this._scheduleBackoff(null);
      return false;
    }

    this._proc = child;
    this._stdoutBuf = '';
    this._stderrTail = '';

    child.stdout.on('data', (chunk) => {
      if (this._proc !== child) return;
      this._stdoutBuf += chunk.toString('utf8');
      let nlIdx;
      while ((nlIdx = this._stdoutBuf.indexOf('\n')) !== -1) {
        const line = this._stdoutBuf.slice(0, nlIdx).trim();
        this._stdoutBuf = this._stdoutBuf.slice(nlIdx + 1);
        if (!line) continue;
        let parsed = null;
        try {
          parsed = JSON.parse(line);
        } catch {
          continue;
        }
        if (parsed && parsed.id !== undefined && this._pending.has(parsed.id)) {
          const pending = this._pending.get(parsed.id);
          this._pending.delete(parsed.id);
          clearTimeout(pending.timer);
          this._spawnFailures = 0;
          pending.resolve(parsed);
        }
      }
    });

    child.stderr.on('data', (chunk) => {
      // Keep stderr separate from the JSON stdout protocol, retaining a tail for diagnostics.
      this._appendStderr(chunk);
    });

    child.on('exit', () => {
      if (this._proc === child) {
        this._proc = null;
        this._scheduleBackoff(child);
      }
      this._flushPending('Engine daemon exited unexpectedly');
    });

    child.on('error', (err) => {
      this._logger.error('[S3Engine] Process error:', err);
      if (this._proc === child) {
        this._proc = null;
        this._scheduleBackoff(child);
      }
      this._flushPending(err instanceof Error ? err.message : 'Engine daemon process error');
    });

    return true;
  }

  send(payload, timeoutMs = 10000) {
    return new Promise((resolve) => {
      if (!this.ensureRunning() || !this._proc || !this._proc.stdin) {
        resolve({ ok: false, error: 'Section 3 engine daemon unavailable' });
        return;
      }

      const proc = this._proc;
      const id = this._nextId++;
      // Renderer payloads may add engine parameters but can never redirect state.
      const msg = { ...(payload || {}), stateDir: this._getStateDir(), id };
      const timer = setTimeout(() => {
        if (this._pending.has(id)) {
          this._pending.delete(id);
          resolve({ ok: false, error: 'Engine daemon command timed out' });
        }
      }, timeoutMs);

      this._pending.set(id, { resolve, timer });
      try {
        proc.stdin.write(JSON.stringify(msg) + '\n');
      } catch (err) {
        clearTimeout(timer);
        this._pending.delete(id);
        resolve({ ok: false, error: err instanceof Error ? err.message : 'Engine write failed' });
      }
    });
  }

  cancelSim() {
    return this.send({ cmd: 'cancel-sim' }, 3000);
  }

  startHealthChecks(intervalMs = 15000) {
    this.stopHealthChecks();
    if (this._stopping) return null;
    this._healthTimer = setInterval(() => {
      if (this._stopping) return;
      this.send({ cmd: 'ping' }, 3000).catch(() => {});
    }, Math.max(10, intervalMs));
    if (this._healthTimer.unref) this._healthTimer.unref();
    return this._healthTimer;
  }

  stopHealthChecks() {
    if (this._healthTimer) {
      clearInterval(this._healthTimer);
      this._healthTimer = null;
    }
  }

  stopGracefully() {
    this.stopHealthChecks();
    this._stopping = true;
    if (!this._proc) return;
    const proc = this._proc;
    this._proc = null;
    try {
      proc.stdin.write('{"cmd":"shutdown"}\n');
      proc.stdin.end();
    } catch {
      // ignore
    }
    setTimeout(() => {
      try {
        if (proc.exitCode === null && !proc.killed) proc.kill();
      } catch {
        // ignore
      }
    }, 400);
    this._flushPending('Application quitting');
  }
}

module.exports = { EngineClient };
