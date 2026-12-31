'use strict';

const fs = require('fs');
const path = require('path');

/**
 * Rotating JSON-lines logger for the main process.
 * Writes `<dir>/main.jsonl`, rotating to `main.<n>.jsonl` past maxBytes.
 * With no dir (tests) it logs to console only.
 */
function createLogger({ dir = null, maxBytes = 2000000, maxFiles = 3, enabled = true } = {}) {
  let stream = null;
  let currentPath = dir ? path.join(dir, 'main.jsonl') : null;

  function open() {
    if (!dir || !enabled || stream) return stream;
    try {
      fs.mkdirSync(dir, { recursive: true });
      stream = fs.createWriteStream(currentPath, { flags: 'a' });
      stream.on('error', () => {});
    } catch {
      stream = null;
    }
    return stream;
  }

  function maybeRotate() {
    if (!dir || !stream) return;
    let size = 0;
    try {
      size = fs.statSync(currentPath).size;
    } catch {
      return;
    }
    if (size <= maxBytes) return;
    try {
      stream.end();
      stream = null;
      for (let i = maxFiles - 1; i >= 1; i--) {
        const from = path.join(dir, `main.${i}.jsonl`);
        const to = path.join(dir, `main.${i + 1}.jsonl`);
        try {
          fs.rmSync(to, { force: true });
        } catch {}
        try {
          fs.renameSync(from, to);
        } catch {}
      }
      try {
        fs.renameSync(currentPath, path.join(dir, 'main.1.jsonl'));
      } catch {}
    } catch {
      // rotation is best effort
    }
  }

  function write(level, event, data) {
    const record = { ts: new Date().toISOString(), level, event, ...(data || {}) };
    const line = JSON.stringify(record) + '\n';
    if (enabled && open()) {
      try {
        stream.write(line);
        maybeRotate();
      } catch {}
    }
    const sink = level === 'error' ? console.error : level === 'warn' ? console.warn : console.log;
    try {
      sink(`[${event}]`, data ? JSON.stringify(data) : '');
    } catch {}
  }

  return {
    info: (event, data) => write('info', event, data),
    warn: (event, data) => write('warn', event, data),
    error: (event, data) => write('error', event, data),
    event: (event, data) => write('info', event, data),
    close: () => {
      try {
        if (stream) stream.end();
      } catch {}
      stream = null;
    },
    getLogPath: () => currentPath,
    getDir: () => dir,
    _openForTest: open,
    _flushForTest: () =>
      new Promise((resolve) => {
        if (!stream) return resolve();
        stream.write('', () => resolve());
      }),
  };
}

module.exports = { createLogger };
