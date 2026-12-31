'use strict';

/**
 * Short soak test: drives the Section 3 bridge + real daemon for N seconds
 * (default 15) and reports tick throughput + JS heap/RSS drift.
 * Usage: node tools/verify/soak.js [seconds]
 * For long soaks run with a larger budget (e.g. 3600) under supervision.
 */

const { loadBridgeModule, resolveEngineExe, makeTempDir, rmSafe, delay, DaemonProcess } = require('./lib.cjs');

const seconds = Math.max(1, Math.round(Number(process.argv[2]) || 15));
const M = loadBridgeModule();
const exePath = resolveEngineExe();
const stateDir = makeTempDir('joefish-soak-state-');
const daemon = new DaemonProcess({ exePath, stateDir, cwd: stateDir });

let exitCode = 0;

(async () => {
  global.window = {
    joefishDesktop: {
      engineReset: (p) => daemon.request({ ...p, cmd: 'reset' }),
      engineStep: (p) => daemon.request({ ...p, cmd: 'step' }),
    },
  };

  const b = new M.Section3Bridge();
  const targets = [];
  for (let i = 0; i < 8; i++) {
    targets.push({
      id: i + 1,
      name: 'Fish ' + i,
      payoutOdds: [1.85, 5, 15.5, 175, 300][i % 5],
      hitPoints: 100,
      x: 80 + i * 100,
      y: 120 + (i % 4) * 90,
    });
  }

  const mem = () => process.memoryUsage();
  const m0 = mem();
  const deadline = Date.now() + seconds * 1000;
  let ticks = 0;
  while (Date.now() < deadline) {
    for (const t of targets) if (Math.random() < 0.3) b.observeDamage(t.id, 0.75);
    b.noteKills(Math.floor(Math.random() * 3));
    b.tickStep({ targets: targets.map((t) => ({ ...t })), chips: 200, bet: 1, minBankroll: 10 });
    ticks += 1;
    await delay(50);
  }
  await b._syncChain;
  const m1 = mem();
  const rssDeltaMb = Math.round(((m1.rss - m0.rss) / 1048576) * 10) / 10;
  const heapDeltaMb = Math.round(((m1.heapUsed - m0.heapUsed) / 1048576) * 10) / 10;
  console.log(
    `SOAK OK: ${ticks} ticks in ${seconds}s, daemonHealthy=${b.daemonHealthy}, ` +
      `shadow=${b._shadowAgree}/${b._shadowDisagree}, rssDelta=${rssDeltaMb}MB heapDelta=${heapDeltaMb}MB, ` +
      `posteriors=${b.posteriors.size}`
  );
  if (b.daemonHealthy !== true) throw new Error('daemon unhealthy at end of soak: ' + b.lastDaemonError);
  const bye = await daemon.request({ cmd: 'shutdown' }, 5000);
  if (!bye.ok) throw new Error('shutdown failed');
  const exit = await daemon.waitForExit(5000);
  if (!exit || exit.code !== 0) throw new Error('daemon exit not clean: ' + JSON.stringify(exit));
})()
  .catch((err) => {
    exitCode = 1;
    console.error('SOAK FAILED:', err && err.stack ? err.stack : err);
  })
  .finally(() => {
    try {
      daemon.kill();
    } catch {}
    rmSafe(stateDir);
    process.exit(exitCode);
  });
