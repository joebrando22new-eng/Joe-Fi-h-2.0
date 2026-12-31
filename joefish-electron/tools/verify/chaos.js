'use strict';

/**
 * Chaos test: kill the engine daemon mid-session and assert the renderer
 * bridge fails closed (daemonHealthy=false, canLiveFire=false) instead of
 * firing blind. Uses a throwaway daemon/state dir; never touches a live app.
 */

const { loadBridgeModule, resolveEngineExe, makeTempDir, rmSafe, delay, DaemonProcess } = require('./lib.cjs');

const M = loadBridgeModule();
const exePath = resolveEngineExe();
const stateDir = makeTempDir('joefish-chaos-state-');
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
  const targets = [
    { id: 1, name: 'Lucky Carp', payoutOdds: 1.85, hitPoints: 100, x: 100, y: 100 },
    { id: 2, name: 'Jade Snapper', payoutOdds: 5, hitPoints: 100, x: 300, y: 200 },
    { id: 3, name: 'Golden Lotus Koi', payoutOdds: 15.5, hitPoints: 100, x: 500, y: 300 },
    { id: 4, name: 'Thunder Dragon', payoutOdds: 175, hitPoints: 100, x: 700, y: 400 },
    { id: 5, name: 'Imperial Golden Toad', payoutOdds: 300, hitPoints: 100, x: 900, y: 500 },
  ];

  b.tickStep({ targets, chips: 200, bet: 1, minBankroll: 10 });
  await b._syncChain;
  await delay(100);
  if (b.daemonHealthy !== true) throw new Error('daemon not healthy before kill: ' + b.lastDaemonError);

  daemon.kill();
  await delay(300);

  b.tickStep({ targets, chips: 200, bet: 1, minBankroll: 10 });
  await b._syncChain;
  await delay(200);

  if (b.daemonHealthy !== false) throw new Error('daemonHealthy must be false after kill, got ' + b.daemonHealthy);
  if (b.canLiveFire(targets[0], 200, 1, true) !== false) throw new Error('canLiveFire must fail closed after daemon death');
  console.log('CHAOS OK: daemon killed mid-session -> fail-closed, canLiveFire=false, lastError=', b.lastDaemonError);
})()
  .catch((err) => {
    exitCode = 1;
    console.error('CHAOS FAILED:', err && err.stack ? err.stack : err);
  })
  .finally(() => {
    try {
      daemon.kill();
    } catch {}
    rmSafe(stateDir);
    process.exit(exitCode);
  });
