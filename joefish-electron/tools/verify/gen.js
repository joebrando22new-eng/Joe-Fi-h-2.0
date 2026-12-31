'use strict';

/**
 * Deterministic fixture generator for independent Python checks:
 *  - eval_cases.json: 600 random Section 3 _eval cases (JS mirror vs daemon).
 *  - step_trace.json: 180-tick full bridge trace for Python replay.
 *  - post_final.json: per-fid posterior final state.
 *
 * Uses only the frozen JS mirror + real daemon. Writes to <outDir>.
 */

const fs = require('fs');
const path = require('path');
const { loadBridgeModule, resolveEngineExe, makeTempDir, rmSafe, delay, DaemonProcess } = require('./lib.cjs');

const outDir = path.resolve(process.argv[2] || makeTempDir('joefish-gen-out-'));
fs.mkdirSync(outDir, { recursive: true });

const M = loadBridgeModule();
const exePath = resolveEngineExe();
const stateDir = makeTempDir('joefish-gen-state-');
const daemon = new DaemonProcess({ exePath, stateDir, cwd: stateDir });

let seed = 123456789;
function rnd() {
  seed = (seed * 1664525 + 1013904223) >>> 0;
  return seed / 4294967296;
}
function rint(a, b) {
  return a + Math.floor(rnd() * (b - a + 1));
}

let exitCode = 0;
(async () => {
    global.window = {
    joefishDesktop: {
      engineReset: (p) => daemon.request({ ...p, cmd: 'reset' }),
      engineStep: (p) => daemon.request({ ...p, cmd: 'step' }),
    },
  };

  // 1. eval cases
  const evalCases = [];
  for (let i = 0; i < 600; i++) {
    const cls = ['min', 'mid', 'big', 'dragon', 'toad'][rint(0, 4)];
    const odds = cls === 'min' ? 1.1 + rnd() * 1.5 : cls === 'mid' ? 3 + rnd() * 4 : cls === 'big' ? 9 + rnd() * 13 : cls === 'dragon' ? 150 + rnd() * 50 : 300 + rnd() * 200;
    const hist = [];
    const nh = rint(0, 40);
    for (let j = 0; j < nh; j++) hist.push(rnd() * 3.0);
    const betD = [0.05, 0.1, 0.25, 0.5, 1, 2.5, 5][rint(0, 6)];
    const chipsD = [8, 20, 50, 200, 1000, 5000][rint(0, 5)];
    const wId = ['STANDARD', 'LASER', 'CHAIN_LIGHTNING', 'FREEZE_BOMB', 'DRILL'][rint(0, 4)];
    const nt = rint(1, 3);
    const b = new M.Section3Bridge();
    const t = { id: 1000 + i, name: 'fish', payoutOdds: odds, hitPoints: 100, x: rint(50, 900), y: rint(100, 500) };
    const post = b.posteriorFor(t);
    for (const d of hist) post.observe(d, 0);
    const r = b.evalTarget(t, betD, nt, chipsD, wId);
    const cs = b._chipScale(betD);
    const chipsChips = Math.max(0, Math.floor(chipsD * cs.chipsPerDollar));
    const w = wId === 'STANDARD' ? null : M.S3_WEAPONS[wId];
    const rc = M.evalChips(post, 100, chipsChips, w, nt, b.costCapFrac, b.commitHorizon);
    evalCases.push({
      cls,
      odds,
      hist,
      betChips: 100,
      chipsChips,
      w: w ? { name: w.name, mult: w.mult, count: w.count, cooldown: 0 } : null,
      nT: nt,
      js: { ev: rc.ev, cost: rc.cost, pKill: rc.pKill, ratio: rc.ratio, mu: post.mu, sigma: post.sigma },
      jsDollarsEv: r.ev,
      dollarsPerChip: cs.dollarsPerChip,
    });
  }
  fs.writeFileSync(path.join(outDir, 'eval_cases.json'), JSON.stringify(evalCases));

  // 2. full step trace parity (180 ticks)
  const b = new M.Section3Bridge();
  b.session.startChipsDollars = 200;
  const trace = [];
  const targets = [];
  let nextId = 1;
  function spawnFish() {
    const kinds = [
      { name: 'Lucky Carp', payoutOdds: 1.85 },
      { name: 'Jade Snapper', payoutOdds: 5.0 },
      { name: 'Golden Lotus Koi', payoutOdds: 15.5 },
      { name: 'Thunder Dragon', payoutOdds: 175 },
      { name: 'Imperial Golden Toad', payoutOdds: 300 },
    ];
    const k = kinds[rint(0, 4)];
    targets.push({ id: nextId++, name: k.name, payoutOdds: k.payoutOdds, hitPoints: 100, x: rint(60, 900), y: rint(120, 520), isBlocker: false });
  }
  for (let i = 0; i < 8; i++) spawnFish();

  for (let stepIdx = 0; stepIdx < 180; stepIdx++) {
    const obsApplied = [];
    const flashesRecorded = [];
    for (const t of targets) {
      if (rnd() < 0.35) {
        const wid = ['STANDARD', 'LASER', 'CHAIN_LIGHTNING', 'FREEZE_BOMB', 'DRILL'][rint(0, 4)];
        const dmg = 0.75 * M.S3_WEAPONS[wid].mult;
        if (b.observeDamage(t.id, dmg)) {
          const fid = b.idToFid.get(String(t.id));
          obsApplied.push({ fid, dmg });
        }
      }
    }
    if (stepIdx % 6 === 3 || (stepIdx >= 20 && stepIdx <= 32)) {
      const t = targets[rint(0, targets.length - 1)];
      if (t) {
        for (const seat of [1, 2, 3]) {
          const fl = b.recordFlash(t.x + rint(-10, 10), t.y + rint(-10, 10), seat);
          flashesRecorded.push(fl);
        }
      }
    }
    if (rnd() < 0.5 && targets.length > 0) {
      const t = targets[rint(0, targets.length - 1)];
      const fl = b.recordFlash(t.x, t.y, 0);
      flashesRecorded.push(fl);
    }
    const killsInterval = rint(0, 3);
    b.noteKills(killsInterval);
    if (stepIdx % 11 === 5 && targets.length > 5) targets.splice(rint(0, targets.length - 1), 1);
    if (targets.length < 4 || (targets.length < 7 && rnd() < 0.35)) {
      const nAdd = rint(1, 4);
      for (let j = 0; j < nAdd; j++) spawnFish();
    }
    if (stepIdx === 100) b.setSessionStart(200);
    let chipsD = 200;
    if (stepIdx >= 40 && stepIdx <= 45) chipsD = 78;
    const betD = 1.0;

    const preKillsInterval = b.killsThisInterval;
    const res = b.tickStep({ targets: targets.map((t) => ({ ...t })), chips: chipsD, bet: betD, minBankroll: 10 });
    trace.push({
      tick: res.tick,
      chipsChips: res.chipsChips,
      betChips: res.betChips,
      killsForStep: preKillsInterval,
      flashesNew: flashesRecorded.map((f) => ({ tick: f.tick, seat: f.seat, x: f.x, y: f.y })),
      obsApplied,
      sessionChips: b._sessionChips(b.session, b._chipScale(betD)),
      tank: b.tankItemsFor(targets).map((it) => ({ fid: it.fid, cls: it.cls, odds: it.odds, x: it.x, y: it.y })),
      bossInBand: res.bossInBand,
      shot: res.shot
        ? {
            target_id: res.shot.target_id,
            weapon: res.shot.weapon,
            ratio: res.shot.ratio,
            ev: res.shot.ev,
            cost: res.shot.cost,
            bet: res.shot.bet,
            p_kill: res.shot.p_kill,
          }
        : null,
      topCandidate: res.topCandidate
        ? {
            target_id: res.topCandidate.target_id,
            weapon: res.topCandidate.weapon,
            ratio: res.topCandidate.ratio,
            p_kill: res.topCandidate.p_kill,
          }
        : null,
      events: res.events.map((e) => ({ name: e.name, strength: e.strength, redirect: e.redirect, ttl: e.ttl, hard: e.hard })),
      armed: res.armed,
      coldRun: res.coldRun,
      holdReason: res.holdReason,
    });
  }
  fs.writeFileSync(path.join(outDir, 'step_trace.json'), JSON.stringify(trace, null, 2));

  // 3. per-fid full observation history and initial priors
  const fidHist = {};
  for (const [fid, p] of b.posteriors.entries()) {
    fidHist[String(fid)] = { cls: p.cls, odds: p.odds, mu: p.mu, sigma: p.sigma, hitsCount: p.hitsCount };
  }
  fs.writeFileSync(path.join(outDir, 'post_final.json'), JSON.stringify(fidHist, null, 2));
  console.log('Generated', evalCases.length, 'eval cases and', trace.length, 'trace ticks in', outDir);

  const bye = await daemon.request({ cmd: 'shutdown' }, 5000);
  if (!bye.ok || !bye.bye) throw new Error('Daemon shutdown response invalid: ' + JSON.stringify(bye));
  const exit = await daemon.waitForExit(5000);
  if (!exit || exit.code !== 0) throw new Error('Daemon did not exit 0: ' + JSON.stringify(exit));
  console.log('Daemon shutdown clean.');
})().catch((err) => {
  exitCode = 1;
  console.error('GEN FAILED:', err);
}).finally(() => {
  try { daemon.kill(); } catch { /* ignore */ }
  rmSafe(stateDir);
  process.exit(exitCode);
});
