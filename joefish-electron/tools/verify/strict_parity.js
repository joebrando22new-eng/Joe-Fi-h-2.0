'use strict';

/**
 * Strict tick-by-tick parity: JS Section 3 mirror vs frozen Python daemon.
 *
 * Drives a deterministic 365-tick scenario covering normal play, overkill,
 * converge, session stop-loss, cold disarm/rearm, lull, depletion, and
 * boss-in-band override. Every tick compares shot choice, floats, posteriors,
 * armed/coldRun, events, and session gates against the daemon response.
 *
 * Writes py_ref.json and py_post_final.json into <outDir> for the independent
 * Python replay check (tools/verify/python_checks.py).
 */

const fs = require('fs');
const path = require('path');
const {
  loadBridgeModule,
  resolveEngineExe,
  makeTempDir,
  rmSafe,
  delay,
  DaemonProcess,
} = require('./lib.cjs');

const outDir = path.resolve(process.argv[2] || makeTempDir('joefish-strict-out-'));
fs.mkdirSync(outDir, { recursive: true });

const M = loadBridgeModule();
const exePath = resolveEngineExe();
const stateDir = makeTempDir('joefish-strict-state-');
const daemon = new DaemonProcess({ exePath, stateDir, cwd: stateDir });
const lastStepResp = new Map();

global.window = {
  joefishDesktop: {
    engineReset: (p) => daemon.request({ ...p, cmd: 'reset' }),
    engineStep: async (p) => {
      const r = await daemon.request({ ...p, cmd: 'step' });
      lastStepResp.set(p.tick, r);
      return r;
    },
  },
};

let seed = 987654321;
function rnd() {
  seed = (seed * 1664525 + 1013904223) >>> 0;
  return seed / 4294967296;
}
function rint(a, b) {
  return a + Math.floor(rnd() * (b - a + 1));
}

let exitCode = 0;
let bridge = null;

(async () => {
    bridge = new M.Section3Bridge();
  bridge.session.startChipsDollars = 200; // at betD=1 -> startChips=20000 chip units
  let nextId = 1;
  const targets = [];
  const addFish = (kind) => {
    const defs = {
      min: ['Lucky Carp', 1.85],
      mid: ['Jade Snapper', 5.0],
      big: ['Golden Lotus Koi', 15.5],
      dragon: ['Thunder Dragon', 175],
      toad: ['Imperial Golden Toad', 300],
      cheapToad: ['Golden Frog', 235], // odds>=230 -> toad class, high prior mu -> negative EV
    };
    const [name, odds] = defs[kind];
    targets.push({
      id: nextId++,
      name,
      payoutOdds: odds,
      hitPoints: 100,
      x: rint(60, 900),
      y: rint(120, 520),
      isBlocker: false,
    });
  };

  const phases = [
    [0, 30, 'normal'],
    [30, 36, 'overkill_converge'],
    [36, 46, 'session_stop_loss'],
    [46, 105, 'cold_disarm_cheap_toads'],
    [105, 145, 'rearm_mixed'],
    [145, 260, 'lull_no_kills'], // 115 ticks with 0 kills -> lull at tick>=100 & sum(killsWindow)<2
    [260, 295, 'depletion_3_fish'],
    [295, 320, 'depletion_boss_in_band'],
    [320, 365, 'rearm_after_disarm'],
  ];

  const pyRef = [];

  for (let s = 0; s < 365; s++) {
    const tickNum = s + 1;
    const phaseLabel = phases.find(([a, z]) => s >= a && s < z)?.[2] || 'normal';
    let kills = phaseLabel === 'lull_no_kills' ? 0 : rint(0, 3);
    let chipsD = 200;

    if (
      phaseLabel === 'normal' ||
      phaseLabel === 'overkill_converge' ||
      phaseLabel === 'session_stop_loss' ||
      phaseLabel === 'rearm_mixed' ||
      phaseLabel === 'lull_no_kills' ||
      phaseLabel === 'rearm_after_disarm'
    ) {
      const keepMin = phaseLabel === 'lull_no_kills' ? 8 : 6;
      while (targets.length < keepMin) addFish(['min', 'mid', 'big', 'dragon', 'toad'][rint(0, 4)]);
      if (targets.length > 10) targets.splice(0, targets.length - 10);
      // Remove occasional fish but keep >=5 so no accidental depletion.
      if (targets.length > 5 && rnd() < 0.25) targets.splice(rint(0, targets.length - 1), 1);
      if (rnd() < 0.2) addFish(['min', 'mid', 'big', 'dragon'][rint(0, 3)]);
    } else if (phaseLabel === 'cold_disarm_cheap_toads') {
      targets.splice(0, targets.length);
      for (let i = 0; i < 6; i++) addFish('cheapToad');
      kills = 5; // avoid lull/depletion; tank size 6 >= 5
    } else if (phaseLabel === 'depletion_3_fish') {
      targets.splice(0, targets.length);
      for (let i = 0; i < 3; i++) addFish('mid');
      kills = 5;
    } else if (phaseLabel === 'depletion_boss_in_band') {
      targets.splice(0, targets.length);
      addFish('toad');
      // Push the toad's mu down so p_kill(2.25) >= 0.35 -> boss_in_band true.
      for (let k = 0; k < 40; k++) bridge.observeDamage(targets[0], 20.0);
      kills = 0; // depletion triggers but boss-in-band overrides it
    }

    if (!['cold_disarm_cheap_toads', 'depletion_boss_in_band'].includes(phaseLabel)) {
      for (const t of targets) {
        if (rnd() < 0.25) {
          const wid = ['STANDARD', 'LASER', 'CHAIN_LIGHTNING', 'FREEZE_BOMB', 'DRILL'][rint(0, 4)];
          bridge.observeDamage(t.id, 0.75 * M.S3_WEAPONS[wid].mult);
        }
      }
      if (phaseLabel === 'overkill_converge' || (s >= 15 && s <= 20)) {
        const t = targets[rint(0, targets.length - 1)];
        for (const seat of [1, 2, 3, 4]) bridge.recordFlash(t.x + rint(-5, 5), t.y + rint(-5, 5), seat);
      } else if (rnd() < 0.3 && targets.length) {
        const t = targets[rint(0, targets.length - 1)];
        bridge.recordFlash(t.x, t.y, 0);
      }
    }
    if (phaseLabel === 'depletion_boss_in_band') {
      bridge._pendingFlashes = bridge._pendingFlashes.filter((f) => f.tick < bridge.tick - 5);
      bridge.newFlashesSinceDaemon = bridge.newFlashesSinceDaemon.filter((f) => f.tick < bridge.tick - 5);
      // Apply enough engine-unit damage to bring toad mu low -> p_kill(2.25) >= freshPk.
      for (let k = 0; k < 30; k++) bridge.observeDamage(targets[0], 20.0);
    }

    if (phaseLabel === 'session_stop_loss') chipsD = 75;
    if (s === 330) bridge.setSessionStart(chipsD); // reset session baseline

    bridge.noteKills(kills);

    const preState = {
      tick: tickNum,
      chipsDollars: chipsD,
      betDollars: 1.0,
      killsForStep: bridge.killsThisInterval,
      session: bridge._sessionChips(bridge.session, bridge._chipScale(1.0)),
      tank: bridge.tankItemsFor(targets).map((it) => ({ fid: it.fid, cls: it.cls, odds: it.odds, x: it.x, y: it.y })),
      observedDmg: JSON.parse(JSON.stringify(bridge.obsDeltaSinceDaemon)),
      newFlashes: bridge.newFlashesSinceDaemon.map((f) => ({ tick: f.tick, seat: f.seat, x: f.x, y: f.y })),
    };

    const res = bridge.tickStep({
      targets: targets.map((t) => ({ ...t })),
      chips: chipsD,
      bet: 1.0,
      minBankroll: 10,
    });

    for (let w = 0; w < 400; w++) {
      if (lastStepResp.has(tickNum)) break;
      await delay(5);
    }
    await bridge._syncChain;
    const dr = lastStepResp.get(tickNum);
    if (!dr || !dr.ok) throw new Error('Daemon step failed at tick ' + tickNum + ': ' + JSON.stringify(dr));

    const jShot = res.shot;
    const dShot = dr.shot;
    if ((jShot === null) !== (dShot === null)) {
      throw new Error(
        `Shot null mismatch tick ${tickNum} (${phaseLabel}): JS=${JSON.stringify(
          jShot && { id: jShot.target_id, w: jShot.weapon, r: jShot.ratio, h: res.holdReason }
        )} D=${JSON.stringify(dShot)}`
      );
    }
    if (jShot) {
      if (
        jShot.target_id !== dShot.target_id ||
        jShot.weapon !== dShot.weapon ||
        jShot.cost !== dShot.cost ||
        jShot.bet !== dShot.bet
      ) {
        throw new Error(`Shot field mismatch tick ${tickNum}: JS=${JSON.stringify(jShot)} D=${JSON.stringify(dShot)}`);
      }
      if (
        Math.abs(jShot.ratio - dShot.ratio) > 1e-10 ||
        Math.abs(jShot.ev - dShot.ev) > 1e-8 ||
        Math.abs(jShot.p_kill - dShot.p_kill) > 1e-12
      ) {
        throw new Error(
          `Shot float mismatch tick ${tickNum}: JS=${jShot.ratio},${jShot.ev},${jShot.p_kill} D=${dShot.ratio},${dShot.ev},${dShot.p_kill}`
        );
      }
    }
    if (res.armed !== dr.armed || res.coldRun !== dr.coldRun) {
      throw new Error(
        `Armed/cold mismatch tick ${tickNum} (${phaseLabel}): JS=${res.armed},${res.coldRun} D=${dr.armed},${dr.coldRun}`
      );
    }
    const jsEv = res.events.map((e) => e.name).join(',');
    const dEv = (dr.events || []).map((e) => e.name).join(',');
    if (jsEv !== dEv) {
      throw new Error(`Events mismatch tick ${tickNum} (${phaseLabel}): JS=[${jsEv}] D=[${dEv}]`);
    }
    if (!!res.sessionHalted !== !!dr.sessionHalted || (res.sessionReason || null) !== (dr.sessionReason || null)) {
      throw new Error(
        `Session halt mismatch tick ${tickNum}: JS=${res.sessionHalted},${res.sessionReason} D=${dr.sessionHalted},${dr.sessionReason}`
      );
    }
    for (const k of Object.keys(dr.posteriors)) {
      const local = bridge.posteriors.get(Number(k));
      if (!local) throw new Error('Daemon posterior for missing local fid ' + k);
      const pd = dr.posteriors[k];
      if (Math.abs(local.mu - pd.mu) > 1e-10 || Math.abs(local.sigma - pd.sigma) > 1e-10 || local.hitsCount !== pd.hits) {
        throw new Error(
          `Posterior mismatch tick ${tickNum} fid ${k}: local=(${local.mu},${local.sigma},${local.hitsCount}) daemon=(${pd.mu},${pd.sigma},${pd.hits})`
        );
      }
    }

    pyRef.push({
      ...preState,
      js: {
        shot: jShot
          ? {
              target_id: jShot.target_id,
              weapon: jShot.weapon,
              ratio: jShot.ratio,
              ev: jShot.ev,
              cost: jShot.cost,
              bet: jShot.bet,
              p_kill: jShot.p_kill,
            }
          : null,
        events: res.events.map((e) => e.name),
        armed: res.armed,
        coldRun: res.coldRun,
        bossInBand: res.bossInBand,
        sessionHalted: !!res.sessionHalted,
        sessionReason: res.sessionReason || null,
      },
    });
  }

  const status = bridge.getStatus();
  console.log('Strict parity OK: 365 ticks matched between JS mirror and daemon. Final status:', JSON.stringify(status));

  bridge._syncChain = Promise.resolve();
  const gate = bridge.autoGate({ targets, chips: 200, bet: 0.5, minBankroll: 10, isHooked: false });
  console.log(
    'autoGate sample:',
    JSON.stringify({ allow: gate.allow, reason: gate.reason, weaponId: gate.weaponId, ratio: gate.ratio })
  );
  const cg = bridge.canLiveFire({ id: 999, x: 400, y: 300, oddsEstimate: 5 }, 200, 0.5, true);
  if (cg !== true && cg !== false) throw new Error('canLiveFire non-boolean');
  if (cg === false && !bridge.daemonHealthy) throw new Error('unexpected daemon health');
  bridge.daemonHealthy = false;
  if (bridge.canLiveFire({ id: 1, x: 100, y: 100, oddsEstimate: 15 }, 500, 0.05, true) !== false) {
    throw new Error('canLiveFire must fail closed when daemon unhealthy & hooked');
  }

  fs.writeFileSync(path.join(outDir, 'py_ref.json'), JSON.stringify(pyRef));
  fs.writeFileSync(
    path.join(outDir, 'py_post_final.json'),
    JSON.stringify(
      Object.fromEntries(
        Array.from(bridge.posteriors.entries()).map(([fid, p]) => [
          String(fid),
          { cls: p.cls, odds: p.odds, mu: p.mu, sigma: p.sigma, hits: p.hitsCount },
        ])
      )
    )
  );

  const bye = await daemon.request({ cmd: 'shutdown' }, 5000);
  if (!bye.ok || !bye.bye) throw new Error('Daemon shutdown response invalid: ' + JSON.stringify(bye));
  const exit = await daemon.waitForExit(5000);
  if (!exit || exit.code !== 0) throw new Error('Daemon did not exit 0: ' + JSON.stringify(exit));
  if (daemon.protocolErrors.length) throw new Error('Daemon protocol errors: ' + daemon.protocolErrors.join('; '));
  console.log('Daemon shutdown clean.');
})().catch((err) => {
  exitCode = 1;
  console.error('STRICT PARITY FAILED:', (err && err.stack) || err);
}).finally(() => {
  try { daemon.kill(); } catch { /* ignore */ }
  rmSafe(stateDir);
  process.exit(exitCode);
});
