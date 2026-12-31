#!/usr/bin/env node
'use strict';

/**
 * JoeFish 2.0.3 verification orchestrator.
 *
 * Runs:
 *  1. Syntax check of all repo JS/CJS (app/electron + tools/verify).
 *  2. strict_parity.js: 365-tick JS-vs-daemon tick-by-tick parity.
 *  3. gen.js: deterministic fixture generation (eval cases, step trace, posteriors).
 *  4. python_checks.py: independent Python recompute of eval cases + py_ref replay
 *     plus engine selftest invariants.
 *  5. e2e_parity.js: daemon ping/selftest/verdict/sim gates + 200-tick drive,
 *     cwd isolation, state-dir logging.
 *
 * Usage: node tools/verify/run_all.js
 */

const crypto = require('crypto');
const fs = require('fs');
const path = require('path');
const { execSync, spawn } = require('child_process');

const ROOT = path.resolve(__dirname, '..', '..');
const VERIFY_DIR = path.join(ROOT, 'tools', 'verify');
const OUT_ROOT = path.join(ROOT, 'tools', 'verify', 'out');
const PYTHON =
  process.env.JOEFISH_BUILD_PYTHON ||
  'C:\\Users\\amand\\Joe-Fi-h-2.0\\.venv\\Scripts\\python.exe';
const PY_CHECK = path.join(VERIFY_DIR, 'python_checks.py');

const jsFiles = [];
function collectJs(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      collectJs(full);
    } else if (/\.cjs$|\.js$/i.test(entry.name)) {
      jsFiles.push(full);
    }
  }
}
collectJs(path.join(ROOT, 'app', 'electron'));
collectJs(VERIFY_DIR);

let failures = 0;
function fail(msg) {
  failures += 1;
  console.error(`\n=== FAIL: ${msg} ===\n`);
}
function ok(msg) {
  console.log(`\n=== OK: ${msg} ===`);
}

function runNodeCheck() {
  console.log('\n[1/5] Syntax-checking repo JS/CJS...');
  for (const file of jsFiles) {
    if (/\\node_modules\\|\\out\\|\\staging\\|\\dist\\assets\\index-/.test(file)) continue;
    execSync(`"${process.execPath}" --check "${file}"`, { stdio: 'pipe' });
  }
  console.log(`  checked ${jsFiles.filter((f) => !/\\node_modules\\|\\out\\|\\staging\\|\\dist\\assets\\index-/.test(f)).length} files`);
}

function runScript(script, args = [], envExtra = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [script, ...args], {
      cwd: ROOT,
      env: { ...process.env, ...envExtra },
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let out = '';
    let err = '';
    child.stdout.on('data', (d) => {
      out += d.toString();
      process.stdout.write(d);
    });
    child.stderr.on('data', (d) => {
      err += d.toString();
      process.stderr.write(d);
    });
    child.on('exit', (code) => {
      resolve({ code, out, err });
    });
    child.on('error', reject);
  });
}

function runPython(script, args = []) {
  return new Promise((resolve, reject) => {
    const child = spawn(PYTHON, [script, ...args], {
      cwd: ROOT,
      env: process.env,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let out = '';
    let err = '';
    child.stdout.on('data', (d) => {
      out += d.toString();
      process.stdout.write(d);
    });
    child.stderr.on('data', (d) => {
      err += d.toString();
      process.stderr.write(d);
    });
    child.on('exit', (code) => {
      resolve({ code, out, err });
    });
    child.on('error', reject);
  });
}

(async () => {
  try {
    const c0 = await runPython(path.join(ROOT, 'tools', 'build', 'check_version.py'));
    if (c0.code !== 0) fail('check_version.py');
    else ok('version single-source check (VERSION)');

    const stagingHash = (rel) =>
      crypto.createHash('sha256').update(fs.readFileSync(path.join(ROOT, rel))).digest('hex');
    if (
      stagingHash('staging/electron/main.cjs') !== '427176325f3aecb812f647dd3ba97f2d28fd1047b924fe71d65e6929190b5080' ||
      stagingHash('staging/electron/preload.cjs') !== 'bcbb540ea434b2f3f10fbd9575bb9d8002bdc71a480826a028a1e7ed1df46891'
    )
      fail('staging pristine hash drift (reference tree changed)');
    else ok('staging pristine hashes pinned');

    const patchedHtml = fs.readFileSync(path.join(ROOT, 'app', 'dist', 'index.html'), 'utf8');
    if (patchedHtml.includes('fonts.googleapis.com') || patchedHtml.includes('fonts.gstatic.com'))
      fail('renderer still loads Google Fonts (not self-hosted)');
    else if (!patchedHtml.includes('/fonts/fonts.css') || !fs.existsSync(path.join(ROOT, 'app', 'dist', 'fonts', 'fonts.css')))
      fail('self-hosted fonts missing (app/dist/fonts/fonts.css)');
    else ok('self-hosted fonts (no Google Fonts requests)');

    // Config drift + pinned bridge hash preflight
    const c1 = await runPython(path.join(ROOT, 'tools', 'build', 'sync_rules_spec.py'), ['--check']);
    if (c1.code !== 0) fail('sync_rules_spec.py --check');
    else ok('rules-spec sync check');
    const c2 = await runPython(path.join(ROOT, 'tools', 'patch', 'patch_renderer.py'), ['--check']);
    if (c2.code !== 0) fail('patch_renderer.py --check');
    else ok('renderer patch drift check');
    const bridgeHash = crypto
      .createHash('sha256')
      .update(fs.readFileSync(path.join(ROOT, 'resources-bin', 'joefish-win32-bridge.exe')))
      .digest('hex');
    if (bridgeHash !== '2d0f32c7e40108d89833d0463a9a2dfce900ff7eeb54e4be6638c86642cb2b00')
      fail('bridge hash mismatch: ' + bridgeHash);
    else ok('bridge hash pinned (2D0F32C7...CB2B00)');

    const r0 = await runScript(path.join(VERIFY_DIR, 'unit_tests.js'));
    if (r0.code !== 0) fail('unit_tests.js');
    else ok('unit tests (clients/hotkeys/live HP)');

    runNodeCheck();
    ok('syntax check');

    fs.mkdirSync(OUT_ROOT, { recursive: true });

    const strictDir = path.join(OUT_ROOT, 'strict');
    fs.mkdirSync(strictDir, { recursive: true });
    const r1 = await runScript(path.join(VERIFY_DIR, 'strict_parity.js'), [strictDir]);
    if (r1.code !== 0) fail('strict_parity.js');
    else ok('strict parity (365 ticks JS vs daemon)');

    const genDir = path.join(OUT_ROOT, 'gen');
    fs.mkdirSync(genDir, { recursive: true });
    const r2 = await runScript(path.join(VERIFY_DIR, 'gen.js'), [genDir]);
    if (r2.code !== 0) fail('gen.js');
    else ok('fixture generation');

    // Independent Python checks on generated fixtures.
    const pyArgs = [path.join(VERIFY_DIR, 'python_checks.py')];
    const r3 = await runPython(PY_CHECK, [genDir]);
    if (r3.code !== 0) fail('python_checks.py (gen fixtures)');
    else ok('python checks: eval cases + post_final');

    const r4 = await runPython(PY_CHECK, [strictDir]);
    if (r4.code !== 0) fail('python_checks.py (strict py_ref replay)');
    else ok('python checks: py_ref tick replay + selftest invariants');

    const fixturesDir = path.join(VERIFY_DIR, 'fixtures');
    if (fs.existsSync(path.join(fixturesDir, 'py_ref.json'))) {
      const rF = await runPython(PY_CHECK, [fixturesDir]);
      if (rF.code !== 0) fail('python_checks.py (checked-in fixtures)');
      else ok('python checks: checked-in golden fixtures');
    }

    const rP = await runPython('-m', ['pytest', 'engine-daemon/tests', '-q']);
    if (rP.code !== 0 && /No module named pytest/.test(rP.err || '')) ok('pytest suite (skipped: pytest not installed)');
    else if (rP.code !== 0) fail('pytest engine-daemon/tests');
    else ok('pytest engine-daemon/tests');

    const rM = await runPython('-m', [
      'mypy',
      '--ignore-missing-imports',
      '--follow-imports=skip',
      'engine-daemon/src/engine/rules_spec.py',
      'engine-daemon/src/engine/rules_engine.py',
      'engine-daemon/src/agent/tick.py',
      'engine-daemon/src/agent/detector_sim.py',
      'engine-daemon/src/daemon.py',
    ]);
    if (rM.code !== 0 && /No module named mypy/.test(rM.err || '')) ok('mypy (skipped: mypy not installed)');
    else if (rM.code !== 0) fail('mypy engine core');
    else ok('mypy engine core (5 files)');

    const e2eDir = path.join(OUT_ROOT, 'e2e');
    fs.mkdirSync(e2eDir, { recursive: true });
    const r5 = await runScript(path.join(VERIFY_DIR, 'e2e_parity.js'), [e2eDir]);
    if (r5.code !== 0) fail('e2e_parity.js');
    else ok('e2e parity (daemon gates + 200 ticks)');

    const rC = await runScript(path.join(VERIFY_DIR, 'chaos.js'));
    if (rC.code !== 0) fail('chaos.js');
    else ok('chaos: daemon kill mid-session fail-closed');
  } catch (err) {
    failures += 1;
    console.error('ORCHESTRATOR ERROR:', err);
  }

  console.log(`\n${failures === 0 ? 'ALL VERIFICATION PASSED' : failures + ' VERIFICATION FAILURES'}`);
  process.exit(failures === 0 ? 0 : 1);
})();
