# Contributing / release runbook

## Prerequisites (Windows 10/11)

- Node 22 + npm, Python 3.12 (venv with `engine-daemon/requirements.txt` installed)
- No other tooling: NSIS, rcedit, and the app icon are vendored under `tools/bin`
  (hash-pinned in `tools/bin/tool-hashes.json`, verified at build time)

## Everyday verification

```powershell
npm run verify     # version + staging-hash + rules-spec/patch drift + bridge hash
                   # + self-hosted fonts + unit tests + syntax + 365-tick strict
                   # parity + Python replay/eval/robustness + golden fixtures
                   # + pytest + e2e daemon gates + chaos (daemon-kill fail-closed)
node tools/verify/soak.js 60          # optional 60s soak (memory/tick report)
node tools/verify/smoke_cdp.js <exe> <port> <freshUserDataDir>   # built-app smoke
```

Never test the native bridge with `fire` — smoke uses `ping`/`inspect`/`release` only.

## Changing Section 3 rules

1. Edit `shared/rules-spec.json` (the single source of truth).
2. Run `python tools/build/sync_rules_spec.py` (regenerates Python + JS constants).
3. Run `npm run verify` (drift checks fail until both sides are regenerated).

## Changing the renderer

The Vite bundle is minified with no upstream sources in-tree. Changes go through
`tools/patch/patch_renderer.py`: every replacement must match the pristine bundle
exactly once, and output SHA-256 pins (`EXPECTED_OUTPUT_SHA256`) are re-pinned
deliberately. Pristine inputs live in `tools/pristine/` — never edit them.

## Cutting a release

1. Bump `VERSION` (single source; `tools/build/check_version.py` guards the rest:
   both `package.json` files, daemon version, bridge JS version, NSIS default).
   Update the other locations to match, then run `npm run verify`.
2. `npm run build:release` — engine (PyInstaller onedir, pinned version checked),
   Electron dir build, ASAR golden-list check, rcedit stamp, fuses flip,
   optional Authenticode signing (`JOEFISH_SIGN_PFX` etc.), NSIS installer,
   `release/build-manifest.json`, `release/SHA256SUMS.txt`,
   `release/sbom.cyclonedx.json`, `release/update.json`.
3. Smoke the packaged build, then (app closed) install silently and smoke again.
4. Copy the installer to Downloads; record hashes in `CHANGELOG.md`.

## Rules that never bend

- Never kill a user-launched JoeFish/engine/bridge process; installers abort
  with exit 2 while the app runs from the install dir.
- Never touch other installs (`JoeFish 2.1 Sovereign`, `JoeFi$h`, v60 `JoeFish`)
  or push to GitHub `main`.
- `staging/` is the pristine v2.0.2 reference — read-only, hash-pinned in verify.
