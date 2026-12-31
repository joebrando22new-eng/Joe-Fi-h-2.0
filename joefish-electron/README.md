# JoeFish 2.0 — Electron 2.0.3

Unified fish-table command desktop app: Electron shell (Vite renderer),
native Win32 input bridge (`joefish-win32-bridge.exe`), and the Section 3
"Golden Toad" rules engine running as a Python daemon
(`resources/bin/engine/joefish-engine.exe`, PyInstaller onedir).

## Architecture

- `app/electron/main.cjs` — windows, `app://joefish` protocol, permission
  handlers, picker modal, IPC trust boundary (only the bundled main frame;
  only the active picker may use picker channels).
- `app/electron/lib/` — `engine-client.cjs` (stdio JSON daemon client with
  spawn backoff), `bridge-client.cjs` (FIFO native bridge client; a timed-out
  command restarts the helper so late replies can never be misattributed),
  `ocr.cjs` (WinRT OCR, size-capped), `voice.cjs` (SAPI5 triggers),
  `hotkeys.cjs` (allowlisted global accelerators).
- `app/dist/assets/section3-bridge.js` — synchronous JS mirror of the Python
  rules; numeric constants are generated from `shared/rules-spec.json` by
  `tools/build/sync_rules_spec.py` (single source of truth).
- `engine-daemon/` — authoritative Python rules (`rules_engine.py`), stdio
  daemon (`daemon.py`), sim/verdict/prune gates. All verdict/sim gates are
  fail-closed; the base-bet payout invariant is enforced by selftest.
- `tools/` — checked-in build/patch/verify tooling (no %TEMP% scripts):
  deterministic renderer patching from pinned pristine v2.0.2 inputs
  (`tools/pristine/`), NSIS installer inputs, vendored NSIS/rcedit/icon.

Security posture: sandboxed renderers (main + picker), context isolation,
locked-down CSP, GET-only `app://` serving with cache policy, navigation and
redirect guards, Electron fuses flipped to hardened values at build time
(`tools/build/flip_fuses.cjs`), clamped IPC payloads, and a running-process
guard in the installer/uninstaller that never kills user processes.

## Build

```powershell
npm run build:engine     # PyInstaller onedir -> resources-bin/engine
npm run patch:renderer   # regenerate patched renderer from pristine inputs
npm run build:release    # dir build + stamp + fuses + (optional sign) + NSIS
```

Optional Authenticode signing: set `JOEFISH_SIGN_PFX` (and optionally
`JOEFISH_SIGN_PASSWORD`, `JOEFISH_SIGN_TIMESTAMP`, `JOEFISH_SIGNTOOL`) before
`build:release`; without a certificate the signing hook warns and skips.

## Verify

```powershell
npm run verify           # syntax + config drift + unit tests + 365-tick
                         # JS-vs-daemon strict parity + Python independent
                         # replay/eval checks + e2e daemon gates
node tools/verify/smoke_cdp.js <JoeFish.exe> <port> <freshUserDataDir>
                         # installed-app smoke: sandbox/CSP, bridge ping
                         # only (never fire), engine selftest, fail-closed
                         # gates, picker check, clean exit, no leftovers
```

## Install

`release\\JoeFish-2.0.3-Setup-x64.exe` installs per-user to
`%LOCALAPPDATA%\\Programs\\JoeFish 2.0` with `JoeFish 2.0` shortcuts and a
`JoeFish-2.0` uninstall key. The installer aborts (exit 2, nothing written)
if a JoeFish process is already running from the install dir. It never
touches `Uninstall JoeFish 2.1 Sovereign.exe` or other JoeFish installs.

## Known limitations

- Unsigned binaries until a code-signing certificate is supplied (hook ready).
- The upstream renderer bundle is minified; Section 3 integration is applied
  by a deterministic, hash-pinned patch script rather than a source rebuild.
- See `docs/IMPROVEMENTS-10-10.md` for the full improvement list and the
  rationale for each remaining external constraint.
