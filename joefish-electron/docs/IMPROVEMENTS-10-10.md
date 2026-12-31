# JoeFish 2.0.3 — 10/10 improvement pass

Twenty additional improvements implemented on top of the modular Electron
refactor, onedir engine, deterministic renderer patching, and checked-in
verification tooling. Every item below is implemented in this tree and
covered by `npm run verify` and/or the installed-app smoke test
(`tools/verify/smoke_cdp.js`).

1. **Electron fuses hardening** — `tools/build/flip_fuses.cjs` flips all eight
   V1 fuses to hardened values (no RunAsNode, cookie encryption, no NODE_OPTIONS
   / CLI inspect, embedded ASAR integrity validation, only-load-app-from-ASAR,
   no browser-process V8 snapshot, no file-protocol extra privileges).
2. **Production DevTools gated** — the View menu only exposes DevTools when
   `JOEFISH_ENABLE_DEVTOOLS=1` is set in the environment.
3. **No `debug.log` pollution** — `--disable-logging` + log-level 3 switches,
   installer/uninstaller delete any stale `debug.log`, `.gitignore` covers it.
4. **Main-process fault logging** — `unhandledRejection` / `uncaughtException`
   handlers log instead of dying silently.
5. **Protocol method restriction** — `app://` handler answers GET/HEAD only
   (405 otherwise); HEAD returns headers without a body.
6. **Static cache policy** — hashed/vendor assets are `immutable` for a year,
   `index.html` is `no-cache`, so upgrades can never serve a stale shell.
7. **Picker navigation lockdown** — the sandboxed picker may only navigate to
   its exact `picker.html` file URL; `will-redirect` is guarded the same way
   on both windows.
8. **IPC shot-payload sanitization** — `desktop:fire-shot` / `desktop:test-shot`
   payloads are type-checked, numerics clamped to safe ranges, mode validated
   against the uppercase-enum shape, titles length-capped.
9. **Hotkey accelerator allowlist** — only F1–F12 and modifier chords ending in
   a letter/digit/F-key/navigation key are accepted as global accelerators.
10. **OCR payload size limit** — base64 ROI payloads over ~21 MB decoded are
    rejected fail-closed before touching disk.
11. **Engine spawn backoff** — the daemon client backs off exponentially
    (250 ms → 5 s cap) after spawn/exit failures and resets on the first valid
    response, preventing spawn storms.
12. **Bridge queue bound** — more than 64 in-flight bridge commands fail closed
    immediately instead of growing the FIFO without limit.
13. **Authenticode signing hook** — `tools/build/sign.ps1` signs the EXE and
    installer when `JOEFISH_SIGN_PFX` (+ password/timestamp/signtool) are set;
    a no-op with a warning otherwise, so the hook is ready for a certificate.
14. **Installer preflight** — `compile_installer.ps1` verifies every required
    payload file (presence + non-zero size) and the pinned bridge SHA-256
    before invoking makensis.
15. **Shell-agnostic hashing in build scripts** — `.NET` SHA-256 helpers replace
    `Get-FileHash` in `build_engine.ps1`, `build_release.ps1`, and
    `compile_installer.ps1`, so builds cannot die on shell cmdlet availability.
16. **Repo-checked-in smoke test** — `tools/verify/smoke_cdp.js` replaces the
    old %TEMP% script and additionally asserts sandboxed preload, CSP header
    presence, and picker-window/`pickerApi` behaviour.
17. **Unit tests for the extracted clients** — `tools/verify/unit_tests.js`
    covers stateDir pinning, fail-closed unavailability, spawn backoff,
    bridge timeout-restart FIFO safety, and queue-full rejection with fake
    child processes (no Electron/display needed).
18. **Unit tests for live-CV shaping** — `liveHitPointsFor` / `setLiveTargets`
    class-scaling (min = 100 HP, capped at 1200), explicit-HP preservation,
    and blocker detection are pinned by tests.
19. **Config drift checks in `npm run verify`** — `run_all.js` now also runs
    the rules-spec sync check, the deterministic renderer-patch check, the
    unit tests, and a pinned bridge-hash verification before the parity runs.
20. **Documentation** — root `README.md` (architecture, build, verify, install,
    limitations) plus this list and a `.gitignore` for build/test artifacts.

## Honest residual limitations (external, not code defects)

- **No Authenticode certificate** is available in this environment; binaries
  are unsigned until `JOEFISH_SIGN_PFX` is provided (hook implemented, item 13).
- **Shared legacy `$INSTDIR`** with `Uninstall JoeFish 2.1 Sovereign.exe` must
  be preserved by requirement; the 2.0 installer/uninstaller only ever touch
  their own scoped files.
- **Upstream renderer is a minified Vite bundle** (no source in this tree);
  Section 3 integration is applied by the deterministic, hash-pinned
  pristine→patched script (`tools/patch/patch_renderer.py`) instead of a
  source rebuild.
