# Changelog

## 2.0.3 (current)

### Architecture
- Electron main split into testable libs (`engine-client`, `bridge-client`,
  `ocr`, `voice`, `hotkeys`) plus `validation`, `logger`, `diagnostics`.
- Section 3 rules single-sourced in `shared/rules-spec.json`, generated into
  both the Python daemon and the JS mirror; deterministic renderer patching
  from pinned pristine v2.0.2 inputs.
- PyInstaller engine switched from onefile to onedir (single process, no
  temp extraction); spawn backoff + health checks on both native clients.

### Removed
- All sonar sound: dedicated sonar hook deleted, entire WebAudio alert
  engine silenced at the source (visual alerts retained), reticle/settings
  beepers muted, sonar UI labels retired, and every remaining "sonar"
  reference scrubbed from the shipped bundle (0 hits in dist/ASAR/binaries).

### Security & hardening
- Sandboxed main + picker windows, trusted-sender IPC, clamped payloads,
  rate-limited engine steps and fire interlock, report-path confinement.
- CSP locked down (self-hosted fonts; no Google Fonts requests), picker
  exact-URL navigation guard, protocol GET/HEAD-only with cache policy.
- Electron fuses flipped to hardened values and read-back verified;
  ASAR golden-list check; vendored-tool hash pins; SBOM + SHA256SUMS +
  update metadata generated per release.

### Verification
- `npm run verify`: version/staging pins, drift checks, unit tests, 365-tick
  JS↔daemon strict parity (shadow 365/0), independent Python replay/eval,
  golden fixtures, pytest, e2e gates, chaos fail-closed test.
- Installed-app smoke: sandbox/CSP/diagnostics/support-bundle/picker checks,
  0 native shots, clean exit.

### Known limitations
- Unsigned binaries until a code-signing certificate is supplied
  (`JOEFISH_SIGN_PFX` hook ready).
- Renderer remains a patched minified bundle (no upstream sources in-tree).
