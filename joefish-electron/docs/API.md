# API reference

## Preload bridge `window.joefishDesktop`

All methods return promises; engine/bridge failures resolve fail-closed with
`{ ok: false, error }` (never a synthesized success).

| Method | IPC channel | Notes |
| --- | --- | --- |
| `getBridgeStatus(title?)` | `desktop:get-bridge-status` | ping/inspect; includes `bridgeVersion`, `bridgeStats` (RTT p50/p95/max), `totalNativeShotsDispatched` |
| `fireWin32Shot(payload)` / `testWin32Shot(payload)` | `desktop:fire-shot` / `desktop:test-shot` | payloads clamped in main; 25 ms fire interlock |
| `releaseWin32Input()` | `desktop:release-input` | |
| `measureBridgeLatency()` | `desktop:measure-bridge-latency` | single ping RTT |
| `scanRoiWithWindowsOcr(pngBase64)` | `desktop:ocr-scan-roi` | WinRT OCR; oversized payloads rejected |
| `setVoiceTriggersEnabled(enabled, confidence?)` | `desktop:set-voice-triggers` | SAPI5, confidence clamped 0.10–0.95 |
| `syncGlobalHotkeys(hotkeys, options)` | `desktop:sync-hotkeys` | returns registered accelerator map |
| `getHotkeyDiagnostics()` | `desktop:get-hotkey-diagnostics` | `{conflicts, history}` |
| `exportHotkeyProfile(hotkeys, options)` / `importHotkeyProfile(json)` | `desktop:hotkeys-*-profile` | validated profile round-trip |
| `setMiniHudMode(enabled)` | `desktop:set-mini-hud` | taskbar pill toggle |
| `minimizeWindow()` | `desktop:minimize-window` | |
| `getLastPickedWindowName()` / `getLastPickedSource()` | `desktop:get-last-picked-*` | picker results |
| `getDiagnostics()` | `desktop:get-diagnostics` | versions, hashes, permissions, flags, update channel |
| `exportSupportBundle()` | `desktop:export-support-bundle` | writes redacted JSON under `userData/support/` |
| `getMediaAccessStatus(media)` | `desktop:get-media-access-status` | camera/microphone/screen via systemPreferences |
| `engineStatus/Reset/Step/Eval/Prune/Verdict/Sim/Selftest` | `engine:*` | daemon commands; step is rate-limited + tank-sanitized; verdict/sim report paths confined to the engine state dir |

Events: `onGlobalHotkey(cb)` (`desktop:global-hotkey`), `onVoiceStatus(cb)`
(`desktop:voice-status`). Both return unsubscribe functions.

## Engine daemon protocol (stdio, newline-delimited JSON)

One request per line; every request accepts `stateDir`. Responses echo `id`.

| `cmd` | Purpose |
| --- | --- |
| `ping` | liveness + daemon `version` (main rejects version mismatches) |
| `reset` | build engine/session; acquires the state-dir lock |
| `step` | one Section 3 tick (`tank`, `observedDmg`, `flashes`, `kills`, `sess`, `weapons`, `bossInBand`, `events_out` capture) |
| `eval` | pure `_eval` for parity checks (no side effects) |
| `prune` | pattern pruning → `disabled.json` (atomic write) |
| `verdict` | fail-closed verdict gate (missing/low-confidence reports rejected unless `force`) |
| `sim` | simulation behind the verdict gate; ticks clamped in main |
| `selftest` | full invariants: priors, bet neutrality, base-bet payout, stop-loss, prune/verdict gates |
| `shutdown` | graceful exit 0 |

## Picker bridge `window.pickerApi`

`getSources()` (invoke), `selectSource(id)` / `cancel()` (send). Only the
active picker's own main frame may call these channels.

## Diagnostics & feature flags

`getDiagnostics()` returns versions, SHA-256 of bridge/engine executables,
bridge RTT stats, media permission states, hotkey conflicts/history, feature
flags, and the update channel (`none` unless `updateFeedUrl` is configured).

Flags live in `<userData>/feature-flags.json`:
`{ schemaVersion, enableDevTools, telemetry, logLevel, updateFeedUrl }`.
`JOEFISH_ENABLE_DEVTOOLS=1` forces DevTools on; `JOEFISH_DISABLE_GPU=1`
disables GPU acceleration. Main-process logs rotate under `<userData>/logs/`;
a heartbeat status file is maintained at `<userData>/status.json`.
