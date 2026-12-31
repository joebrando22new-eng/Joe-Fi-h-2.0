# Architecture Decision Records

## ADR-001: Engine daemon ships as PyInstaller onedir, not onefile

Onefile extracts to `%TEMP%` and spawns a bootloader child on every launch.
Onedir (`COLLECT`) runs a single in-process executable from
`resources/bin/engine/`, starts faster, and keeps all state writes scoped to
the Electron `userData/engine` directory. The whole folder is packaged as an
extra resource; the uninstaller removes only that scoped folder.

## ADR-002: Hardened Electron fuses flipped at build time

`tools/build/flip_fuses.cjs` flips all eight fuses known to `@electron/fuses`
1.8 to hardened values after rcedit stamping (Electron 45 ships a ninth fuse
the library doesn't model; it is left at its default and the wire is
read-back verified). Embedded ASAR integrity validation is enabled, which
the packaged smoke test proves end-to-end (builder embeds the hash, rcedit
stamping preserves it, the app loads from ASAR only).

## ADR-003: Renderer changes via deterministic pristine→patched script

No upstream renderer sources exist in-tree, so Section 3 integration (and
later the sonar removal) is applied by `tools/patch/patch_renderer.py`:
pristine inputs are hash-pinned, every replacement must match exactly once,
and output hashes are pinned. Rejected alternative: editing the minified
bundle in place (unrepeatable, unverifiable).

## ADR-004: Version single-sourcing with drift checks

`VERSION` at the repo root is the source of truth. `check_version.py`
verifies `package.json`, `app/package.json`, the daemon version, the bridge
JS version, and the NSIS default; build scripts read `VERSION` for stamping,
manifest, and installer defines. A bump touches the five known locations and
fails verification until all match.

## ADR-005: Fail-closed native clients over optimistic recovery

Both native clients resolve `{ ok: false }` on every failure. The bridge
(protocol without request IDs) kills and restarts its helper on timeout so a
late FIFO reply can never be attributed to a later command; both clients
back off exponentially on spawn failure. The engine step path is
rate-limited and tank-sanitized in the main process, and report paths for
verdict/sim are confined to the engine state directory.
