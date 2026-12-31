'use strict';

function toElectronAccelerator(code) {
  if (!code || typeof code !== 'string') return null;
  if (/^F([1-9]|1[0-2])$/.test(code)) return code;
  // Modifier chords only, ending in a letter/digit/F-key/navigation key.
  // Rejects arbitrary strings that Electron would otherwise try to parse.
  const chord = /^(CommandOrControl|Control|Alt|Shift|Super)(\+(CommandOrControl|Control|Alt|Shift|Super))*\+([A-Za-z0-9]|F([1-9]|1[0-2])|Delete|Escape|Space|Tab|Backspace|Left|Right|Up|Down)$/;
  if (chord.test(code)) return code;
  return null;
}

function toQuickKeyAccelerators(code) {
  if (!code || typeof code !== 'string') return [];
  if (/^Digit([0-9])$/.test(code)) return [code.slice(5)];
  if (/^Numpad([0-9])$/.test(code)) return [`num${code.slice(6)}`];
  if (code === 'Equal' || code === 'NumpadAdd') return ['=', 'Plus'];
  if (code === 'Minus' || code === 'NumpadSubtract') return ['-'];
  if (code === 'BracketLeft') return ['['];
  if (code === 'BracketRight') return [']'];
  if (code === 'Escape') return ['Escape'];
  if (/^Key([A-Z])$/.test(code)) return [code.slice(3)];
  if (code === 'Space') return ['Space'];
  return [];
}

/**
 * Global OS-wide hotkeys (safe F-keys, Numpad, and optional top-row quick keys).
 * `getMainWindow` is evaluated at keypress time so closed/recreated windows never throw.
 */
function isValidHotkeyCode(code) {
  return (
    typeof code === 'string' &&
    code.length > 0 &&
    (toElectronAccelerator(code) !== null || toQuickKeyAccelerators(code).length > 0)
  );
}

function exportProfile(hotkeys = {}, options = {}) {
  return JSON.stringify(
    {
      version: 1,
      hotkeys: hotkeys && typeof hotkeys === 'object' ? hotkeys : {},
      options: { enableQuickKeys: Boolean(options && options.enableQuickKeys) },
    },
    null,
    2
  );
}

function importProfile(jsonText) {
  let parsed;
  try {
    parsed = JSON.parse(String(jsonText || ''));
  } catch {
    return { ok: false, error: 'INVALID_JSON' };
  }
  if (!parsed || typeof parsed !== 'object' || !parsed.hotkeys || typeof parsed.hotkeys !== 'object') {
    return { ok: false, error: 'INVALID_PROFILE' };
  }
  const hotkeys = {};
  for (const [k, v] of Object.entries(parsed.hotkeys)) {
    if (typeof k !== 'string' || k.length > 64) continue;
    if (isValidHotkeyCode(v)) hotkeys[k] = v;
  }
  const options = { enableQuickKeys: Boolean(parsed.options && parsed.options.enableQuickKeys) };
  return { ok: true, hotkeys, options };
}

function createHotkeyManager({ globalShortcut, getMainWindow, releaseInput, logger = console }) {
  let conflicts = [];
  let history = [];

  function register(hotkeys = {}, options = {}) {
    globalShortcut.unregisterAll();
    const registered = {};
    conflicts = [];

    const tryReg = (accel, action) => {
      if (!accel || registered[accel]) return;
      try {
        const ok = globalShortcut.register(accel, () => {
          history.push({ action, at: Date.now() });
          if (history.length > 20) history = history.slice(-20);
          if (action === 'STOP') {
            Promise.resolve(releaseInput()).catch(() => {});
          }
          const win = getMainWindow();
          if ((action === 'HOOK' || action === 'GOAL') && win && !win.isDestroyed()) {
            if (win.isMinimized()) win.restore();
            win.show();
            win.focus();
          }
          if (win && !win.isDestroyed()) {
            win.webContents.send('desktop:global-hotkey', action);
          }
        });
        if (ok) registered[accel] = action;
        else conflicts.push(accel);
      } catch (err) {
        conflicts.push(accel);
        logger.warn(`[Hotkeys] Failed to register ${accel}:`, err.message);
      }
    };

    // Always-safe F-keys & emergency stop chord
    tryReg(toElectronAccelerator(hotkeys?.stopBot) || 'F9', 'STOP');
    tryReg(toElectronAccelerator(hotkeys?.startBot) || 'F7', 'START');
    tryReg(toElectronAccelerator(hotkeys?.toggleBot), 'TOGGLE');
    tryReg('F7', 'START');
    tryReg('F9', 'STOP');
    tryReg('CommandOrControl+Shift+X', 'STOP');

    // Always register dedicated Numpad quick keys globally (zero typing interference)
    tryReg('num1', 'HOOK');
    tryReg('num2', 'SEAT');
    tryReg('num3', 'FIRE');
    tryReg('numadd', 'BET_UP');
    tryReg('numsub', 'BET_DOWN');
    tryReg('num4', 'WEAPON');
    tryReg('num5', 'GOAL');
    tryReg('num6', 'MODE');
    tryReg('num7', 'VOICE');
    tryReg('num8', 'MEASURE_LAG');
    tryReg('num9', 'STOP');
    tryReg('num0', 'TOGGLE');

    // Register top-row quick keys globally when a live window is hooked and quick keys are enabled
    if (options?.enableQuickKeys === true) {
      const quickBindings = [
        [hotkeys?.toggleWindowHook ?? 'Digit1', 'HOOK'],
        [hotkeys?.cycleSeat ?? 'Digit2', 'SEAT'],
        [hotkeys?.singleShot ?? 'Digit3', 'FIRE'],
        [hotkeys?.betIncrease ?? 'Equal', 'BET_UP'],
        [hotkeys?.betDecrease ?? 'Minus', 'BET_DOWN'],
        [hotkeys?.cycleWeapon ?? 'Digit4', 'WEAPON'],
        [hotkeys?.setGoal ?? 'Digit5', 'GOAL'],
        [hotkeys?.cycleFiringMode ?? 'Digit6', 'MODE'],
        [hotkeys?.toggleVoiceTriggers ?? 'Digit7', 'VOICE'],
        [hotkeys?.measureLag ?? 'Digit8', 'MEASURE_LAG'],
        [hotkeys?.stopQuickKey ?? 'Digit9', 'STOP'],
        [hotkeys?.stopEscape ?? 'Escape', 'STOP'],
        [hotkeys?.rpsIncrease ?? 'BracketRight', 'RPS_UP'],
        [hotkeys?.rpsDecrease ?? 'BracketLeft', 'RPS_DOWN'],
        [hotkeys?.toggleBot ?? 'Digit0', 'TOGGLE'],
      ];
      for (const [code, action] of quickBindings) {
        for (const accel of toQuickKeyAccelerators(code)) {
          tryReg(accel, action);
        }
      }
    }

    return registered;
  }

  return {
    register,
    unregisterAll: () => globalShortcut.unregisterAll(),
    getConflicts: () => conflicts.slice(),
    getHistory: () => history.slice(),
  };
}

module.exports = {
  toElectronAccelerator,
  toQuickKeyAccelerators,
  isValidHotkeyCode,
  exportProfile,
  importProfile,
  createHotkeyManager,
};
