'use strict';

const { spawn } = require('child_process');

/**
 * Offline Windows SAPI5 voice trigger controller:
 * "joe fish" => START, "whoa" / "whoa joe" / "stop joe" => STOP.
 * Uses System.Speech via a hidden PowerShell process; all failures report OFF.
 */
function createVoiceController({ releaseInput, sendToRenderer, platform = process.platform, spawnImpl = spawn }) {
  let voiceProc = null;

  const stop = () => {
    if (!voiceProc) return;
    const proc = voiceProc;
    voiceProc = null;
    try { proc.kill(); } catch {}
  };

  const setEnabled = (enabled, confidence = 0.55) => {
    const conf = Math.min(0.95, Math.max(0.1, Number(confidence) || 0.55));
    const notify = (status) => {
      try { sendToRenderer('desktop:voice-status', status); } catch {}
    };

    if (!enabled) {
      stop();
      notify('OFF');
      return { ok: true, engine: 'OFF' };
    }
    if (platform !== 'win32') {
      return { ok: false, engine: 'WEB_SPEECH_FALLBACK' };
    }

    stop();
    try {
      const psVoice = [
        'Add-Type -AssemblyName System.Speech',
        '$rec = New-Object System.Speech.Recognition.SpeechRecognitionEngine',
        '$choices = New-Object System.Speech.Recognition.Choices',
        '$choices.Add(@("joe fish","whoa","whoa joe","stop joe"))',
        '$gb = New-Object System.Speech.Recognition.GrammarBuilder($choices)',
        '$rec.LoadGrammar((New-Object System.Speech.Recognition.Grammar($gb)))',
        '$rec.SetInputToDefaultAudioDevice()',
        'Write-Output \'{"status":"LISTENING_WIN32"}\'',
        'while ($true) {',
        '  $res = $rec.Recognize()',
        `  if ($res -and $res.Confidence -ge ${conf.toFixed(2)}) {`,
        '    $t = $res.Text.ToLower()',
        '    if ($t -match "whoa|stop") { Write-Output (\'{"action":"STOP","phrase":"\' + $t + \'"}\') }',
        '    elseif ($t -match "joe fish") { Write-Output (\'{"action":"START","phrase":"\' + $t + \'"}\') }',
        '  }',
        '}',
      ].join('\n');

      const proc = spawnImpl('powershell.exe', ['-NoProfile', '-NonInteractive', '-WindowStyle', 'Hidden', '-Command', psVoice], {
        windowsHide: true,
        stdio: ['ignore', 'pipe', 'ignore'],
      });
      voiceProc = proc;

      let buf = '';
      proc.stdout.on('data', (chunk) => {
        if (voiceProc !== proc) return;
        buf += chunk.toString('utf8');
        let idx;
        while ((idx = buf.indexOf('\n')) !== -1) {
          const line = buf.slice(0, idx).trim();
          buf = buf.slice(idx + 1);
          if (!line.startsWith('{')) continue;
          try {
            const msg = JSON.parse(line);
            if (msg.status) notify(msg.status);
            if (msg.action === 'STOP') {
              Promise.resolve(releaseInput()).catch(() => {});
              sendToRenderer('desktop:global-hotkey', 'STOP');
            } else if (msg.action === 'START') {
              sendToRenderer('desktop:global-hotkey', 'START');
            }
          } catch {}
        }
      });

      proc.on('exit', () => {
        if (voiceProc === proc) {
          voiceProc = null;
          notify('OFF');
        }
      });
      proc.on('error', () => {
        if (voiceProc === proc) {
          voiceProc = null;
          notify('ERROR');
        }
      });

      return { ok: true, engine: 'WINDOWS_SAPI5', confidence: conf };
    } catch {
      voiceProc = null;
      return { ok: false, engine: 'WEB_SPEECH_FALLBACK' };
    }
  };

  return { setEnabled, stop, isRunning: () => Boolean(voiceProc) };
}

module.exports = { createVoiceController };
