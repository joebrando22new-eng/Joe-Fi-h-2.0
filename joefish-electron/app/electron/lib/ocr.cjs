'use strict';

const { spawn } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');

/**
 * Offline Windows 10/11 WinRT Windows.Media.Ocr.OcrEngine balance-ROI scanner.
 * Writes the PNG to a unique temp path and executes a fixed PowerShell script;
 * the temp file is always removed. Fails closed with `{ ok: false, error }`.
 */
async function scanRoiWithWindowsOcr(pngBase64, { platform = process.platform, spawnImpl = spawn } = {}) {
  if (platform !== 'win32' || typeof pngBase64 !== 'string' || !pngBase64.trim()) {
    return { ok: false, error: 'WINDOWS_OCR_UNAVAILABLE' };
  }
  if (pngBase64.length > 28000000) {
    return { ok: false, error: 'OCR_PAYLOAD_TOO_LARGE' };
  }
  const tmpPng = path.join(os.tmpdir(), `joefish_roi_${Date.now()}_${Math.random().toString(36).slice(2)}.png`);
  try {
    const buf = Buffer.from(pngBase64.replace(/^data:image\/png;base64,/, ''), 'base64');
    await fs.promises.writeFile(tmpPng, buf);
    const safePath = tmpPng.replace(/'/g, "''");
    const psScript = [
      "$ErrorActionPreference='Stop'",
      'Add-Type -AssemblyName System.Runtime.WindowsRuntime',
      '[void][Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]',
      '[void][Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime]',
      '[void][Windows.Media.Ocr.OcrEngine,Windows.Media.Ocr,ContentType=WindowsRuntime]',
      "$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]",
      'function Await($op, $type) { $t = $asTask.MakeGenericMethod($type).Invoke($null, @($op)); $t.Wait(); return $t.Result }',
      `$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync('${safePath}')) ([Windows.Storage.StorageFile])`,
      '$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])',
      '$dec = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])',
      '$bmp = Await ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])',
      '$eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()',
      'if (-not $eng) { $eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new("en-US")) }',
      'if (-not $eng) { Write-Output "__OCR_NO_ENGINE__"; exit 0 }',
      '$res = Await ($eng.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])',
      'Write-Output $res.Text',
    ].join('; ');

    const rawText = await new Promise((resolve) => {
      const proc = spawnImpl('powershell.exe', ['-NoProfile', '-NonInteractive', '-WindowStyle', 'Hidden', '-Command', psScript], { windowsHide: true });
      let out = '';
      const timer = setTimeout(() => { try { proc.kill(); } catch {} resolve(''); }, 4000);
      proc.stdout.on('data', (d) => { out += d.toString('utf8'); });
      proc.on('close', () => { clearTimeout(timer); resolve(out.trim()); });
      proc.on('error', () => { clearTimeout(timer); resolve(''); });
    });

    if (rawText === '__OCR_NO_ENGINE__') return { ok: false, error: 'WINDOWS_OCR_NO_LANGUAGE_PACK', engine: 'WINDOWS_OCR' };
    if (!rawText) return { ok: false, error: 'EMPTY_OCR' };
    const cleaned = rawText.toUpperCase().replace(/O/g, '0').replace(/[IL|]/g, '1').replace(/,/g, '').replace(/[^0-9.]/g, '');
    const m = /(\d+(?:\.\d{1,2})?)/.exec(cleaned);
    const parsedAmount = m ? Number(parseFloat(m[1]).toFixed(2)) : null;
    return {
      ok: parsedAmount !== null,
      rawText,
      parsedAmount,
      engine: 'WINDOWS_OCR',
    };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : 'OCR_FAILED' };
  } finally {
    fs.promises.unlink(tmpPng).catch(() => {});
  }
}

module.exports = { scanRoiWithWindowsOcr };
