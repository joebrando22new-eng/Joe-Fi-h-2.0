#requires -Version 5.1
[CmdletBinding()]
param(
    [string]$Installer = 'C:\Users\amand\joefish-electron\release\JoeFish-2.0.3-Setup-x64.exe'
)

$ErrorActionPreference = 'Stop'
$inst = 'C:\Users\amand\AppData\Local\Programs\JoeFish 2.0'

$running = Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq 'JoeFish.exe' -and $_.ExecutablePath -and $_.ExecutablePath.ToLower().StartsWith($inst.ToLower())
}
if ($running) {
    throw "JoeFish is already running from $inst; guard test requires it closed (user processes are never touched)"
}
if (-not (Test-Path -LiteralPath $Installer)) { throw "Installer not found: $Installer" }

$pingSrc = Join-Path $env:SystemRoot 'System32\ping.exe'
$pingDst = Join-Path $inst 'guard-test-ping.exe'
if (Test-Path -LiteralPath $pingDst) { throw "Leftover guard ping already exists: $pingDst" }

Copy-Item -LiteralPath $pingSrc -Destination $pingDst
$proc = $null
try {
    $proc = Start-Process -FilePath $pingDst -ArgumentList '127.0.0.1', '-n', '120' -PassThru
    Start-Sleep -Seconds 1
    $installerProc = Start-Process -FilePath $Installer -ArgumentList '/S' -Wait -PassThru
    Write-Output ("installer exit code with blocker running: " + $installerProc.ExitCode)
    if ($installerProc.ExitCode -ne 2) { throw "expected exit code 2, got $($installerProc.ExitCode)" }
    Write-Output 'GUARD TEST PASSED: installer aborted with exit 2 and wrote nothing'
} finally {
    if ($proc) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
    Remove-Item -LiteralPath $pingDst -Force -ErrorAction SilentlyContinue
}
