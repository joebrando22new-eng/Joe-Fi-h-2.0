<#
.SYNOPSIS
    Post-install helper invoked by JoeFish-Setup-x64.exe to provision Tesseract OCR and Playwright Chromium.
#>
[CmdletBinding()]
param(
    [switch]$InstallTesseract,
    [switch]$InstallChromium
)

$ErrorActionPreference = "Continue"

function Find-Tesseract {
    $cmd = Get-Command tesseract -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $paths = @(
        "C:\Program Files\Tesseract-OCR\tesseract.exe",
        "C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        (Join-Path $env:LOCALAPPDATA "Programs\Tesseract-OCR\tesseract.exe")
    )
    foreach ($p in $paths) {
        if (Test-Path $p) { return $p }
    }
    return $null
}

if ($InstallTesseract) {
    if (-not (Find-Tesseract)) {
        $winget = Get-Command winget -ErrorAction SilentlyContinue
        if ($winget) {
            winget install -e --id UB-Mannheim.TesseractOCR --accept-source-agreements --accept-package-agreements --silent
        }
    }
}

if ($InstallChromium) {
    $AppDir = Split-Path -Parent $PSScriptRoot
    $AgentExe = Join-Path $AppDir "JoeFish-Agent.exe"
    if (Test-Path $AgentExe) {
        & $AgentExe --install-browsers
    } else {
        $py = Get-Command python -ErrorAction SilentlyContinue
        if (-not $py) { $py = Get-Command py -ErrorAction SilentlyContinue }
        if ($py) {
            & $py.Source -m playwright install chromium 2>$null
        }
    }
}
