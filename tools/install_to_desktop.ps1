<#
.SYNOPSIS
    Builds native Windows JoeFish.exe and copies it directly to your Windows Desktop.
.DESCRIPTION
    Pulls the latest main branch (unless -SkipPull), installs dependencies in a local
    .venv (unless -SkipBuild), compiles dist\JoeFish.exe via tools\joefish.spec, and
    copies JoeFish.exe to your active Desktop folder (including OneDrive-redirected Desktops).
#>
[CmdletBinding()]
param(
    [switch]$SkipPull,
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "=== JoeFish 2.0 Windows Desktop Installer ===" -ForegroundColor Cyan
Write-Host "Repository: $RepoRoot"

if (-not $SkipPull -and (Test-Path (Join-Path $RepoRoot ".git"))) {
    Write-Host "`n[1/4] Updating repository from origin/main..." -ForegroundColor Yellow
    git pull origin main
    if ($LASTEXITCODE -ne 0) {
        throw "git pull origin main failed with exit code $LASTEXITCODE"
    }
}

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$ExeSource  = Join-Path $RepoRoot "dist\JoeFish.exe"

if (-not $SkipBuild) {
    if (-not (Test-Path $VenvPython)) {
        Write-Host "`n[2/4] Creating Python virtual environment (.venv)..." -ForegroundColor Yellow
        $PyLauncher = Get-Command py -ErrorAction SilentlyContinue
        if ($PyLauncher) {
            py -3 -m venv .venv
        } else {
            python -m venv .venv
        }
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to create Python virtual environment (.venv). Ensure Python 3.11+ is installed."
        }
    }

    Write-Host "`n[3/4] Installing dependencies and compiling JoeFish.exe..." -ForegroundColor Yellow
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install -e ".[dev,gpu]"
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Optional GPU package (dxcam) failed to install; falling back to core + mss capture."
        & $VenvPython -m pip install -e ".[dev]"
        if ($LASTEXITCODE -ne 0) {
            throw "pip install failed with exit code $LASTEXITCODE"
        }
    }

    & $VenvPython -m PyInstaller --clean --noconfirm tools/joefish.spec
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller build failed with exit code $LASTEXITCODE"
    }
}

if (-not (Test-Path $ExeSource)) {
    throw "Built executable not found at: $ExeSource"
}

$DesktopDir = [Environment]::GetFolderPath("Desktop")
if (-not $DesktopDir -or -not (Test-Path $DesktopDir)) {
    $DesktopDir = Join-Path $env:USERPROFILE "Desktop"
}
$DestPath = Join-Path $DesktopDir "JoeFish.exe"

Write-Host "`n[4/4] Copying JoeFish.exe to Desktop..." -ForegroundColor Yellow
Copy-Item -LiteralPath $ExeSource -Destination $DestPath -Force

$Hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $DestPath).Hash.ToLowerInvariant()
$SizeMB = [math]::Round((Get-Item -LiteralPath $DestPath).Length / 1MB, 2)

Write-Host "`nSUCCESS: Installed JoeFish.exe to Desktop!" -ForegroundColor Green
Write-Host "  Path   : $DestPath"
Write-Host "  Size   : $SizeMB MB"
Write-Host "  SHA256 : $Hash"
