<#
.SYNOPSIS
    One-click Windows 10/11 installer for JoeFi$h (Golden Toad Jackpot Agent).
.DESCRIPTION
    Verifies Python 3.11+, checks/installs Tesseract OCR, creates an isolated .venv,
    installs all Python dependencies and Playwright Chromium, creates Desktop and
    Start Menu shortcuts, and optionally compiles a standalone JoeFish-Agent.exe
    (and Inno Setup JoeFish-Setup-x64.exe if ISCC is installed).
#>
[CmdletBinding()]
param(
    [switch]$BuildExe,
    [switch]$BuildSetup,
    [switch]$SkipTesseract,
    [switch]$SkipChromium
)

$ErrorActionPreference = "Stop"

$JoeFishDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $JoeFishDir

Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "  JoeFi`$h Installer (Golden Toad Jackpot)" -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "Directory: $JoeFishDir"

function Resolve-Python {
    foreach ($cand in @("py", "python", "python3")) {
        $cmd = Get-Command $cand -ErrorAction SilentlyContinue
        if ($cmd) {
            try {
                if ($cand -eq "py") {
                    $ver = & py -3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
                    if ($LASTEXITCODE -eq 0 -and ([version]$ver -ge [version]"3.11")) {
                        return @("py", "-3")
                    }
                } else {
                    $ver = & $cmd.Source -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
                    if ($LASTEXITCODE -eq 0 -and ([version]$ver -ge [version]"3.11")) {
                        return @($cmd.Source)
                    }
                }
            } catch {}
        }
    }
    return $null
}

function Find-Tesseract {
    $cmd = Get-Command tesseract -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($p in @(
        "C:\Program Files\Tesseract-OCR\tesseract.exe",
        "C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        (Join-Path $env:LOCALAPPDATA "Programs\Tesseract-OCR\tesseract.exe")
    )) {
        if (Test-Path $p) { return $p }
    }
    return $null
}

# 1. Verify Python 3.11+
Write-Host "`n[1/5] Checking Python 3.11+..." -ForegroundColor Yellow
$PyCmd = Resolve-Python
if (-not $PyCmd) {
    throw "Python 3.11+ was not found. Install Python 3.12 from https://www.python.org/downloads/ (check 'Add python.exe to PATH') and re-run."
}
Write-Host "  Found Python launcher: $($PyCmd -join ' ')" -ForegroundColor Green

# 2. Check / install Tesseract OCR
Write-Host "`n[2/5] Checking Tesseract OCR..." -ForegroundColor Yellow
$Tess = Find-Tesseract
if (-not $Tess -and -not $SkipTesseract) {
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget) {
        Write-Host "  Installing Tesseract OCR via winget..."
        winget install -e --id UB-Mannheim.TesseractOCR --accept-source-agreements --accept-package-agreements
        $Tess = Find-Tesseract
    }
}
if ($Tess) {
    Write-Host "  Found Tesseract: $Tess" -ForegroundColor Green
} else {
    Write-Warning "Tesseract OCR not detected yet. Install from https://github.com/UB-Mannheim/tesseract/wiki before running live OCR."
}

# 3. Create .venv & install dependencies
$VenvDir = Join-Path $JoeFishDir ".venv"
$VenvPy  = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Write-Host "`n[3/5] Creating virtual environment (.venv)..." -ForegroundColor Yellow
    if ($PyCmd.Count -eq 2) {
        & $PyCmd[0] $PyCmd[1] -m venv $VenvDir
    } else {
        & $PyCmd[0] -m venv $VenvDir
    }
    if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv" }
} else {
    Write-Host "`n[3/5] Updating existing virtual environment (.venv)..." -ForegroundColor Yellow
}

& $VenvPy -m pip install --upgrade pip
& $VenvPy -m pip install -r (Join-Path $JoeFishDir "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "pip install -r requirements.txt failed" }

# 4. Install Playwright Chromium
if (-not $SkipChromium) {
    Write-Host "`n[4/5] Installing Playwright Chromium..." -ForegroundColor Yellow
    & $VenvPy -m playwright install chromium
    if ($LASTEXITCODE -ne 0) { throw "playwright install chromium failed" }
} else {
    Write-Host "`n[4/5] Skipping Playwright Chromium (-SkipChromium)." -ForegroundColor DarkGray
}

# 5. Create launcher, uninstaller, and Desktop / Start Menu shortcuts
Write-Host "`n[5/5] Creating launchers and shortcuts..." -ForegroundColor Yellow
$LaunchBat = Join-Path $JoeFishDir "Launch_JoeFish.bat"
@"
@echo off
cd /d "$JoeFishDir"
"$VenvPy" "$JoeFishDir\app.py" %*
"@ | Set-Content -Encoding ascii $LaunchBat

$UninstallBat = Join-Path $JoeFishDir "Uninstall_JoeFish.bat"
@"
@echo off
setlocal
echo Removing JoeFi`$h virtual environment and Desktop shortcut...
if exist "%USERPROFILE%\Desktop\JoeFish.lnk" del /f /q "%USERPROFILE%\Desktop\JoeFish.lnk"
if exist "$JoeFishDir\.venv" rmdir /s /q "$JoeFishDir\.venv"
echo Done. User profiles and config were preserved in "$JoeFishDir".
pause
"@ | Set-Content -Encoding ascii $UninstallBat

$TargetExe = $LaunchBat
if ($BuildExe -or $BuildSetup) {
    Write-Host "`n[Build] Installing PyInstaller and compiling JoeFish-Agent.exe..." -ForegroundColor Cyan
    & $VenvPy -m pip install "pyinstaller>=6.22.0"
    & $VenvPy -m PyInstaller --clean --noconfirm (Join-Path $JoeFishDir "installer\joefish_agent.spec")
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed" }
    $BuiltExe = Join-Path $JoeFishDir "dist\JoeFish-Agent.exe"
    if (-not (Test-Path $BuiltExe)) { throw "Expected $BuiltExe not found" }
    $Hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $BuiltExe).Hash.ToLowerInvariant()
    "$Hash  JoeFish-Agent.exe" | Set-Content -Encoding ascii (Join-Path $JoeFishDir "dist\SHA256SUMS.txt")
    Write-Host "  Built $BuiltExe (SHA256=$Hash)" -ForegroundColor Green
    $TargetExe = $BuiltExe

    if ($BuildSetup) {
        $Iscc = Get-Command iscc -ErrorAction SilentlyContinue
        if (-not $Iscc) {
            $DefaultIscc = "C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
            if (Test-Path $DefaultIscc) { $Iscc = Get-Item $DefaultIscc }
        }
        if ($Iscc) {
            Write-Host "  Compiling Inno Setup wizard (JoeFish-Setup-x64.exe)..." -ForegroundColor Cyan
            & $Iscc.FullName (Join-Path $JoeFishDir "installer\JoeFish_Setup.iss")
            if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed" }
            $SetupExe = Join-Path $JoeFishDir "dist\JoeFish-Setup-x64.exe"
            $SetupHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $SetupExe).Hash.ToLowerInvariant()
            "$SetupHash  JoeFish-Setup-x64.exe" | Add-Content -Encoding ascii (Join-Path $JoeFishDir "dist\SHA256SUMS.txt")
            Write-Host "  Built $SetupExe (SHA256=$SetupHash)" -ForegroundColor Green
        } else {
            Write-Warning "Inno Setup 6 (ISCC.exe) not found; skipped JoeFish-Setup-x64.exe wizard."
        }
    }
}

$DesktopDir = [Environment]::GetFolderPath("Desktop")
if (-not $DesktopDir -or -not (Test-Path $DesktopDir)) {
    $DesktopDir = Join-Path $env:USERPROFILE "Desktop"
}
$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut((Join-Path $DesktopDir "JoeFish.lnk"))
$Shortcut.TargetPath = $TargetExe
$Shortcut.WorkingDirectory = $JoeFishDir
$Shortcut.Description = "JoeFi`$h - Golden Toad Jackpot Pixel Agent"
$Shortcut.Save()

$StartMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\JoeFish"
New-Item -ItemType Directory -Force -Path $StartMenuDir | Out-Null
$SmShortcut = $WshShell.CreateShortcut((Join-Path $StartMenuDir "JoeFish.lnk"))
$SmShortcut.TargetPath = $TargetExe
$SmShortcut.WorkingDirectory = $JoeFishDir
$SmShortcut.Description = "JoeFi`$h - Golden Toad Jackpot Pixel Agent"
$SmShortcut.Save()

Write-Host "`nSUCCESS: JoeFi`$h is installed!" -ForegroundColor Green
Write-Host "  Desktop shortcut : $(Join-Path $DesktopDir 'JoeFish.lnk')"
Write-Host "  Launcher         : $TargetExe"
Write-Host "  Hotkeys          : F8 panic (releases mouse first) | F9 pause | F10 dry"
