@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0installer\install_windows.ps1" %*
set EXIT_CODE=%ERRORLEVEL%
echo.
if %EXIT_CODE% neq 0 (
    echo [ERROR] JoeFi$h installation failed with exit code %EXIT_CODE%.
) else (
    echo [DONE] JoeFi$h is installed. Double-click JoeFish on your Desktop to launch.
)
pause
exit /b %EXIT_CODE%
