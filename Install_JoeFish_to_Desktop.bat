@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\install_to_desktop.ps1" %*
set EXIT_CODE=%ERRORLEVEL%
echo.
if %EXIT_CODE% neq 0 (
    echo [ERROR] Installation failed with exit code %EXIT_CODE%.
) else (
    echo [DONE] JoeFish.exe is ready on your Desktop.
)
pause
exit /b %EXIT_CODE%
