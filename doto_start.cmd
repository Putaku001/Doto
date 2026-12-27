@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0doto_start.ps1" %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] Doto finalizo con codigo %EXIT_CODE%. Revisa el mensaje anterior.
    pause
)
exit /b %EXIT_CODE%
