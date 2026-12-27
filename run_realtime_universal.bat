@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
".venv\Scripts\python.exe" -u step2_realtime.py --model universal --mode additive --crossover-hz 12000 --preset quality --sr 48000 %*
set "ERR=%ERRORLEVEL%"
if not "%ERR%"=="0" (
    echo.
    echo [Error] Failed to start ^(exit code: %ERR%^). Check the error message above.
    pause
)
exit /b %ERR%