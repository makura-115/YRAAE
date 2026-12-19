@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
".venv\Scripts\python.exe" -u step2_realtime.py --model universal --mode additive --crossover-hz 12000 --preset quality --sr 48000 %*
if errorlevel 1 (
    echo.
    echo [Error] Failed to start. Check the error message above.
    pause
)
