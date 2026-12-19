@echo off
setlocal
set PYTHONUTF8=1
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" step3_gui.py %*
