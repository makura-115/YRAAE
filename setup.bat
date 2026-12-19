@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
echo ============================================================================
echo   YRAAE (YouTube Real-Time AI Audio Enhancer) // One-Click Setup
echo ============================================================================
echo.

REM 1. Find a working Python 3.11 - 3.13 installation
set "PY_CMD="
for %%V in (3.13 3.12 3.11) do (
    if not defined PY_CMD (
        py -%%V -c "import sys; print(sys.executable)" >nul 2>&1
        if not errorlevel 1 set "PY_CMD=py -%%V"
    )
)
if not defined PY_CMD (
    python -c "import sys; assert sys.version_info >= (3, 11)" >nul 2>&1
    if not errorlevel 1 set "PY_CMD=python"
)
if not defined PY_CMD (
    echo [ERROR] Python 3.11 - 3.13 was not found.
    echo         Please install Python 3.13 from https://www.python.org/downloads/windows/
    pause
    exit /b 1
)
echo [1/6] Using Python: %PY_CMD%

REM 2. Create virtual environment
if not exist ".venv\Scripts\python.exe" (
    echo [2/6] Creating virtual environment (.venv)...
    %PY_CMD% -m venv .venv
    if errorlevel 1 goto :fail
) else (
    echo [2/6] Virtual environment (.venv) already exists.
)

REM 3. Install CUDA PyTorch + dependencies
echo [3/6] Installing CUDA PyTorch (cu128) and dependencies...
".venv\Scripts\python.exe" -c "import torch; assert torch.cuda.is_available()" >nul 2>&1
if errorlevel 1 (
    ".venv\Scripts\pip.exe" install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
    if errorlevel 1 goto :fail
) else (
    echo       CUDA PyTorch already installed.
)
".venv\Scripts\pip.exe" install -r requirements.txt
if errorlevel 1 goto :fail

REM 4. Clone upstream JusperLee/Apollo model code
if not exist "third_party\Apollo\look2hear" (
    echo [4/6] Cloning upstream JusperLee/Apollo repository...
    if not exist "third_party" mkdir third_party
    git clone --depth 1 https://github.com/JusperLee/Apollo.git third_party\Apollo
    if errorlevel 1 goto :fail
) else (
    echo [4/6] third_party\Apollo already exists.
)

REM 5. Download official Apollo weights from Hugging Face
echo [5/6] Downloading official Apollo weights (JusperLee/Apollo)...
".venv\Scripts\python.exe" download_weights.py --models official
if errorlevel 1 goto :fail

REM 6. Generate icon (if needed) and build native YRAAE.exe launcher
echo [6/6] Building native YRAAE.exe launcher...
if not exist "assets\yraae.ico" (
    ".venv\Scripts\python.exe" src\make_icon.py
    if errorlevel 1 goto :fail
)
set "CSC=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if exist "%CSC%" (
    "%CSC%" /nologo /target:winexe /optimize+ /utf8output /win32icon:"assets\yraae.ico" /reference:System.Windows.Forms.dll /out:"YRAAE.exe" "launcher\YRAAE.cs"
    if errorlevel 1 goto :fail
    echo       Built YRAAE.exe successfully!
) else (
    echo [WARN] .NET csc.exe not found; you can launch via run_gui.bat instead.
)

echo.
set /p "MKSC=Create Desktop and Start Menu shortcuts for YRAAE? [Y/n]: "
if /i "%MKSC%"=="n" goto :done
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ws=New-Object -ComObject WScript.Shell; $t=Join-Path (Get-Location) 'YRAAE.exe'; $ic=Join-Path (Get-Location) 'assets\yraae.ico'; foreach($p in @(\"$env:USERPROFILE\Desktop\YRAAE.lnk\",\"$env:APPDATA\Microsoft\Windows\Start Menu\Programs\YRAAE.lnk\")){ $s=$ws.CreateShortcut($p); $s.TargetPath=$t; $s.WorkingDirectory=(Get-Location).Path; $s.IconLocation=\"$ic,0\"; $s.Description='YRAAE - YouTube Real-Time AI Audio Enhancer'; $s.Save() }"

:done
echo.
echo ============================================================================
echo   Setup Complete! Launch YRAAE.exe to start.
echo   Note: Install VB-Cable (https://vb-audio.com/Cable/) and route your
echo         browser output to CABLE Input in Windows Volume Mixer.
echo ============================================================================
pause
exit /b 0

:fail
echo.
echo [ERROR] Setup failed. Please check the messages above.
pause
exit /b 1
