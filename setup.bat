@echo off
setlocal
cd /d "%~dp0"
if errorlevel 1 (
    echo [ERROR] Failed to change directory to setup script folder.
    pause
    exit /b 1
)
setlocal enabledelayedexpansion
set "APOLLO_COMMIT=e84bcacc59d5455f05d86a5c97dd4aeb3c14dbb6"
set "BUILT_EXE=0"
echo ============================================================================
echo   YRAAE - YouTube Real-Time AI Audio Enhancer // Windows Setup
echo ============================================================================
echo.

REM 1. Find a working 64-bit Python 3.11 - 3.13 installation
set "PY_CMD="
for %%V in (3.13 3.12 3.11) do (
    if not defined PY_CMD (
        py -%%V -c "import struct,sys; sys.exit(0 if (3,11)<=sys.version_info<(3,14) and struct.calcsize('P')==8 else 1)" >nul 2>&1
        if not errorlevel 1 set "PY_CMD=py -%%V"
    )
)
if not defined PY_CMD (
    python -c "import struct,sys; sys.exit(0 if (3,11)<=sys.version_info<(3,14) and struct.calcsize('P')==8 else 1)" >nul 2>&1
    if not errorlevel 1 set "PY_CMD=python"
)
set "PY_EXE="
if not defined PY_CMD (
    for %%D in (Python313 Python312 Python311) do (
        if not defined PY_EXE if exist "%LOCALAPPDATA%\Programs\Python\%%D\python.exe" (
            "%LOCALAPPDATA%\Programs\Python\%%D\python.exe" -c "import struct,sys; sys.exit(0 if (3,11)<=sys.version_info<(3,14) and struct.calcsize('P')==8 else 1)" >nul 2>&1
            if not errorlevel 1 set "PY_EXE=%LOCALAPPDATA%\Programs\Python\%%D\python.exe"
        )
    )
)
if not defined PY_CMD if not defined PY_EXE (
    echo [ERROR] 64-bit Python 3.11 - 3.13 was not found.
    echo         Please install Python 3.13 x64 from https://www.python.org/downloads/windows/
    pause
    exit /b 1
)
if defined PY_CMD (echo [1/7] Using Python: %PY_CMD%) else (echo [1/7] Using Python: %PY_EXE%)

REM 2. Create virtual environment
if not exist ".venv\Scripts\python.exe" (
    echo [2/7] Creating virtual environment .venv...
    if defined PY_CMD (%PY_CMD% -m venv .venv) else ("%PY_EXE%" -m venv .venv)
    if errorlevel 1 goto :fail
) else (
    echo [2/7] Virtual environment .venv already exists.
)
".venv\Scripts\python.exe" -c "import struct,sys; sys.exit(0 if (3,11)<=sys.version_info<(3,14) and struct.calcsize('P')==8 else 1)" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Existing .venv is not 64-bit Python 3.11 - 3.13. Delete .venv and re-run setup.bat.
    goto :fail
)

REM 3. Install CUDA PyTorch and dependencies
echo [3/7] Installing CUDA PyTorch cu128 and dependencies...
".venv\Scripts\python.exe" -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1
if errorlevel 1 (
    ".venv\Scripts\pip.exe" install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
    if errorlevel 1 goto :fail
) else (
    echo       CUDA PyTorch is already installed.
)
".venv\Scripts\pip.exe" install -r requirements.txt
if errorlevel 1 goto :fail
".venv\Scripts\pip.exe" check
if errorlevel 1 goto :fail

REM 4. Clone and verify pinned upstream JusperLee/Apollo commit atomically
where git >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Git is not installed. Please install Git from https://git-scm.com/
    goto :fail
)
if not exist "third_party\Apollo\look2hear\models\apollo.py" (
    echo [4/7] Cloning upstream JusperLee/Apollo at pinned commit %APOLLO_COMMIT%...
    if not exist "third_party" mkdir third_party
    set "APOLLO_TMP=third_party\.Apollo.tmp.!RANDOM!!RANDOM!"
    if exist "!APOLLO_TMP!" rmdir /s /q "!APOLLO_TMP!"
    git init "!APOLLO_TMP!"
    if errorlevel 1 goto :fail
    git -C "!APOLLO_TMP!" remote add origin https://github.com/JusperLee/Apollo.git
    if errorlevel 1 (
        rmdir /s /q "!APOLLO_TMP!" >nul 2>&1
        goto :fail
    )
    git -C "!APOLLO_TMP!" fetch --depth 1 origin %APOLLO_COMMIT%
    if errorlevel 1 (
        rmdir /s /q "!APOLLO_TMP!" >nul 2>&1
        goto :fail
    )
    git -C "!APOLLO_TMP!" checkout --detach FETCH_HEAD
    if errorlevel 1 (
        rmdir /s /q "!APOLLO_TMP!" >nul 2>&1
        goto :fail
    )
    set "STAGE_COMMIT="
    for /f "usebackq tokens=*" %%H in (`git -C "!APOLLO_TMP!" rev-parse HEAD`) do set "STAGE_COMMIT=%%H"
    if /i not "!STAGE_COMMIT!"=="%APOLLO_COMMIT%" (
        echo [ERROR] Staged Apollo commit mismatch: !STAGE_COMMIT!
        rmdir /s /q "!APOLLO_TMP!" >nul 2>&1
        goto :fail
    )
    if exist "third_party\Apollo" (
        echo [ERROR] Incomplete third_party\Apollo exists. Remove it manually and re-run setup.bat.
        rmdir /s /q "!APOLLO_TMP!" >nul 2>&1
        goto :fail
    )
    move "!APOLLO_TMP!" "third_party\Apollo" >nul
    if errorlevel 1 (
        rmdir /s /q "!APOLLO_TMP!" >nul 2>&1
        goto :fail
    )
) else (
    echo [4/7] Verifying existing third_party\Apollo commit...
)
for /f "usebackq tokens=*" %%H in (`git -C third_party\Apollo rev-parse HEAD`) do set "CUR_COMMIT=%%H"
if /i not "!CUR_COMMIT!"=="%APOLLO_COMMIT%" (
    echo [ERROR] third_party\Apollo commit mismatch: !CUR_COMMIT!
    echo         Expected: %APOLLO_COMMIT%
    goto :fail
)

REM 5. Download and SHA-256 verify official Apollo weights + run CUDA/model smoke check
echo [5/7] Downloading and verifying official Apollo weights...
".venv\Scripts\python.exe" download_weights.py --models official --verify-load
if errorlevel 1 goto :fail
".venv\Scripts\python.exe" -c "import sys,torch; ok=torch.cuda.is_available(); print('      GPU:', torch.cuda.get_device_name(0) if ok else 'NONE - CPU ONLY'); sys.exit(0 if ok else 2)"
if errorlevel 2 (
    echo [WARN] CUDA GPU was not detected by PyTorch. Real-time Apollo requires an NVIDIA CUDA GPU.
)

REM 6. Generate icon if missing and build native YRAAE.exe launcher
echo [6/7] Building native YRAAE.exe launcher...
if not exist "assets\yraae.ico" (
    ".venv\Scripts\python.exe" src\make_icon.py
    if errorlevel 1 goto :fail
)
set "CSC=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if exist "%CSC%" (
    "%CSC%" /nologo /target:winexe /optimize+ /utf8output /win32icon:"assets\yraae.ico" /reference:System.Windows.Forms.dll /out:"YRAAE.exe" "launcher\YRAAE.cs"
    if errorlevel 1 goto :fail
    if exist "YRAAE.exe" set "BUILT_EXE=1"
) else (
    echo [WARN] .NET csc.exe not found; use run_gui.bat to launch YRAAE.
)

REM 7. Optional Desktop and Start Menu shortcuts using Windows Known Folders
echo [7/7] Shortcut registration
choice /c YN /n /m "Create Desktop and Start Menu shortcuts for YRAAE? [Y/N]: "
if errorlevel 2 goto :done
if "!BUILT_EXE!"=="1" (
    set "LAUNCH_TARGET=YRAAE.exe"
) else (
    set "LAUNCH_TARGET=run_gui.bat"
)
powershell -NoProfile -Command "$ErrorActionPreference='Stop'; $ws=New-Object -ComObject WScript.Shell; $cwd=(Get-Location).Path; $t=Join-Path $cwd $env:LAUNCH_TARGET; $ic=Join-Path $cwd 'assets\yraae.ico'; $desk=[Environment]::GetFolderPath('DesktopDirectory'); $prog=[Environment]::GetFolderPath('Programs'); foreach($p in @((Join-Path $desk 'YRAAE.lnk'),(Join-Path $prog 'YRAAE.lnk'))){ $s=$ws.CreateShortcut($p); $s.TargetPath=$t; $s.WorkingDirectory=$cwd; $s.IconLocation=\"$ic,0\"; $s.Description='YRAAE - YouTube Real-Time AI Audio Enhancer'; $s.Save(); if(-not (Test-Path $p)){ throw \"Failed to create $p\" } }"
if errorlevel 1 (
    echo [WARN] Failed to create shortcuts automatically.
) else (
    echo       Shortcuts created successfully.
)

:done
echo.
echo ============================================================================
if "!BUILT_EXE!"=="1" (
    echo   Setup Complete! Launch YRAAE.exe to start.
) else (
    echo   Setup Complete! Launch run_gui.bat to start.
)
echo   Note: Install VB-Cable from https://vb-audio.com/Cable/ and route your
echo         browser output to CABLE Input in Windows Volume Mixer.
echo ============================================================================
pause
exit /b 0

:fail
echo.
echo [ERROR] Setup failed. Please check the messages above.
pause
exit /b 1