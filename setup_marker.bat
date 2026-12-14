@echo off
rem ASCII-only (see run.bat). Creates envs\marker with torch + marker-pdf 1.x + pymupdf.
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set "UVEXE=bin\uv.exe"
set "UV_PYTHON_INSTALL_DIR=%~dp0envs\python"

if not exist envs mkdir envs

if not exist envs\marker\Scripts\python.exe (
    set "SYS_PY="
    call :try_py py -3.11
    if not defined SYS_PY call :try_py py -3.12
    if not defined SYS_PY call :try_py py -3.10
    if not defined SYS_PY call :try_py python

    if defined SYS_PY (
        call :make_venv
    )

    if not exist envs\marker\Scripts\python.exe (
        echo === Python 3.10-3.12 not found: downloading portable Python 3.11 via uv ===
        call :ensure_uv
        if errorlevel 1 (
            echo Could not download portable Python. Need Python 3.10-3.12.
            pause
            exit /b 1
        )
        "%UVEXE%" venv --python 3.11 --seed envs\marker
    )
)

if not exist envs\marker\Scripts\python.exe (
    echo Could not create venv. Need Python 3.10-3.12.
    pause
    exit /b 1
)

envs\marker\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
where nvidia-smi >nul 2>&1
if not errorlevel 1 (
    envs\marker\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
) else (
    envs\marker\Scripts\python.exe -m pip install torch torchvision
)
envs\marker\Scripts\python.exe -m pip install "marker-pdf>=1.8,<2" pymupdf
if errorlevel 1 (
    echo Install failed.
    pause
    exit /b 1
)

echo.
echo Done. Restart run.bat. Models (about 3 GB) download on the first document.
pause
exit /b 0

:try_py
%* -c "import sys; raise SystemExit(0 if (3, 10) <= sys.version_info < (3, 13) else 1)" >nul 2>&1
if not errorlevel 1 set "SYS_PY=%*"
exit /b 0

:make_venv
%SYS_PY% -m venv envs\marker
exit /b %errorlevel%

:ensure_uv
if exist "%UVEXE%" exit /b 0
set "UV_ARCH=x86_64"
if /i "%PROCESSOR_ARCHITECTURE%"=="ARM64" set "UV_ARCH=aarch64"
set "UV_URL=https://github.com/astral-sh/uv/releases/latest/download/uv-%UV_ARCH%-pc-windows-msvc.zip"
echo Downloading uv (%UV_ARCH%)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $tmp=Join-Path $env:TEMP ('uv-'+[guid]::NewGuid()); New-Item -ItemType Directory -Force -Path $tmp | Out-Null; $zip=Join-Path $tmp 'uv.zip'; try { Invoke-WebRequest -Uri '%UV_URL%' -OutFile $zip -UseBasicParsing; Expand-Archive -Path $zip -DestinationPath $tmp -Force; $exe=Get-ChildItem -Path $tmp -Recurse -Filter uv.exe | Select-Object -First 1; if (-not $exe) { throw 'uv.exe not found in archive' }; New-Item -ItemType Directory -Force -Path 'bin' | Out-Null; Copy-Item $exe.FullName '%UVEXE%' -Force } finally { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue }"
if not exist "%UVEXE%" exit /b 1
exit /b 0
