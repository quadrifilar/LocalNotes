@echo off
rem This launcher is intentionally ASCII-only.
rem cmd.exe tracks a byte offset while reading a .bat file. Switching the code
rem page mid-file (chcp 65001) shifts that offset and the interpreter starts
rem executing fragments of lines. Keeping the file ASCII removes the problem
rem entirely - Python prints its Russian output through the Unicode console
rem API and renders correctly regardless of the active code page.

setlocal
cd /d "%~dp0"

set PYTHONUTF8=1
set "VENV=.venv"
set "PYEXE=%VENV%\Scripts\python.exe"
set "UVEXE=bin\uv.exe"
set "UV_PYTHON_INSTALL_DIR=%~dp0envs\python"

if not exist "%PYEXE%" (
    echo === First run: preparing Python environment ===
    set "SYS_PY="
    call :try_py py -3.12
    if not defined SYS_PY call :try_py py -3.11
    if not defined SYS_PY call :try_py py -3
    if not defined SYS_PY call :try_py python

    if defined SYS_PY (
        echo Using system Python...
        call :make_venv
    )

    if not exist "%PYEXE%" (
        echo === Python 3.11+ not found: downloading portable Python via uv ===
        call :ensure_uv
        if errorlevel 1 (
            echo.
            echo Could not download portable Python automatically.
            echo Check your internet connection or install Python 3.11+ from python.org.
            pause
            exit /b 1
        )
        "%UVEXE%" venv --python 3.11 --seed "%VENV%"
    )

    if not exist "%PYEXE%" (
        echo.
        echo Could not create the virtual environment.
        echo Check your internet connection or install Python 3.11+ from python.org.
        pause
        exit /b 1
    )

    "%PYEXE%" -m pip install --upgrade pip
    echo.
    echo === Installing dependencies, ~1 GB with CUDA runtime, be patient ===
    "%PYEXE%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo Dependency installation failed.
        pause
        exit /b 1
    )
    call :setup_onnx_gpu
)

if "%~1"=="--update" (
    echo === Updating dependencies ===
    "%PYEXE%" -m pip install --upgrade -r requirements.txt
    call :setup_onnx_gpu
)

"%PYEXE%" -m app.bootstrap
if errorlevel 1 (
    echo.
    echo Warning: automatic ffmpeg setup failed. Video/audio transcription needs ffmpeg.
)

set "PORT=%LOCALNOTES_PORT%"
if not defined PORT set "PORT=8420"

echo.
echo === Starting LocalNotes on http://127.0.0.1:%PORT% ===
echo.

start "" http://127.0.0.1:%PORT%
"%PYEXE%" -m app.main

pause
exit /b 0

:try_py
%* -c "import sys; raise SystemExit(0 if (3, 11) <= sys.version_info < (3, 14) else 1)" >nul 2>&1
if not errorlevel 1 set "SYS_PY=%*"
exit /b 0

:setup_onnx_gpu
rem faster-whisper pulls CPU-only onnxruntime; swap it for GPU provider so GigaAM uses GPU.
nvidia-smi -L >nul 2>&1
if not errorlevel 1 (
    echo === NVIDIA GPU detected: enabling ONNX Runtime CUDA for GigaAM ===
    "%PYEXE%" -m pip uninstall -y onnxruntime onnxruntime-directml >nul 2>&1
    "%PYEXE%" -m pip install --upgrade "onnxruntime-gpu[cuda,cudnn]>=1.19,<2"
    if errorlevel 1 (
        "%PYEXE%" -m pip install --upgrade "onnxruntime-gpu>=1.19,<2" nvidia-cuda-runtime-cu12 nvidia-cufft-cu12
    )
    if errorlevel 1 (
        echo Warning: onnxruntime-gpu install failed, restoring CPU onnxruntime.
        "%PYEXE%" -m pip install "onnxruntime>=1.19,<2"
    )
) else (
    echo === No NVIDIA GPU: enabling ONNX Runtime DirectML for GigaAM ===
    "%PYEXE%" -m pip uninstall -y onnxruntime onnxruntime-gpu >nul 2>&1
    "%PYEXE%" -m pip install --upgrade "onnxruntime-directml>=1.19,<2"
    if errorlevel 1 (
        echo Warning: onnxruntime-directml install failed, restoring CPU onnxruntime.
        "%PYEXE%" -m pip install "onnxruntime>=1.19,<2"
    )
)
exit /b 0

:make_venv
%SYS_PY% -m venv "%VENV%"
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
