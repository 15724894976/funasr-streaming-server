@echo off
chcp 65001 >nul
title FunASR ASR Service
cd /d "%~dp0"

if "%PORT%"=="" set PORT=8765
if "%DEVICE%"=="" set DEVICE=cuda

if not exist "venv" (
    echo [安装] 虚拟环境...
    python -m venv venv
)

if not exist "venv\.deps" (
    echo [安装] 依赖...
    call venv\Scripts\activate.bat
    pip install --upgrade pip -q
    pip install -r requirements.txt
    type nul > venv\.deps
)

echo FunASR: http://%HOST%:%PORT%/docs  |  ws://%HOST%:%PORT%/stream/asr
echo.

venv\Scripts\python.exe server.py --host %HOST% --port %PORT% --device %DEVICE% %*
pause
