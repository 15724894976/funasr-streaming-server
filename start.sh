#!/bin/bash
# FunASR 流式服务 — Linux 一键启动
set -e
cd "$(dirname "$0")"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8765}"
DEVICE="${DEVICE:-cuda}"

if [ ! -d "venv" ]; then
    echo "[安装] 创建虚拟环境..."
    python3 -m venv venv
fi

source venv/bin/activate

if [ ! -f "venv/.deps" ]; then
    echo "[安装] 依赖..."
    pip install --upgrade pip -q && pip install -r requirements.txt
    touch venv/.deps
fi

echo ""
echo "  FunASR 流式识别"
echo "  http://${HOST}:${PORT}/docs"
echo "  ws://${HOST}:${PORT}/stream/asr"
echo ""

exec python server.py --host "$HOST" --port "$PORT" --device "$DEVICE"
