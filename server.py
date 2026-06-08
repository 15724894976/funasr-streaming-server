#!/usr/bin/env python3
"""
FunASR 流式语音识别 API 服务（单端口）
===========================================
REST API + WebSocket 共用同一端口

启动:
    python server.py
    python server.py --port 8765 --device cuda

REST:  POST /api/transcribe  |  GET /health  |  GET /docs
WS:    ws://host:8765/stream/asr
"""

import argparse
import asyncio
import json
import logging
import os
import tempfile
import time
from typing import Optional

import numpy as np

# ============================================================
# 配置
# ============================================================
MODEL_NAME = "iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
PUNC_MODEL = "iic/punc_ct-transformer_cn-en-common-vocab471067-large"
HF_MIRROR = "https://hf-mirror.com"

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2          # int16
MAX_AUDIO_SEC = 300            # 单次最大 5 分钟

os.environ.setdefault("HF_ENDPOINT", HF_MIRROR)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
    logging.getLogger(name).setLevel(logging.WARNING)
logger = logging.getLogger("funasr")


# ============================================================
# 语音识别引擎
# ============================================================
class ASREngine:
    def __init__(self, device: str = "cuda"):
        self.device = device

    async def load(self):
        from funasr import AutoModel

        logger.info(f"加载模型: {MODEL_NAME} (设备: {self.device})")
        t0 = time.time()

        loop = asyncio.get_event_loop()
        self.model = await loop.run_in_executor(
            None,
            lambda: AutoModel(
                model=MODEL_NAME,
                punc_model=PUNC_MODEL,
                device=self.device,
                disable_update=True,
                disable_log=True,
            ),
        )
        logger.info(f"模型就绪 ({time.time()-t0:.0f}s)")

    async def transcribe(self, audio: np.ndarray) -> dict:
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if audio.dtype != np.float32:
            audio = (audio / 32768.0).astype(np.float32)
        audio = np.ascontiguousarray(audio, dtype=np.float32)

        dur = len(audio) / SAMPLE_RATE
        if dur < 0.2:
            return {"text": "", "segments": [], "duration": 0}

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: self.model.generate(input=audio, fs=SAMPLE_RATE, batch_size_s=60),
        )

        if result and result[0].get("text"):
            text = result[0]["text"]
            segs = []
            if "sentence_info" in result[0]:
                segs = [
                    {"start": round(s.get("start", 0) / 1000, 2),
                     "end":   round(s.get("end",   0) / 1000, 2),
                     "text":  s.get("text", "").strip(),
                     "speaker": s.get("spk")}
                    for s in result[0]["sentence_info"]
                ]
            return {"text": text, "segments": segs, "duration": round(dur, 2)}
        return {"text": "", "segments": [], "duration": round(dur, 2)}


# ============================================================
# FastAPI 应用（REST + WebSocket 同端口）
# ============================================================
def create_app(device: str):
    from fastapi import FastAPI, UploadFile, File, Form, HTTPException
    from fastapi import WebSocket, WebSocketDisconnect
    from fastapi.responses import JSONResponse, HTMLResponse, Response

    app = FastAPI(title="FunASR Streaming ASR", version="1.0.0")
    engine = ASREngine(device=device)

    @app.on_event("startup")
    async def startup():
        await engine.load()

    # ---------- WebSocket ----------
    @app.websocket("/stream/asr")
    async def stream_asr(ws: WebSocket):
        await ws.accept()
        buffer = bytearray()
        limit = MAX_AUDIO_SEC * SAMPLE_RATE * BYTES_PER_SAMPLE

        logger.info("WS 连接")
        await ws.send_json({
            "type": "ready",
            "sample_rate": SAMPLE_RATE,
            "bits_per_sample": 16,
            "max_duration_sec": MAX_AUDIO_SEC,
            "message": "发送 PCM int16 (16kHz mono) 音频块，结束发 {\"type\":\"end\"}",
        })

        try:
            while True:
                data = await ws.receive()

                # 检查断开
                if data.get("type") == "websocket.disconnect":
                    break

                # 二进制 → PCM 音频
                if "bytes" in data and data["bytes"] is not None:
                    chunk = data["bytes"]
                    if len(buffer) + len(chunk) > limit:
                        await ws.send_json({"type": "error",
                                            "message": f"超过最大时长 {MAX_AUDIO_SEC}s"})
                        break
                    buffer.extend(chunk)
                    continue

                # 文本 → JSON 控制命令
                if "text" in data and data["text"] is not None:
                    try:
                        msg = json.loads(data["text"])
                    except json.JSONDecodeError:
                        continue

                    cmd = msg.get("type", "")
                    if cmd == "end":
                        await _finalize(ws, engine, buffer)
                        break
                    elif cmd == "ping":
                        await ws.send_json({"type": "pong"})
                    elif cmd == "status":
                        dur = len(buffer) / (SAMPLE_RATE * BYTES_PER_SAMPLE)
                        await ws.send_json({
                            "type": "status",
                            "received_duration": round(dur, 2),
                            "buffer_bytes": len(buffer),
                        })
        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.error(f"WS 错误: {e}")
        finally:
            logger.info("WS 断开")

    # ---------- REST API ----------
    @app.post("/api/transcribe")
    async def transcribe_file(
        file: UploadFile = File(...),
        fmt: str = Form(default="json", alias="output_format"),
    ):
        t0 = time.time()
        suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        try:
            try:
                import soundfile as sf
                audio, sr = sf.read(tmp_path, dtype="float32")
            except Exception:
                from whisper import load_audio
                sr = SAMPLE_RATE
                audio = load_audio(tmp_path, sr=SAMPLE_RATE)

            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != SAMPLE_RATE:
                import librosa
                audio = librosa.resample(
                    audio.astype(np.float64), orig_sr=sr, target_sr=SAMPLE_RATE
                ).astype(np.float32)
        except Exception as e:
            raise HTTPException(400, f"无法读取音频: {e}")
        finally:
            os.unlink(tmp_path)

        result = await engine.transcribe(audio)

        if fmt == "text":
            return Response(result["text"], media_type="text/plain; charset=utf-8")

        return JSONResponse({
            "text": result["text"],
            "segments": result["segments"],
            "duration": result["duration"],
            "processing_time": round(time.time() - t0, 2),
            "rtf": round((time.time() - t0) / result["duration"], 3)
            if result["duration"] > 0 else 0,
        })

    @app.get("/health")
    async def health():
        import torch
        return {"status": "ok", "device": device, "cuda": torch.cuda.is_available()}

    @app.get("/api/models")
    async def models():
        return {"models": [{"id": "paraformer-large-vad-punc", "languages": ["zh"]}]}

    @app.get("/", response_class=HTMLResponse)
    async def root():
        return f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="UTF-8"><title>FunASR API</title>
<style>body{{font-family:sans-serif;max-width:760px;margin:40px auto}}table{{border-collapse:collapse}}td,th{{border:1px solid #ddd;padding:6px 12px}}code{{background:#f0f0f0;padding:1px 5px;border-radius:3px}}</style></head><body>
<h1>🎙️ FunASR 流式语音识别</h1><p>设备: <strong>{device}</strong> | <a href="/docs">API 文档</a></p>
<table><tr><th>端点</th><th>方法</th><th>说明</th></tr>
<tr><td><code>/api/transcribe</code></td><td>POST</td><td>上传文件转写</td></tr>
<tr><td><code>/api/models</code></td><td>GET</td><td>模型列表</td></tr>
<tr><td><code>/health</code></td><td>GET</td><td>健康检查</td></tr>
<tr><td><code>/docs</code></td><td>GET</td><td>Swagger 文档</td></tr>
<tr><td><code>/stream/asr</code></td><td>WS</td><td>流式实时识别</td></tr></table>
<p>WebSocket: <pre>ws://host:{app.state.port if hasattr(app.state,'port') else 8765}/stream/asr</pre></p>
</body></html>"""

    return app


async def _finalize(ws, engine, buffer):
    dur = len(buffer) / (SAMPLE_RATE * BYTES_PER_SAMPLE)
    if len(buffer) == 0:
        await ws.send_json({"type": "final", "text": "", "duration": 0})
        return

    logger.info(f"转写 {dur:.1f}s 音频...")
    await ws.send_json({"type": "status", "message": "正在转写..."})

    audio = np.frombuffer(buffer, dtype=np.int16).astype(np.float32)
    audio /= np.float32(32768.0)
    audio = audio.astype(np.float32)

    result = await engine.transcribe(audio)
    await ws.send_json({
        "type": "final",
        "text": result["text"],
        "segments": result["segments"],
        "duration": result["duration"],
    })


# ============================================================
# 主入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="FunASR 流式语音识别")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    args = parser.parse_args()

    if args.device == "cuda":
        try:
            import torch
            if not torch.cuda.is_available():
                logger.warning("CUDA 不可用，使用 CPU")
                args.device = "cpu"
        except Exception:
            args.device = "cpu"

    import uvicorn
    app = create_app(args.device)

    print(f"""
╔══════════════════════════════════════════════╗
║   FunASR 流式语音识别 API  v1.0               ║
╠══════════════════════════════════════════════╣
║  地址:  http://{args.host}:{args.port}                ║
║  REST:  http://{args.host}:{args.port}/api/transcribe ║
║  WS:    ws://{args.host}:{args.port}/stream/asr       ║
║  设备:  {args.device:<36}║
║  文档:  http://{args.host}:{args.port}/docs           ║
╚══════════════════════════════════════════════╝
""")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
