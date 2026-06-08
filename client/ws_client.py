#!/usr/bin/env python3
"""
FunASR WebSocket 流式识别客户端

用法:
    python ws_client.py --file meeting.wav
    python ws_client.py --file meeting.wav --host 192.168.1.100 --port 8765
"""

import argparse
import asyncio
import json
import time
import sys
from pathlib import Path

import numpy as np


async def stream_file(uri: str, audio_path: Path, chunk_ms: int = 200):
    import soundfile as sf
    import librosa
    import websockets

    audio, sr = sf.read(audio_path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        audio = librosa.resample(audio.astype(np.float64), orig_sr=sr, target_sr=16000)
    audio = audio.astype(np.float32)

    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
    print(f"音频: {audio_path.name} ({len(pcm)/32000:.1f}s)")

    chunk_bytes = int(16000 * chunk_ms / 1000 * 2)
    t0 = time.time()

    async with websockets.connect(uri, max_size=200 << 20) as ws:
        msg = json.loads(await ws.recv())
        print(f"服务端: {msg.get('message', '已连接')}")

        for i in range(0, len(pcm), chunk_bytes):
            chunk = pcm[i : i + chunk_bytes]
            if not chunk:
                break
            await ws.send(chunk)

        print("发送完成，请求转写...")
        await ws.send(json.dumps({"type": "end"}))

        while True:
            resp = json.loads(await asyncio.wait_for(ws.recv(), timeout=120))
            t = resp.get("type", "")
            if t == "status":
                print(f"  {resp['message']}")
            elif t == "final":
                elapsed = time.time() - t0
                print(f"\n{'=' * 50}")
                print(f"结果 ({resp.get('duration', '?')}s 音频, {elapsed:.1f}s):")
                print(resp["text"])
                segs = resp.get("segments", [])
                if segs:
                    print(f"\n分段 ({len(segs)} 段):")
                    for s in segs:
                        print(f"  [{s['start']:>6.1f}s - {s['end']:>6.1f}s] {s['text']}")
                break
            elif t == "error":
                print(f"错误: {resp['message']}")
                break


def main():
    parser = argparse.ArgumentParser(description="FunASR WebSocket 客户端")
    parser.add_argument("--file", required=True, help="音频文件路径")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--chunk-ms", type=int, default=200)
    args = parser.parse_args()

    path = Path(args.file)
    if not path.exists():
        print(f"文件不存在: {args.file}")
        sys.exit(1)

    uri = f"ws://{args.host}:{args.port}/stream/asr"
    asyncio.run(stream_file(uri, path, args.chunk_ms))


if __name__ == "__main__":
    main()
