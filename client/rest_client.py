#!/usr/bin/env python3
"""
FunASR REST API — Python 客户端

用法:
    python rest_client.py --file meeting.wav
    python rest_client.py --file meeting.wav --host 192.168.1.100
    python rest_client.py --health          # 健康检查
"""

import argparse
import json
import sys
import time
from pathlib import Path


def check_health(host: str, port: int):
    import requests
    r = requests.get(f"http://{host}:{port}/health", timeout=5)
    if r.status_code == 200:
        d = r.json()
        print(f"状态: {'✅ 在线' if d.get('status') == 'ok' else '❌ 异常'}")
        print(f"设备: {d.get('device')}  |  CUDA: {d.get('cuda_available')}")
        print(f"模型: {d.get('model')}")
    else:
        print(f"❌ HTTP {r.status_code}")


def transcribe(host: str, port: int, path: Path, fmt: str = "json"):
    import requests

    url = f"http://{host}:{port}/api/transcribe"
    print(f"上传: {path.name}  →  {url}")
    t0 = time.time()

    with open(path, "rb") as f:
        r = requests.post(
            url,
            files={"file": (path.name, f)},
            data={"output_format": fmt},
            timeout=300,
        )

    elapsed = time.time() - t0

    if r.status_code != 200:
        print(f"❌ HTTP {r.status_code}: {r.text[:200]}")
        return

    if fmt == "text":
        print(r.text)
        print(f"\n耗时: {elapsed:.1f}s")
        return

    d = r.json()
    print(f"\n文本:\n{d['text']}")

    segs = d.get("segments", [])
    if segs:
        print(f"\n分段 ({len(segs)} 段):")
        for s in segs:
            print(f"  [{s['start']:>6.1f}s - {s['end']:>6.1f}s] {s['text']}")

    print(f"\n耗时: {elapsed:.1f}s  |  音频: {d['duration']}s  |  RTF: {d['rtf']}")


def main():
    parser = argparse.ArgumentParser(description="FunASR REST API 客户端")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--file", help="音频文件路径")
    parser.add_argument("--format", default="json", choices=["json", "text"])
    parser.add_argument("--health", action="store_true", help="健康检查")
    args = parser.parse_args()

    if args.health:
        check_health(args.host, args.port)
    elif args.file:
        path = Path(args.file)
        if not path.exists():
            print(f"文件不存在: {args.file}")
            sys.exit(1)
        transcribe(args.host, args.port, path, args.format)
    else:
        print("请指定 --file 或 --health")


if __name__ == "__main__":
    main()
