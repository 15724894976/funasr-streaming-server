# FunASR 流式语音识别服务

基于阿里达摩院 [FunASR](https://github.com/modelscope/FunASR) 的流式语音识别 API 服务，单端口同时支持 REST 和 WebSocket。

## 功能

- **WebSocket 流式识别** — 实时推送 PCM 音频，服务端返回完整转写结果
- **REST API 批量转写** — 上传音频文件，返回带标点、时间戳的结果
- **Paraformer-large 模型** — 自动 VAD + 标点恢复 + 语句分段

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 启动服务
python server.py

# 指定参数
python server.py --port 8765 --device cuda
```

## API

所有端点共用同一端口（默认 8765）：

| 端点 | 方法 | 说明 |
|------|------|------|
| `/api/transcribe` | POST | 上传音频文件转写 |
| `/stream/asr` | WebSocket | 流式实时识别 |
| `/api/models` | GET | 模型列表 |
| `/health` | GET | 健康检查 |
| `/docs` | GET | Swagger 交互文档 |

## WebSocket 协议

```
1. 连接 ws://host:8765/stream/asr
2. 接收握手: {"type":"ready", "sample_rate":16000}
3. 发送 PCM int16 音频块（16kHz, mono）
4. 发送: {"type":"end"}
5. 接收: {"type":"final", "text":"...", "segments":[...]}
```

## 客户端示例

```bash
# WebSocket
python client/ws_client.py --file meeting.wav

# REST API
python client/rest_client.py --file meeting.wav
python client/rest_client.py --health
```

## 部署

### 直接启动

```bash
chmod +x start.sh && ./start.sh
```

### systemd

```bash
sudo cp systemd/funasr-streaming.service /etc/systemd/system/
sudo cp -r . /opt/funasr-streaming-server/
sudo systemctl enable --now funasr-streaming
```

### Docker

```bash
docker build -t funasr-streaming .
docker run -d --gpus all -p 8765:8765 funasr-streaming
```

## 环境要求

- Python 3.10+
- CUDA 12.x（GPU 推荐）/ CPU 亦可
- 内存 4GB+（CPU）/ 8GB+（GPU）
- 首次启动从 ModelScope 下载模型（约 2GB）

## 项目结构

```
funasr-streaming-server/
├── server.py              # 主服务（单端口 REST+WS）
├── requirements.txt       # Python 依赖
├── Dockerfile             # Docker 镜像
├── start.sh / start.bat   # 一键启动
├── client/                # 客户端示例
├── web/                   # 浏览器测试页
└── systemd/               # systemd 配置
```
