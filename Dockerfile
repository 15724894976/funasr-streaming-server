# FunASR 流式语音识别服务
# 构建: docker build -t funasr-streaming .
# GPU:  docker run -d --gpus all -p 8765:8765 funasr-streaming
# CPU:  docker run -d -p 8765:8765 funasr-streaming --device cpu

FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 HF_ENDPOINT=https://hf-mirror.com
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY server.py .
RUN mkdir -p /app/models && export MODELSCOPE_CACHE=/app/models
EXPOSE 8765
ENTRYPOINT ["python", "server.py"]
CMD ["--host", "0.0.0.0", "--port", "8765"]
