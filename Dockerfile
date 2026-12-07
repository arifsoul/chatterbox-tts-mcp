FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_XET=1 \
    TTS_MODELS_DIR=/app/models \
    HF_HOME=/app/hf_cache \
    HF_HUB_CACHE=/app/hf_cache/hub

RUN apt-get update -qq && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
      sox libsox-fmt-all ffmpeg libsndfile1 curl git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
COPY scripts/relax_chatterbox_metadata.py /app/scripts/relax_chatterbox_metadata.py
RUN pip install --upgrade pip && \
    pip install -r /app/requirements.txt && \
    pip install --no-deps chatterbox-tts && \
    python3 /app/scripts/relax_chatterbox_metadata.py

COPY app /app/app
COPY scripts /app/scripts
COPY .env.example /app/.env.example

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers", "--forwarded-allow-ips", "*"]
