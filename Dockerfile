FROM python:3.12-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/data/hf_cache \
    STARBODY_HOST=0.0.0.0 \
    STARBODY_PORT=8080

WORKDIR /app

RUN groupadd --system starbody && useradd --system --gid starbody --create-home starbody \
    && mkdir -p /data/hf_cache /app/smp_local_vault \
    && chown -R starbody:starbody /app /data

COPY . /app

RUN python -m pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --index-url "${TORCH_INDEX_URL}" torch \
    && pip install --no-cache-dir numpy safetensors "cryptography>=50.0.0" fastapi "opentelemetry-api<1.46.0" "uvicorn[standard]" websockets httpx starlette transformers \
    && pip install --no-cache-dir --no-deps --no-build-isolation -e . \
    && chown -R starbody:starbody /app /data

USER starbody

EXPOSE 8000 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; p = os.environ.get('STARBODY_PORT', '8080'); urllib.request.urlopen(f'http://127.0.0.1:{p}/health', timeout=3)"

CMD ["python", "starbody_cli.py", "serve", "--model", "sandbox", "--host", "0.0.0.0", "--port", "8080"]
