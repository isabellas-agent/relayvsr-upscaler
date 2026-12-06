# Relay-VSR upscaler: FastAPI web UI + multi-GPU worker processes.
# cu128 needs NVIDIA driver >= 570; for newer drivers build with TORCH_INDEX=.../cu132 TORCH_VERSION=2.15.0.
# GPUs come from the NVIDIA Container Toolkit; the "video" capability is needed for NVENC.
# gcc: Triton (used by comfy-kitchen's INT8 kernels when its CUDA backend is unavailable) JIT-builds a launcher.
FROM python:3.12-slim-bookworm

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
ARG TORCH_VERSION=2.11.0

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    VSR_DATA_DIR=/data \
    VSR_MODELS_DIR=/models \
    VSR_SCRATCH_DIR=/dev/shm/relayvsr \
    VSR_LOG_LEVEL=INFO \
    HF_HOME=/models/.hf-cache

RUN echo 'APT::Sandbox::User "root";' > /etc/apt/apt.conf.d/99sandbox \
 && apt-get update \
 && apt-get install -y --no-install-recommends tini gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
ENV UV_SYSTEM_PYTHON=1 UV_NO_CACHE=1 UV_HTTP_TIMEOUT=300

WORKDIR /app
RUN uv pip install "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX}"
COPY requirements.txt .
RUN uv pip install -r requirements.txt
COPY vsrapp ./vsrapp

VOLUME ["/data", "/models"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/jobs')" || exit 1
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python", "-m", "vsrapp", "serve", "--host", "0.0.0.0", "--port", "8000"]
