"""Runtime configuration, read from environment variables once at import time."""

import os
from pathlib import Path


def _path(name, default):
    return Path(os.environ.get(name, default))


DATA_DIR = _path("VSR_DATA_DIR", "/data")
MODELS_DIR = _path("VSR_MODELS_DIR", "/models")
UPLOAD_DIR = _path("VSR_UPLOAD_DIR", str(DATA_DIR / "uploads"))
OUTPUT_DIR = _path("VSR_OUTPUT_DIR", str(DATA_DIR / "outputs"))
JOBS_DIR = _path("VSR_JOBS_DIR", str(DATA_DIR / "jobs"))
DB_PATH = _path("VSR_DB_PATH", str(DATA_DIR / "jobs.sqlite3"))
CALIBRATION_PATH = _path("VSR_CALIBRATION", str(DATA_DIR / "vram_calibration.json"))
# Chunk frames are exchanged with the GPU workers through memory-mapped files here.
# /dev/shm keeps them in RAM; give the container a large enough shm_size.
SCRATCH_DIR = _path("VSR_SCRATCH_DIR", "/dev/shm/relayvsr")

# Host RAM the pipeline may use for in-flight chunk buffers (input + tile outputs + composed frames).
RAM_BUDGET_GB = float(os.environ.get("VSR_RAM_BUDGET_GB", "20"))
# VRAM kept free on every GPU on top of the estimate.
VRAM_MARGIN_GB = float(os.environ.get("VSR_VRAM_MARGIN_GB", "3"))
# Frames per output segment before it is closed (resume granularity).
SEGMENT_FRAMES = int(os.environ.get("VSR_SEGMENT_FRAMES", "600"))
# Download missing model weights from Hugging Face on demand.
AUTO_DOWNLOAD = os.environ.get("VSR_AUTO_DOWNLOAD", "1") not in ("0", "false", "no")
# Development only: replace the model by a bicubic upscaler so the app runs without a GPU.
FAKE_ENGINE = os.environ.get("VSR_FAKE_ENGINE", "0") in ("1", "true", "yes")


def ensure_dirs():
    for path in (DATA_DIR, UPLOAD_DIR, OUTPUT_DIR, JOBS_DIR, SCRATCH_DIR, MODELS_DIR):
        path.mkdir(parents=True, exist_ok=True)
