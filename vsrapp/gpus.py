"""GPU inventory via nvidia-smi plus a cached NVENC capability probe.

The main process never initialises CUDA through torch; GPU workers are separate processes
pinned with CUDA_VISIBLE_DEVICES=<uuid>.  Indices follow nvidia-smi (PCI bus order); the
container sets CUDA_DEVICE_ORDER=PCI_BUS_ID so NVENC's ``gpu`` option uses the same order.
"""

import logging
import shutil
import subprocess
import threading
from dataclasses import asdict, dataclass

from . import config

log = logging.getLogger(__name__)


@dataclass
class GPU:
    index: int
    uuid: str
    name: str
    memory_total_mb: int
    memory_used_mb: int
    utilization: int
    nvenc: bool | None = None

    def to_dict(self):
        return asdict(self)


_nvenc_cache = {}
_nvenc_lock = threading.Lock()

_FAKE = [
    GPU(0, "GPU-fake-0", "Fake CMP 170HX", 65536, 0, 0, False),
    GPU(1, "GPU-fake-1", "Fake RTX 3090", 24576, 0, 0, False),
]


def list_gpus(probe_nvenc=True):
    if config.FAKE_ENGINE and shutil.which("nvidia-smi") is None:
        return [GPU(**asdict(gpu)) for gpu in _FAKE]
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=True, capture_output=True, text=True, timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError) as error:
        log.warning("nvidia-smi failed: %s", error)
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 6:
            continue
        index, uuid, name, total, used, util = parts[:6]

        def num(value):
            try:
                return int(float(value))
            except ValueError:
                return 0

        gpu = GPU(int(index), uuid, name, num(total), num(used), num(util))
        if probe_nvenc:
            gpu.nvenc = nvenc_available(gpu.index)
        gpus.append(gpu)
    return gpus


def by_index(indices):
    known = {gpu.index: gpu for gpu in list_gpus(probe_nvenc=False)}
    missing = [index for index in indices if index not in known]
    if missing:
        raise ValueError(f"Unknown GPU index(es): {missing}")
    return [known[index] for index in indices]


def nvenc_available(index):
    """Encode one small HEVC frame on GPU ``index`` to find out whether it has NVENC."""
    with _nvenc_lock:
        if index in _nvenc_cache:
            return _nvenc_cache[index]
        ok = False
        try:
            import io

            import av
            import numpy as np

            buffer = io.BytesIO()
            with av.open(buffer, mode="w", format="mp4") as output:
                stream = output.add_stream("hevc_nvenc", rate=30)
                stream.width, stream.height, stream.pix_fmt = 256, 256, "yuv420p"
                stream.options = {"gpu": str(index)}
                frame = av.VideoFrame.from_ndarray(np.zeros((256, 256, 3), np.uint8), format="rgb24")
                for packet in stream.encode(frame.reformat(format="yuv420p")):
                    output.mux(packet)
                for packet in stream.encode(None):
                    output.mux(packet)
            ok = True
        except Exception as error:
            log.info("GPU %s has no usable NVENC: %s", index, error)
        _nvenc_cache[index] = ok
        return ok
