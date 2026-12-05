"""VRAM model used to size spatial tiles.

Relay-VSR's VRAM does not grow with ``chunk_len``: Flash only attends to the previous frame and
the Wan KV cache has a fixed number of reference slots.  It grows with the tile area:

* Wan KV cache: 2 (K,V) x layers x temporal slots x dim x 2 bytes per Wan token
  (one token per wan_stride^2 input pixels -> ~23 KB per input pixel for the 4x weights)
* Flash KV / condition caches and activations, pixel decode buffers (small in comparison)
* fixed: attention layout cache (<= 1 GiB) + gather buffer (<= 1 GiB) + CUDA context
* resident weights: everything without offload, roughly one Wan block + Flash with offload

The analytical numbers are a starting point; ``python -m vsrapp.cli bench`` measures the real
peak on a GPU and stores per-bundle calibration that overrides them.
"""

import json
import logging

from . import config

log = logging.getLogger(__name__)

GIB = 1024**3
FIXED_OVERHEAD = 2.5 * GIB
OFFLOAD_THRESHOLD_MB = 32 * 1024  # README: disable offload on 32 GB+ cards


def offload_for(memory_total_mb, setting="auto"):
    if setting == "on":
        return True
    if setting == "off":
        return False
    return memory_total_mb < OFFLOAD_THRESHOLD_MB


def resident_bytes(spec, offload):
    if not offload:
        return spec.wan_bytes + spec.flash_bytes
    per_block = spec.wan_bytes / max(1, spec.wan_layers)
    return spec.flash_bytes + 2 * per_block + 0.3 * GIB


def analytic_bytes_per_pixel(spec):
    wan_tokens = 1.0 / spec.wan_stride**2
    wan_kv = 2 * spec.wan_layers * spec.wan_temporal_frames * spec.wan_dim * 2
    wan_act = spec.wan_dim * 2 * 24
    flash_tokens = 1.0 / spec.latent_stride**2
    flash_kv = 2 * spec.flash_depth * spec.flash_kv_dim * 2 * 3
    flash_act = 512 * 2 * 24
    decode = spec.scale**2 * 3 * 4 * 4
    return wan_tokens * (wan_kv + wan_act) + flash_tokens * (flash_kv + flash_act) + decode


def load_calibration():
    try:
        return json.loads(config.CALIBRATION_PATH.read_text())
    except (OSError, ValueError):
        return {}


def save_calibration(bundle, bytes_per_pixel, fixed_bytes):
    data = load_calibration()
    data[bundle] = {"bytes_per_pixel": bytes_per_pixel, "fixed_bytes": fixed_bytes}
    config.CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.CALIBRATION_PATH.write_text(json.dumps(data, indent=2))


def cost_model(spec):
    """(bytes per model-input pixel, fixed bytes) for a bundle, calibrated when available."""
    calibration = load_calibration().get(spec.name)
    if calibration:
        return float(calibration["bytes_per_pixel"]), float(calibration["fixed_bytes"])
    return analytic_bytes_per_pixel(spec), FIXED_OVERHEAD


def max_tile_pixels(spec, gpus, offload_setting="auto", margin_gb=None):
    """Largest tile (model-input pixels) that fits on the smallest selected GPU."""
    margin = (config.VRAM_MARGIN_GB if margin_gb is None else margin_gb) * GIB
    per_pixel, fixed = cost_model(spec)
    budgets = []
    for gpu in gpus:
        total = gpu.memory_total_mb * 1024**2
        offload = offload_for(gpu.memory_total_mb, offload_setting)
        budgets.append(total - margin - fixed - resident_bytes(spec, offload))
    budget = min(budgets)
    if budget <= 0:
        raise ValueError("Selected GPU(s) do not have enough VRAM for the model weights")
    pixels = int(budget / per_pixel)
    # keep tiles at least 256x256 so the model's local windows have context
    return max(pixels, 256 * 256)
