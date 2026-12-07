"""VRAM model used to size spatial tiles.

Relay-VSR's VRAM does not grow with ``chunk_len``: Flash only attends to the previous frame and
the Wan KV cache has a fixed number of reference slots.  It grows with the tile area:

* Wan KV cache: 2 (K,V) x layers x temporal slots x dim x 2 bytes per Wan token
  (one token per wan_stride^2 input pixels -> ~23 KB per input pixel for the 4x weights)
* Flash KV / condition caches and activations, pixel decode buffers (small in comparison)
* fixed: attention layout cache (<= 1 GiB) + gather buffer (<= 1 GiB) + CUDA context
* resident weights: everything without offload, roughly one Wan block + Flash with offload

The analytical numbers are a starting point; the benchmark (web UI "Benchmark" tab or
``python -m vsrapp bench``) measures the real peak on a GPU and stores a per-bundle calibration
that overrides them.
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


def _write(data):
    config.CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = config.CALIBRATION_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(config.CALIBRATION_PATH)


def save_calibration(bundle, bytes_per_pixel, fixed_bytes, meta=None):
    data = load_calibration()
    data[bundle] = {"bytes_per_pixel": float(bytes_per_pixel), "fixed_bytes": float(fixed_bytes), **(meta or {})}
    _write(data)
    log.info("VRAM calibration for %s: %.0f B/px, fixed %.2f GiB", bundle, bytes_per_pixel, fixed_bytes / GIB)


def set_calibration(bundle, bytes_per_pixel, fixed_bytes):
    """Manual override from the UI (GiB per megapixel is converted by the caller)."""
    if bytes_per_pixel <= 0 or fixed_bytes < 0:
        raise ValueError("bytes_per_pixel must be > 0 and fixed_bytes >= 0")
    save_calibration(bundle, bytes_per_pixel, fixed_bytes, meta={"manual": True})


def _limit_key(memory_total_mb, offload):
    return f"{int(round(memory_total_mb / 1024))}GB:{'offload' if offload else 'resident'}"


def tile_limits(bundle):
    """{gpu key: {"pixels", "source", "at"}} - largest tile area known to work, per GPU size."""
    return load_calibration().get("_limits", {}).get(bundle, {})


def record_limit(bundle, memory_total_mb, offload, pixels, source):
    """Cap the tile area for this bundle on GPUs of this size (after an OOM or a benchmark).

    Only ever lowers an existing cap unless ``source`` is a benchmark (which measured it)."""
    import time

    data = load_calibration()
    limits = data.setdefault("_limits", {}).setdefault(bundle, {})
    key = _limit_key(memory_total_mb, offload)
    current = limits.get(key)
    if current and source != "benchmark" and current["pixels"] <= pixels:
        return
    limits[key] = {"pixels": int(pixels), "source": source, "at": time.time()}
    _write(data)
    log.warning("tile limit for %s on %s GPUs: %d px (~%d² px), from %s", bundle, key, pixels, int(pixels**0.5),
                source)


def delete_calibration(bundle):
    data = load_calibration()
    removed = data.pop(bundle, None)
    limits = data.get("_limits", {}).pop(bundle, None)
    if removed is None and limits is None:
        raise KeyError(bundle)
    _write(data)
    log.info("VRAM calibration for %s removed; using the analytic estimate", bundle)


def cost_model(spec):
    """(bytes per model-input pixel, fixed bytes) for a bundle, calibrated when available."""
    calibration = load_calibration().get(spec.name)
    if calibration:
        return float(calibration["bytes_per_pixel"]), float(calibration["fixed_bytes"])
    return analytic_bytes_per_pixel(spec), FIXED_OVERHEAD


def max_tile_pixels(spec, gpus, offload_setting="auto", margin_gb=None, cost=None):
    """Largest tile (model-input pixels) that fits on the smallest selected GPU."""
    margin = (config.VRAM_MARGIN_GB if margin_gb is None else margin_gb) * GIB
    per_pixel, fixed = cost or cost_model(spec)
    budgets, caps = [], []
    limits = tile_limits(spec.name)
    for gpu in gpus:
        total = gpu.memory_total_mb * 1024**2
        offload = offload_for(gpu.memory_total_mb, offload_setting)
        budgets.append(total - margin - fixed - resident_bytes(spec, offload))
        cap = limits.get(_limit_key(gpu.memory_total_mb, offload))
        if cap:
            caps.append(int(cap["pixels"]))
    budget = min(budgets)
    if budget <= 0:
        raise ValueError("Selected GPU(s) do not have enough VRAM for the model weights")
    # keep tiles at least 256x256 so the model's local windows have context ...
    pixels = max(int(budget / per_pixel), 256 * 256)
    if caps:
        # ... unless measured: the largest tile that really ran / the limit after an OOM
        pixels = min(pixels, min(caps))
    return pixels


def report(spec, gpu_list, offload_setting="auto"):
    """Calibration state of one bundle + the resulting max tile per GPU (for the UI)."""
    calibration = load_calibration().get(spec.name)
    per_pixel, fixed = cost_model(spec)
    per_gpu = []
    for gpu in gpu_list:
        entry = {"index": gpu.index, "name": gpu.name, "memory_total_mb": gpu.memory_total_mb,
                 "offload": offload_for(gpu.memory_total_mb, offload_setting)}
        try:
            pixels = max_tile_pixels(spec, [gpu], offload_setting)
            entry.update(max_tile_pixels=pixels, max_tile_side=int(pixels**0.5))
        except ValueError as error:
            entry["error"] = str(error)
        per_gpu.append(entry)
    return {
        "model": spec.name,
        "calibrated": calibration is not None,
        "limits": tile_limits(spec.name),
        "calibration": calibration,
        "bytes_per_pixel": per_pixel,
        "fixed_bytes": fixed,
        "analytic_bytes_per_pixel": analytic_bytes_per_pixel(spec),
        "analytic_fixed_bytes": FIXED_OVERHEAD,
        "resident_bytes": {"offload": resident_bytes(spec, True), "no_offload": resident_bytes(spec, False)},
        "margin_bytes": config.VRAM_MARGIN_GB * GIB,
        "gpus": per_gpu,
    }
