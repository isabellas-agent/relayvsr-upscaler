"""GPU benchmark + VRAM calibration.

Runs the real engine on random square tiles of increasing size and records, per size, the peak
VRAM above the loaded weights and the throughput.  A least-squares line through the points gives
bytes per model-input pixel + a fixed part; saved as the bundle's calibration it replaces the
analytic estimate in ``vram.py`` that sizes the spatial tiles.

Always runs in its own process (``tasks.py``) pinned to one GPU, so the CUDA context and all
VRAM are released when it ends and the server process never initialises CUDA.
"""

import logging
import os
import time

log = logging.getLogger(__name__)

DEFAULT_SIZES = [256, 384, 512, 640, 768]
GIB = 1024**3


def fit(points):
    """points: [(pixels, peak_bytes)] -> (bytes per pixel incl. 10% headroom, fixed bytes)."""
    n = len(points)
    if n < 2:
        raise ValueError("need at least two successful sizes to calibrate")
    mean_x = sum(p for p, _ in points) / n
    mean_y = sum(b for _, b in points) / n
    var = sum((p - mean_x) ** 2 for p, _ in points)
    if var <= 0:
        raise ValueError("need at least two different sizes to calibrate")
    slope = sum((p - mean_x) * (b - mean_y) for p, b in points) / var
    intercept = mean_y - slope * mean_x
    slope = max(slope, 1.0)
    # headroom: 10% on the slope, CUDA context + fragmentation on the fixed part
    return slope * 1.1, max(0.0, intercept) + 0.5 * GIB


def run(params, emit):
    """params: gpu, model, offload (auto/on/off), sizes, frames, save.  emit(dict) reports progress."""
    from . import bundles, config, gpus, vram

    gpu = gpus.by_index([int(params["gpu"])])[0]
    model = params.get("model", "RelayVSR_X4")
    sizes = sorted({int(size) for size in params.get("sizes") or DEFAULT_SIZES})
    frames = max(2, int(params.get("frames", 6)))
    offload = vram.offload_for(gpu.memory_total_mb, params.get("offload", "auto"))
    log.info("benchmark on GPU %d (%s, %d MiB): model %s, offload %s, sizes %s, %d frames",
             gpu.index, gpu.name, gpu.memory_total_mb, model, offload, sizes, frames)
    emit({"type": "info", "gpu_name": gpu.name, "offload": offload})

    if config.FAKE_ENGINE:
        points = _run_fake(model, sizes, frames, emit)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu.uuid
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        points = _run_real(model, offload, sizes, frames, emit)

    result = {"points": len(points)}
    if len(points) >= 2:
        per_pixel, fixed = fit(points)
        result.update(bytes_per_pixel=per_pixel, fixed_bytes=fixed)
        log.info("fit: %.0f bytes per input pixel (%.1f GiB per megapixel), fixed %.2f GiB",
                 per_pixel, per_pixel * 1e6 / GIB, fixed / GIB)
        if params.get("save", True):
            vram.save_calibration(model, per_pixel, fixed, meta={
                "gpu": gpu.name, "gpu_index": gpu.index, "offload": offload, "frames": frames,
                "points": [{"pixels": p, "peak_bytes": b} for p, b in points], "measured_at": time.time(),
            })
            result["saved"] = True
            log.info("calibration for %s saved to %s", model, config.CALIBRATION_PATH)
        spec = bundles.spec_for(model)
        result["max_tile_pixels"] = vram.max_tile_pixels(
            spec, [gpu], params.get("offload", "auto"), cost=(per_pixel, fixed))
    else:
        log.warning("benchmark produced %d usable point(s); calibration not changed", len(points))
    emit({"type": "result", **result})
    return result


def _run_real(model, offload, sizes, frames, emit):
    import torch

    from . import bundles, logs
    from .model.runtime import RelayVSREngine

    info = bundles.ensure(model)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    log.info("device: %s", logs.cuda_summary(torch, device))
    started = time.perf_counter()
    engine = RelayVSREngine(info, dtype="bf16", offload=offload, device=device, attention="sdpa")
    with torch.inference_mode():
        engine.load()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated(device)
    log.info("model loaded in %.1f s; weights in VRAM %.2f GiB; %s",
             time.perf_counter() - started, base / GIB, logs.cuda_summary(torch, device))
    emit({"type": "loaded", "weights_bytes": base, "seconds": round(time.perf_counter() - started, 1)})

    points = []
    for size in sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        clip = [torch.randint(0, 255, (3, size, size), dtype=torch.uint8) for _ in range(frames)]
        finite = []
        started = time.perf_counter()
        try:
            with torch.inference_mode():
                for ok in engine.restore(clip, 0, info.scale, len(clip),
                                         postprocess=lambda p: bool(torch.isfinite(p).all())):
                    finite.append(ok)
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError:
            log.warning("%dx%d: out of memory (%s)", size, size, logs.cuda_summary(torch, device))
            emit({"type": "point", "size": size, "oom": True})
            torch.cuda.empty_cache()
            break
        seconds = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated(device) - base
        point = {
            "type": "point", "size": size, "pixels": size * size, "peak_bytes": int(peak),
            "fps": round(frames / seconds, 3), "seconds": round(seconds, 2), "finite": all(finite),
            "out_size": size * info.scale,
        }
        log.info("%dx%d -> %dx%d: peak %.2f GiB above weights, %.2f fps%s", size, size, size * info.scale,
                 size * info.scale, peak / GIB, point["fps"], "" if point["finite"] else ", NON-FINITE OUTPUT")
        if not point["finite"]:
            log.error("model produced NaN/Inf - the weights or the INT8 kernels are not working on this GPU")
        emit(point)
        points.append((size * size, peak))
        del clip
    engine.free()
    return points


def _run_fake(model, sizes, frames, emit):
    """Dev mode: time the bicubic stand-in and synthesise peaks from the analytic model."""
    import torch

    from . import bundles, vram
    from .worker import FakeEngine

    engine = FakeEngine(model)
    spec = bundles.fake_spec(model)
    per_pixel = vram.analytic_bytes_per_pixel(spec)
    emit({"type": "loaded", "weights_bytes": spec.wan_bytes + spec.flash_bytes, "seconds": 0})
    points = []
    for size in sizes:
        clip = [torch.randint(0, 255, (3, size, size), dtype=torch.uint8) for _ in range(frames)]
        started = time.perf_counter()
        for _ in engine.restore(clip, 0, spec.scale, frames, postprocess=lambda p: None):
            pass
        seconds = max(time.perf_counter() - started, 1e-6)
        peak = int(per_pixel * size * size + 1.2 * GIB)
        log.info("%dx%d (fake): peak %.2f GiB, %.2f fps", size, size, peak / GIB, frames / seconds)
        emit({"type": "point", "size": size, "pixels": size * size, "peak_bytes": peak,
              "fps": round(frames / seconds, 3), "seconds": round(seconds, 2), "finite": True,
              "out_size": size * spec.scale})
        points.append((size * size, peak))
    return points
