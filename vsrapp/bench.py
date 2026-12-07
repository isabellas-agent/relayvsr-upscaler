"""GPU benchmark + VRAM calibration.

Runs the real engine on random square tiles of increasing size and records, per size, the peak
VRAM above the loaded weights and the throughput.  Out-of-VRAM sizes are handled automatically
(see :func:`search`): the largest size that really runs is found by bisection and stored as a
hard tile limit for GPUs of this size, next to the fitted line.  A least-squares line through the points gives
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


ALIGN = 16
MIN_SIZE = 128
BISECT_STEPS = 4


def _align(size):
    return max(MIN_SIZE, int(size) // ALIGN * ALIGN)


def search(sizes, measure, log_fn=None):
    """Measure the requested sizes, then adapt automatically:

    * a size that runs out of VRAM does not end the benchmark: sizes between the largest one
      that worked and the smallest one that failed are bisected to find the real maximum;
    * if even the smallest size fails, smaller ones are tried (x0.7 each) down to 128 px;
    * if fewer than two sizes worked, a smaller one is added so a line can be fitted.

    ``measure(size, auto)`` returns (pixels, peak_bytes) or None on OOM.
    Returns (points, largest ok size, smallest OOM size)."""
    points, ok, oom = [], [], []

    def try_size(size, auto):
        if size in ok or size in oom:
            return
        result = measure(size, auto)
        if result is None:
            oom.append(size)
        else:
            ok.append(size)
            points.append(result)

    for size in sorted(set(sizes)):
        if oom and size >= min(oom):
            continue  # larger than a size that already failed
        try_size(size, False)

    size = min(oom) if oom and not ok else None
    while size is not None and not ok:
        size = _align(size * 0.7)
        if size in oom:
            break
        try_size(size, True)
        if size <= MIN_SIZE:
            break

    for _ in range(BISECT_STEPS):
        if not ok or not oom:
            break
        low = max(ok)
        above = [s for s in oom if s > low]
        if not above:
            break
        high = min(above)
        if high - low <= 4 * ALIGN:
            break
        middle = _align((low + high) / 2)
        if middle <= low or middle >= high:
            break
        try_size(middle, True)

    if len(ok) == 1:
        smaller = _align(min(ok) * 0.6)
        if smaller < min(ok):
            try_size(smaller, True)
    largest = max(ok) if ok else None
    failed = [s for s in oom if largest is None or s > largest]
    return points, largest, (min(failed) if failed else None)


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
        measure, close = _fake_measure(model, frames, gpu, emit)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu.uuid
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        measure, close = _real_measure(model, offload, frames, emit)
    try:
        points, largest, smallest_oom = search(sizes, measure)
    finally:
        close()

    result = {"points": len(points), "largest_ok": largest, "smallest_oom": smallest_oom}
    if smallest_oom:
        log.info("largest tile that ran: %s px, smallest that ran out of VRAM: %s px", largest, smallest_oom)
    if len(points) >= 2:
        per_pixel, fixed = fit(points)
        result.update(bytes_per_pixel=per_pixel, fixed_bytes=fixed)
        log.info("fit: %.0f bytes per input pixel (%.1f GiB per megapixel), fixed %.2f GiB",
                 per_pixel, per_pixel * 1e6 / GIB, fixed / GIB)
    else:
        log.warning("benchmark produced %d usable point(s); no line fitted", len(points))
    if params.get("save", True) and (len(points) >= 2 or (largest and smallest_oom)):
        if len(points) >= 2:
            vram.save_calibration(model, per_pixel, fixed, meta={
                "gpu": gpu.name, "gpu_index": gpu.index, "offload": offload, "frames": frames,
                "points": [{"pixels": p, "peak_bytes": b} for p, b in points], "measured_at": time.time(),
            })
        if largest and smallest_oom:
            # measured hard limit: never plan tiles larger than what really ran on this GPU size
            vram.record_limit(model, gpu.memory_total_mb, offload, largest * largest, source="benchmark")
        result["saved"] = True
        log.info("calibration for %s saved to %s", model, config.CALIBRATION_PATH)
    spec = bundles.spec_for(model)
    try:
        cost = (result["bytes_per_pixel"], result["fixed_bytes"]) if "bytes_per_pixel" in result else None
        result["max_tile_pixels"] = vram.max_tile_pixels(spec, [gpu], params.get("offload", "auto"), cost=cost)
    except ValueError as error:
        result["max_tile_error"] = str(error)
    emit({"type": "result", **result})
    return result


def _real_measure(model, offload, frames, emit):
    import torch

    from . import bundles, logs
    from .model.runtime import RelayVSREngine
    from .worker import is_oom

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

    def measure(size, auto):
        import gc

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        clip = [torch.randint(0, 255, (3, size, size), dtype=torch.uint8) for _ in range(frames)]
        finite = []
        started = time.perf_counter()
        failed = None
        try:
            with torch.inference_mode():
                for ok in engine.restore(clip, 0, info.scale, len(clip),
                                         postprocess=lambda p: bool(torch.isfinite(p).all())):
                    finite.append(ok)
            torch.cuda.synchronize()
        except Exception as error:
            if not is_oom(error):
                raise
            failed = str(error).splitlines()[0][:200]
        if failed is not None:
            peak = torch.cuda.max_memory_allocated(device) - base
            del clip
            gc.collect()
            torch.cuda.empty_cache()
            log.warning("%dx%d: out of VRAM after %.2f GiB above weights (%s); %s", size, size, peak / GIB,
                        failed, logs.cuda_summary(torch, device))
            emit({"type": "point", "size": size, "oom": True, "auto": auto})
            return None
        seconds = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated(device) - base
        point = {
            "type": "point", "size": size, "pixels": size * size, "peak_bytes": int(peak), "auto": auto,
            "fps": round(frames / seconds, 3), "seconds": round(seconds, 2), "finite": all(finite),
            "out_size": size * info.scale,
        }
        log.info("%dx%d -> %dx%d: peak %.2f GiB above weights, %.2f fps%s%s", size, size, size * info.scale,
                 size * info.scale, peak / GIB, point["fps"], "" if point["finite"] else ", NON-FINITE OUTPUT",
                 " (added automatically)" if auto else "")
        if not point["finite"]:
            log.error("model produced NaN/Inf - the weights or the INT8 kernels are not working on this GPU")
        emit(point)
        del clip
        return size * size, peak

    return measure, engine.free


def _fake_measure(model, frames, gpu, emit):
    """Dev mode: time the bicubic stand-in and synthesise peaks from the analytic model.

    ``VSR_FAKE_OOM_PIXELS`` makes sizes above that area fail like a CUDA OOM."""
    import torch

    from . import bundles, vram
    from .worker import FakeEngine, is_oom

    engine = FakeEngine(model)
    spec = bundles.fake_spec(model)
    per_pixel = vram.analytic_bytes_per_pixel(spec)
    emit({"type": "loaded", "weights_bytes": spec.wan_bytes + spec.flash_bytes, "seconds": 0})

    def measure(size, auto):
        clip = [torch.randint(0, 255, (3, size, size), dtype=torch.uint8) for _ in range(frames)]
        started = time.perf_counter()
        try:
            for _ in engine.restore(clip, 0, spec.scale, frames, postprocess=lambda p: None):
                pass
        except Exception as error:
            if not is_oom(error):
                raise
            log.warning("%dx%d (fake): out of memory", size, size)
            emit({"type": "point", "size": size, "oom": True, "auto": auto})
            return None
        seconds = max(time.perf_counter() - started, 1e-6)
        peak = int(per_pixel * size * size + 1.2 * GIB)
        log.info("%dx%d (fake): peak %.2f GiB, %.2f fps", size, size, peak / GIB, frames / seconds)
        emit({"type": "point", "size": size, "pixels": size * size, "peak_bytes": peak, "auto": auto,
              "fps": round(frames / seconds, 3), "seconds": round(seconds, 2), "finite": True,
              "out_size": size * spec.scale})
        return size * size, peak

    return measure, engine.free
