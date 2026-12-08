"""GPU worker process: one per selected GPU, each with its own Relay-VSR engine.

Workers pull (chunk, region, tile) units from one shared queue, so every unit goes to the next
free GPU.  Frames travel through memory-mapped files in the scratch dir; only small metadata
dicts go through the multiprocessing queues.

Temporal chunks are independent for Relay-VSR: ``RelayVSREngine.restore`` creates a fresh
seeded RunState (generator, Wan KV, Flash KV) per call, so a chunk gives the same pixels on
whichever GPU it runs.

Out of VRAM: a unit that hits CUDA OOM is not failed.  The worker frees the memory, lowers its
tile limit to 70 % of the area that failed and redoes the unit as a grid of smaller overlapping
sub-tiles (blended with the same ramps as the pipeline's tiles), repeating down to
``MIN_TILE_PIXELS``.  The new limit is reported to the pipeline (``oom`` message) so later chunks
are planned with smaller tiles, and stored in the VRAM calibration for the next jobs.  The
number of frames per chunk does not change VRAM for Relay-VSR (fixed-size KV caches), so tiles
are the knob that matters.
"""

import logging
import os
import time
import traceback

from . import logs

log = logging.getLogger(__name__)


MIN_TILE_PIXELS = 160 * 160
OOM_SHRINK = 0.7


class Aborted(Exception):
    pass


def is_oom(error):
    text = str(error)
    return (type(error).__name__ == "OutOfMemoryError" or "out of memory" in text.lower()
            or "CUBLAS_STATUS_ALLOC_FAILED" in text or "CUDNN_STATUS_ALLOC_FAILED" in text)


def _free_cuda(device):
    import gc

    gc.collect()
    if device is not None and device.type == "cuda":
        import torch

        torch.cuda.empty_cache()


def run(gpu_uuid, gpu_index, bundle_name, offload, task_queue, result_queue, abort_event, fake, log_path=None):
    # Must happen before torch initialises CUDA in this (spawned) process.
    if not fake:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    logs.setup(f"gpu{gpu_index}-worker")
    if log_path:
        logs.add_file(log_path)
    log.info("worker pid %d for GPU %d (%s): model %s, offload %s%s", os.getpid(), gpu_index, gpu_uuid,
             bundle_name, offload, " [fake engine]" if fake else "")
    started = time.perf_counter()
    try:
        try:
            engine, device = _load(bundle_name, offload, fake)
        except Exception as error:
            if offload or not is_oom(error):
                raise
            log.warning("GPU %d: out of memory while loading the weights; retrying with weight offload", gpu_index)
            _free_cuda(None)
            import torch

            torch.cuda.empty_cache()
            engine, device = _load(bundle_name, True, fake)
    except BaseException as error:
        log.exception("GPU %d: model load failed", gpu_index)
        result_queue.put({"type": "load_error", "gpu": gpu_index, "error": _describe(error)})
        return
    log.info("GPU %d: model ready in %.1f s; %s", gpu_index, time.perf_counter() - started, _memory(device))
    result_queue.put({"type": "ready", "gpu": gpu_index})

    def check():
        if abort_event.is_set():
            raise Aborted()

    limit = None  # tile area (model-input px) learned from OOMs on this GPU
    while True:
        task = task_queue.get()
        if task is None:
            break
        started = time.perf_counter()
        log.debug("GPU %d: unit %s (%d frames, crop %s, model input %s, tile %s)", gpu_index, task["unit"],
                  task["frames"], task["crop"], task["model_input"], task["tile"])
        try:
            check()
            _reset_peak(device)
            progress = _progress_reporter(task["unit"], gpu_index, result_queue)
            limit = _run_unit(engine, device, task, check, limit, gpu_index, result_queue, progress)
            seconds = time.perf_counter() - started
            log.info("GPU %d: unit %s done, %d frames in %.1f s (%.2f fps); %s", gpu_index, task["unit"],
                     task["frames"], seconds, task["frames"] / max(seconds, 1e-6), _memory(device))
            result_queue.put({"type": "done", "unit": task["unit"], "gpu": gpu_index, "seconds": seconds})
        except Aborted:
            log.info("GPU %d: unit %s aborted", gpu_index, task["unit"])
            result_queue.put({"type": "aborted", "unit": task["unit"], "gpu": gpu_index})
        except BaseException as error:
            log.exception("GPU %d: unit %s failed (tile %s, model input %s); %s", gpu_index, task["unit"],
                          task["tile"], task["model_input"], _memory(device))
            result_queue.put({"type": "error", "unit": task["unit"], "gpu": gpu_index, "error": _describe(error)})
    log.info("GPU %d: worker stopping", gpu_index)
    try:
        engine.free()
    except Exception:
        log.debug("engine.free failed", exc_info=True)


def _memory(device):
    if device is None or device.type != "cuda":
        return "cpu"
    import torch

    return logs.cuda_summary(torch, device)


def _reset_peak(device):
    if device is not None and device.type == "cuda":
        import torch

        torch.cuda.reset_peak_memory_stats(device)


def _describe(error):
    text = f"{type(error).__name__}: {error}"
    if is_oom(error) and "offload" not in text:
        text += " -- set weight offload 'on', raise input_downscale or use the INT8 model"
    return text + "\n" + traceback.format_exc(limit=8)


def _load(bundle_name, offload, fake):
    import torch

    if fake:
        return FakeEngine(bundle_name), torch.device("cpu")
    from . import bundles
    from .model.runtime import RelayVSREngine

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in the worker - check the NVIDIA container runtime / driver")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    log.info("torch %s, CUDA %s, device %s", torch.__version__, torch.version.cuda, logs.cuda_summary(torch, device))
    info = bundles.resolve(bundle_name)
    from .convert import is_int8

    int8 = is_int8(info.wan_path)
    log.info("bundle %s: wan %s (%.2f GiB%s), flash %s", bundle_name, info.wan_path.name,
             info.wan_path.stat().st_size / 2**30, ", INT8" if int8 else "", info.flash_path.name)
    engine = RelayVSREngine(info, dtype="bf16", offload=offload, device=device, attention="sdpa")
    with torch.inference_mode():
        engine.load()
    if int8:
        _check_int8(engine, device)
    return engine, device


def _package_version(name):
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return "?"


def _check_int8(engine, device):
    """Log the comfy-kitchen backend and compare its INT8 GEMM against a plain dequantized GEMM."""
    import comfy_kitchen
    import torch
    import torch.nn.functional as F

    try:
        backends = comfy_kitchen.list_backends()
        log.info("comfy-kitchen %s backends: %s", _package_version("comfy-kitchen"), {
            name: "ok" if b.get("available") and not b.get("disabled") else (b.get("unavailable_reason") or "disabled")
            for name, b in backends.items()})
    except Exception:
        log.warning("could not list comfy-kitchen backends", exc_info=True)
    weight = engine.wan.blocks[0]["sq_w"]
    if not hasattr(weight, "dequantize"):
        log.warning("INT8 bundle but block 0 is not quantized")
        return
    with torch.inference_mode():
        weight = weight.to(device)
        x = torch.randn(256, weight.shape[1], device=device, dtype=torch.bfloat16)
        fast = F.linear(x, weight).float()
        reference = F.linear(x, weight.dequantize().to(torch.bfloat16)).float()
        error = ((fast - reference).norm() / reference.norm().clamp_min(1e-12)).item()
    if not torch.isfinite(fast).all() or error > 0.05:
        raise RuntimeError(f"INT8 kernel self-check failed on this GPU (relative error {error:.4f}); "
                           "use the BF16 bundle")
    log.info("INT8 kernel self-check ok (relative error %.4f vs dequantized GEMM)", error)


def _progress_reporter(unit, gpu_index, result_queue, interval=1.0):
    """callable(fraction 0..1) that sends the unit's progress to the pipeline, at most once per interval."""
    last = [0.0]

    def report(fraction):
        now = time.monotonic()
        if now - last[0] >= interval:
            last[0] = now
            result_queue.put({"type": "progress", "unit": unit, "gpu": gpu_index, "fraction": round(fraction, 4)})

    return report


def _run_unit(engine, device, task, check, limit, gpu_index, result_queue, progress=None):
    """Process one unit, splitting it into sub-tiles after CUDA OOM.  Returns the tile limit."""
    tx0, tx1, ty0, ty1 = task["tile"]
    area = (tx1 - tx0) * (ty1 - ty0)
    while True:
        attempted = area
        oom = None
        try:
            if limit and area > limit:
                attempted = _process_split(engine, device, task, check, limit, progress)
            else:
                _process(engine, device, task, check, progress)
            return limit
        except Exception as error:
            if not is_oom(error):
                raise
            oom = f"{type(error).__name__}: {str(error).splitlines()[0][:300]}"
        # outside the except block so the traceback no longer pins the failed tensors
        _free_cuda(device)
        new_limit = int(min(limit or attempted, attempted) * OOM_SHRINK)
        if new_limit < MIN_TILE_PIXELS:
            raise RuntimeError(
                f"out of VRAM even with {int(attempted ** 0.5)}x{int(attempted ** 0.5)} px tiles ({oom}); "
                "the model weights alone may not fit - set weight offload to 'on', raise input_downscale "
                "or use the INT8 model")
        log.warning("GPU %d: unit %s out of VRAM at %d px tile area (%dx%d); retrying with tiles of at most "
                    "%d px (~%dx%d); %s", gpu_index, task["unit"], attempted, tx1 - tx0, ty1 - ty0, new_limit,
                    int(new_limit ** 0.5), int(new_limit ** 0.5), _memory(device))
        limit = new_limit
        result_queue.put({"type": "oom", "unit": task["unit"], "gpu": gpu_index, "pixels": attempted,
                          "limit": limit})


def _process_split(engine, device, task, check, limit, progress=None):
    """Run one unit as a grid of overlapping sub-tiles and blend them into the unit's output.

    Returns the largest sub-tile area (for OOM accounting)."""
    import numpy as np

    from . import layout

    tx0, tx1, ty0, ty1 = task["tile"]
    out_w, out_h = task["out_size"]
    overlap, stride = int(task.get("overlap", 64)), int(task.get("stride", 16))
    region = layout.Region("unit", 0, 0, tx1 - tx0, ty1 - ty0, 0, 0, out_w, out_h, tx1 - tx0, ty1 - ty0)
    cols, rows = layout.auto_grid(region.in_w, region.in_h, limit, overlap, stride)
    layout.plan_tiles(region, cols, rows, overlap, stride)
    largest = max((t.x1 - t.x0) * (t.y1 - t.y0) for t in region.tiles)
    log.info("unit %s: %dx%d split into %dx%d sub-tiles (<= %d px each)", task["unit"], tx1 - tx0, ty1 - ty0,
             cols, rows, largest)
    paths = []
    try:
        count = len(region.tiles)
        for number, sub in enumerate(region.tiles):
            path = f"{task['output']}.sub{sub.index}"
            paths.append(path)
            sub_progress = None if progress is None else (lambda f, k=number: progress((k + f) / count))
            _process(engine, device, {
                **task, "tile": [tx0 + sub.x0, tx0 + sub.x1, ty0 + sub.y0, ty0 + sub.y1],
                "out_size": [sub.out_w, sub.out_h], "output": path,
            }, check, sub_progress)
        n = task["frames"]
        parts = [np.memmap(path, dtype=np.uint8, mode="r", shape=(n, sub.out_h, sub.out_w, 3))
                 for path, sub in zip(paths, region.tiles)]
        output = np.memmap(task["output"], dtype=np.uint8, mode="w+", shape=(n, out_h, out_w, 3))
        for index in range(n):
            check()
            output[index] = layout.compose_region([part[index] for part in parts], region)
        output.flush()
        del output, parts
    finally:
        for path in paths:
            try:
                os.unlink(path)
            except OSError:
                pass
    return largest


def _process(engine, device, task, check, progress=None):
    import numpy as np
    import torch
    import torch.nn.functional as F

    n, height, width = task["frames"], task["height"], task["width"]
    frames = np.memmap(task["input"], dtype=np.uint8, mode="r", shape=(n, height, width, 3))
    x0, y0, x1, y1 = task["crop"]
    in_w, in_h = task["model_input"]
    tx0, tx1, ty0, ty1 = task["tile"]
    out_w, out_h = task["out_size"]
    output = np.memmap(task["output"], dtype=np.uint8, mode="w+", shape=(n, out_h, out_w, 3))
    region_size = (y1 - y0, x1 - x0)

    def inputs():
        for index in range(n):
            check()
            pixels = torch.from_numpy(np.array(frames[index, y0:y1, x0:x1]))  # writable copy
            pixels = pixels.to(device, non_blocking=True).permute(2, 0, 1)
            if (in_h, in_w) != region_size:
                # area filter = exact box average for downscaling by any factor
                pixels = F.interpolate(pixels[None].float(), size=(in_h, in_w), mode="area")[0]
                pixels = pixels.round_().clamp_(0, 255).to(torch.uint8)
            yield pixels[:, ty0:ty1, tx0:tx1].contiguous()

    def to_output(prediction):
        x = prediction.float().clamp(-1, 1)
        if x.shape[-2:] != (out_h, out_w):
            downscaling = x.shape[-1] > out_w
            x = F.interpolate(x, size=(out_h, out_w), mode="bicubic", align_corners=False, antialias=downscaling)
        x = x[0].add(1).mul(127.5).round_().clamp_(0, 255).to(torch.uint8)
        return x.permute(1, 2, 0).contiguous().cpu().numpy()

    with torch.inference_mode():
        for index, pixels in enumerate(
            engine.restore(inputs(), task["seed"], engine.geometry.scale, n, check, postprocess=to_output)
        ):
            output[index] = pixels
            if progress is not None:
                progress((index + 1) / n)
    output.flush()
    del output


class FakeEngine:
    """Bicubic stand-in with the engine's interface; lets the whole app run without a GPU."""

    def __init__(self, bundle_name):
        from . import bundles
        from .model.geometry import RelayVSRGeometry

        self.geometry = RelayVSRGeometry(bundles.fake_spec(bundle_name).scale)
        self.delay = float(os.environ.get("VSR_FAKE_DELAY", "0"))

    def restore(self, frames, seed, sr_ratio=2, chunk_len=16, check=None, postprocess=None):
        import torch.nn.functional as F

        oom_pixels = int(os.environ.get("VSR_FAKE_OOM_PIXELS", "0"))
        for frame in frames:
            if check:
                check()
            if oom_pixels and frame.shape[-1] * frame.shape[-2] > oom_pixels:
                import torch

                raise torch.cuda.OutOfMemoryError(
                    f"CUDA out of memory (simulated: {frame.shape[-1]}x{frame.shape[-2]} > {oom_pixels} px)")
            x = frame[None].float().div(127.5).sub(1)
            x = F.interpolate(x, scale_factor=self.geometry.scale, mode="bicubic", align_corners=False)
            if self.delay:
                time.sleep(self.delay)
            yield postprocess(x)

    def free(self):
        pass
