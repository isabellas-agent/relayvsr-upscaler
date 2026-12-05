"""Command line entry points.

  python -m vsrapp.cli serve [--host 0.0.0.0 --port 8000]
  python -m vsrapp.cli upscale INPUT --gpus 0 1 [--mode sbs] [--preset quest3_8k] [...]
  python -m vsrapp.cli bench --gpu 0 [--model RelayVSR_X4]      # VRAM calibration
  python -m vsrapp.cli download RelayVSR_X4
  python -m vsrapp.cli gpus
"""

import argparse
import json
import logging
import sys
import threading
import time
import uuid


def main(argv=None):
    parser = argparse.ArgumentParser(prog="vsrapp")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)

    up = sub.add_parser("upscale", help="run one job in the foreground")
    up.add_argument("input")
    up.add_argument("--gpus", type=int, nargs="+", required=True)
    up.add_argument("--mode", default="2d", choices=["2d", "sbs", "ar_roi"])
    up.add_argument("--model", default="RelayVSR_X4")
    up.add_argument("--preset", default="quest3_8k")
    up.add_argument("--output-width", type=int)
    up.add_argument("--input-downscale", type=float, default=1.0)
    up.add_argument("--encoder", default="auto")
    up.add_argument("--chunk-len", type=int, default=0)
    up.add_argument("--chunk-overlap", type=int, default=4)
    up.add_argument("--grid", type=int, nargs=2, metavar=("COLS", "ROWS"), default=(0, 0))
    up.add_argument("--set", action="append", default=[], metavar="KEY=JSON", help="any other job setting")

    bench = sub.add_parser("bench", help="measure peak VRAM per tile size and store a calibration")
    bench.add_argument("--gpu", type=int, required=True)
    bench.add_argument("--model", default="RelayVSR_X4")
    bench.add_argument("--offload", default="auto", choices=["auto", "on", "off"])
    bench.add_argument("--sizes", type=int, nargs="+", default=[256, 384, 512, 640])
    bench.add_argument("--frames", type=int, default=6)

    dl = sub.add_parser("download")
    dl.add_argument("model")

    sub.add_parser("gpus")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.command == "serve":
        import uvicorn

        uvicorn.run("vsrapp.server:app", host=args.host, port=args.port, log_level="info")
    elif args.command == "upscale":
        return _upscale(args)
    elif args.command == "bench":
        return _bench(args)
    elif args.command == "download":
        from . import bundles

        bundles.download(args.model)
    elif args.command == "gpus":
        from . import gpus

        print(json.dumps([gpu.to_dict() for gpu in gpus.list_gpus()], indent=2))
    return 0


def _upscale(args):
    from . import config, settings
    from .pipeline import Pipeline

    config.ensure_dirs()
    raw = {
        "input": args.input, "gpus": args.gpus, "mode": args.mode, "model": args.model, "preset": args.preset,
        "input_downscale": args.input_downscale, "encoder": args.encoder, "chunk_len": args.chunk_len,
        "chunk_overlap": args.chunk_overlap, "grid_cols": args.grid[0], "grid_rows": args.grid[1],
    }
    if args.output_width is not None:
        raw["output_width"] = args.output_width
    for item in args.set:
        key, value = item.split("=", 1)
        raw[key] = json.loads(value)
    job_settings = settings.normalize(raw)
    state = {}

    def report(state, progress):
        written, total = progress.get("frames_written", 0), progress.get("frames_total", 0)
        print(f"\r{progress.get('phase', '')}: {written}/{total} frames, {progress.get('fps', 0)} fps   ",
              end="", file=sys.stderr, flush=True)

    job_id = uuid.uuid4().hex
    pipeline = Pipeline(job_id, job_settings, state, report, threading.Event(), threading.Event())
    outcome = pipeline.run()
    print(file=sys.stderr)
    print(json.dumps({"outcome": outcome, "output": state.get("output_path"), "resolved": state.get("resolved")},
                     indent=2, default=str))
    return 0 if outcome == "done" else 1


def _bench(args):
    """Run the real engine on random tiles of increasing size and fit bytes/pixel + fixed."""
    import os

    from . import bundles, gpus, vram

    gpu = gpus.by_index([args.gpu])[0]
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu.uuid
    import torch

    from .model.runtime import RelayVSREngine

    info = bundles.ensure(args.model)
    offload = vram.offload_for(gpu.memory_total_mb, args.offload)
    device = torch.device("cuda:0")
    engine = RelayVSREngine(info, dtype="bf16", offload=offload, device=device)
    with torch.inference_mode():
        engine.load()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated(device)
    points = []
    for size in args.sizes:
        torch.cuda.reset_peak_memory_stats(device)
        frames = [torch.randint(0, 255, (3, size, size), dtype=torch.uint8) for _ in range(args.frames)]
        started = time.perf_counter()
        try:
            with torch.inference_mode():
                for _ in engine.restore(frames, 0, info.scale, len(frames), postprocess=lambda p: None):
                    pass
        except torch.cuda.OutOfMemoryError:
            print(f"{size}x{size}: out of memory")
            break
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated(device) - base
        seconds = time.perf_counter() - started
        points.append((size * size, peak))
        print(f"{size}x{size}: peak {peak / 1024**3:.2f} GiB above weights, {args.frames / seconds:.2f} fps")
        torch.cuda.empty_cache()
    if len(points) >= 2:
        (p0, b0), (p1, b1) = points[0], points[-1]
        per_pixel = (b1 - b0) / (p1 - p0)
        fixed = max(0.0, b0 - per_pixel * p0) + 0.5 * 1024**3  # + CUDA context / fragmentation
        vram.save_calibration(args.model, per_pixel * 1.1, fixed)
        print(json.dumps({"bytes_per_pixel": per_pixel * 1.1, "fixed_bytes": fixed}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
