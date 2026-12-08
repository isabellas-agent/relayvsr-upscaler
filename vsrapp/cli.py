"""Command line entry points.

  python -m vsrapp.cli serve [--host 0.0.0.0 --port 8000]
  python -m vsrapp.cli upscale INPUT --gpus 0 1 [--mode sbs] [--preset quest3_8k] [...]
  python -m vsrapp.cli bench --gpu 0 [--model RelayVSR_X4]      # speed + VRAM calibration
  python -m vsrapp.cli convert RelayVSR_X4 [--device cpu|<gpu index>]   # -> RelayVSR_X4_INT8
  python -m vsrapp.cli download RelayVSR_X4
  python -m vsrapp.cli gpus
"""

import argparse
import json
import logging
import sys
import threading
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
    up.add_argument("--output-height", type=int, default=0,
                    help="final height in px; sets the input downscale (and width) automatically")
    up.add_argument("--encoder", default="auto")
    up.add_argument("--chunk-len", type=int, default=0)
    up.add_argument("--chunk-overlap", type=int, default=4)
    up.add_argument("--grid", type=int, nargs=2, metavar=("COLS", "ROWS"), default=(0, 0))
    up.add_argument("--set", action="append", default=[], metavar="KEY=JSON", help="any other job setting")

    bench = sub.add_parser("bench", help="measure peak VRAM per tile size and store a calibration")
    bench.add_argument("--gpu", type=int, required=True)
    bench.add_argument("--model", default="RelayVSR_X4")
    bench.add_argument("--offload", default="auto", choices=["auto", "on", "off"])
    bench.add_argument("--sizes", type=int, nargs="+", default=[256, 384, 512, 640, 768])
    bench.add_argument("--frames", type=int, default=6)
    bench.add_argument("--no-save", action="store_true", help="measure only, keep the current calibration")

    conv = sub.add_parser("convert", help="convert a BF16 bundle to INT8 conv-rotation weights")
    conv.add_argument("model")
    conv.add_argument("--device", default="cpu", help="cpu or a GPU index")

    dl = sub.add_parser("download")
    dl.add_argument("model")

    sub.add_parser("gpus")

    args = parser.parse_args(argv)
    from . import logs

    logs.setup(args.command)

    if args.command == "serve":
        import uvicorn

        uvicorn.run("vsrapp.server:app", host=args.host, port=args.port,
                    log_level=logging.getLevelName(logs.level()).lower())
    elif args.command == "upscale":
        return _upscale(args)
    elif args.command == "bench":
        return _bench(args)
    elif args.command == "convert":
        return _convert(args)
    elif args.command == "download":
        from . import bundles

        bundles.download(args.model)
    elif args.command == "gpus":
        from . import gpus

        print(json.dumps([gpu.to_dict() for gpu in gpus.list_gpus()], indent=2))
    return 0


def _upscale(args):
    from . import config, settings, video_io
    from .pipeline import Pipeline

    config.ensure_dirs()
    raw = {
        "input": args.input, "gpus": args.gpus, "mode": args.mode, "model": args.model, "preset": args.preset,
        "input_downscale": args.input_downscale, "output_height": args.output_height, "encoder": args.encoder, "chunk_len": args.chunk_len,
        "chunk_overlap": args.chunk_overlap, "grid_cols": args.grid[0], "grid_rows": args.grid[1],
    }
    if args.output_width is not None:
        raw["output_width"] = args.output_width
    for item in args.set:
        key, value = item.split("=", 1)
        raw[key] = json.loads(value)
    job_settings = settings.normalize(raw)
    settings.check_input(job_settings, video_io.probe(job_settings["input"]))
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
    from . import bench

    def emit(message):
        if message["type"] == "result":
            print(json.dumps({k: v for k, v in message.items() if k != "type"}, indent=2))

    result = bench.run({"gpu": args.gpu, "model": args.model, "offload": args.offload, "sizes": args.sizes,
                        "frames": args.frames, "save": not args.no_save}, emit)
    return 0 if result.get("points", 0) >= 2 else 1


def _convert(args):
    from . import config
    from .tasks import _convert as convert_task

    config.ensure_dirs()

    def emit(message):
        if message["type"] == "progress":
            print(f"\r{message['text']}   ", end="", file=sys.stderr, flush=True)
        elif message["type"] == "result":
            print(file=sys.stderr)
            print(json.dumps({k: v for k, v in message.items() if k != "type"}, indent=2))

    convert_task({"model": args.model, "device": args.device}, emit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
