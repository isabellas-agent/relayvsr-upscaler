"""Logging to the container's stdout for every process (server, GPU workers, bench/convert tasks).

``docker logs relayvsr`` shows everything; each line names the process so GPU-worker output
can be told apart.  Level: ``VSR_LOG_LEVEL`` (DEBUG, INFO, WARNING; default INFO).

Also installed here:
* ``faulthandler`` - a segfault/abort in a CUDA kernel still prints a Python stack trace
* hooks for uncaught exceptions in the main thread and in background threads
"""

import faulthandler
import logging
import os
import sys
import threading

FORMAT = "%(asctime)s %(levelname)-7s [%(processName)s] %(name)s: %(message)s"
_configured = False


def level():
    name = os.environ.get("VSR_LOG_LEVEL", "INFO").upper()
    return getattr(logging, name, logging.INFO)


def setup(process_name=None):
    """Idempotent per process.  Spawned workers call this first thing."""
    global _configured
    if process_name:
        import multiprocessing

        multiprocessing.current_process().name = process_name
    if _configured:
        return
    _configured = True
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(FORMAT))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(level())
    # third-party chatter
    for noisy in ("httpx", "httpcore", "urllib3", "filelock", "huggingface_hub.file_download", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # unbuffered so lines appear in `docker logs` immediately, even right before a crash
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass
    if not faulthandler.is_enabled():
        faulthandler.enable(file=sys.stderr, all_threads=True)

    def excepthook(kind, value, tb):
        logging.getLogger("vsrapp").critical("uncaught exception", exc_info=(kind, value, tb))

    def thread_excepthook(args):
        if args.exc_type is SystemExit:
            return
        logging.getLogger("vsrapp").error(
            "uncaught exception in thread %s", getattr(args.thread, "name", "?"),
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = excepthook
    threading.excepthook = thread_excepthook


def cuda_summary(torch, device):
    """One line describing the CUDA device and memory, for load/OOM logs."""
    try:
        props = torch.cuda.get_device_properties(device)
        free, total = torch.cuda.mem_get_info(device)
        return (
            f"{props.name} sm{props.major}{props.minor}, {total / 2**30:.1f} GiB total, "
            f"{free / 2**30:.1f} GiB free, allocated {torch.cuda.memory_allocated(device) / 2**30:.2f} GiB, "
            f"reserved {torch.cuda.memory_reserved(device) / 2**30:.2f} GiB, "
            f"peak {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB"
        )
    except Exception as error:  # never let logging fail the caller
        return f"(cuda info unavailable: {error})"
