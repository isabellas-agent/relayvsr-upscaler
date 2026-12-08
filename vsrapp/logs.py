"""Logging to the container's stdout for every process (server, GPU workers, bench/convert tasks).

``docker logs relayvsr`` shows everything; each line names the process so GPU-worker output
can be told apart.  Level: ``VSR_LOG_LEVEL`` (DEBUG, INFO, WARNING; default INFO).

The same lines also go to files so the web UI can show, copy and download them:
* ``/data/logs/relayvsr.log`` - every process (rotated to ``.1`` at 50 MB when the server starts)
* ``/data/jobs/<id>/job.log`` - one job, including its GPU workers
* ``/data/logs/tasks/<id>.log`` - one benchmark / conversion task

Also installed here:
* ``faulthandler`` - a segfault/abort in a CUDA kernel still prints a Python stack trace
* hooks for uncaught exceptions in the main thread and in background threads
"""

import faulthandler
import logging
import os
import sys
import time
import threading

FORMAT = "%(asctime)s %(levelname)-7s [%(processName)s] %(name)s: %(message)s"
ROTATE_BYTES = 50 * 1024**2
_configured = False


def log_dir():
    from . import config

    return config.DATA_DIR / "logs"


def main_log_path():
    return log_dir() / "relayvsr.log"


def task_log_path(task_id):
    return log_dir() / "tasks" / f"{task_id}.log"


class _NoAccessLog(logging.Filter):
    def filter(self, record):
        return not record.name.startswith("uvicorn.access")


def add_file(path, level_override=None):
    """Also write this process's log records to ``path`` (append).  Returns the handler or None."""
    try:
        from pathlib import Path

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
    except OSError as error:
        logging.getLogger("vsrapp").warning("cannot write log file %s: %s", path, error)
        return None
    handler.setFormatter(logging.Formatter(FORMAT))
    handler.setLevel(level_override or level())
    handler.addFilter(_NoAccessLog())
    logging.getLogger().addHandler(handler)
    return handler


def remove_file(handler):
    if handler is not None:
        logging.getLogger().removeHandler(handler)
        handler.close()


_main_handler = None
# Where the current server run starts in the main log file: (path, byte offset, unix time).
# The web UI shows only this run by default; older lines (and relayvsr.log.1) on request.
session_start = None


def _attach_main_file(process_name):
    """The all-processes log file; re-attached if the data dir changed (tests)."""
    global _main_handler
    path = main_log_path()
    if _main_handler is not None and getattr(_main_handler, "baseFilename", None) == str(path.absolute()):
        return
    remove_file(_main_handler)
    if process_name == "server":
        global session_start
        _rotate(path)
        try:
            offset = path.stat().st_size
        except OSError:
            offset = 0
        session_start = (path.absolute(), offset, time.time())
    _main_handler = add_file(path)


def _rotate(path):
    try:
        if path.stat().st_size > ROTATE_BYTES:
            path.replace(path.with_name(path.name + ".1"))
    except OSError:
        pass


def level():
    name = os.environ.get("VSR_LOG_LEVEL", "INFO").upper()
    return getattr(logging, name, logging.INFO)


def setup(process_name=None):
    """Idempotent per process.  Spawned workers call this first thing."""
    global _configured
    if process_name:
        import multiprocessing

        multiprocessing.current_process().name = process_name
    _attach_main_file(process_name)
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
