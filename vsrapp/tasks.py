"""Maintenance tasks started from the web UI: GPU benchmark/calibration and INT8 conversion.

One task at a time, each in its own spawned process (CUDA context and memory are gone when it
ends).  Tasks that use a GPU take the job runner's GPU lock, so they never share a card with a
running job: starting one while a job runs is refused, and the queue waits while one runs.
"""

import logging
import multiprocessing as mp
import queue
import threading
import time
import traceback
import uuid

from . import logs

log = logging.getLogger(__name__)
MAX_LINES = 300
HISTORY = 20


def _entry(kind, params, out, log_path=None):
    logs.setup(f"{kind}-task")
    if log_path:
        logs.add_file(log_path)
    try:
        if kind == "bench":
            from . import bench

            bench.run(params, out.put)
        elif kind == "convert":
            _convert(params, out.put)
        else:
            raise ValueError(f"unknown task {kind}")
    except BaseException as error:
        logging.getLogger("vsrapp.tasks").exception("%s task failed", kind)
        out.put({"type": "error", "error": f"{type(error).__name__}: {error}",
                 "traceback": traceback.format_exc(limit=8)})


def _convert(params, emit):
    import os

    from . import bundles, config, convert, gpus

    src = params["model"]
    device = params.get("device", "cpu")
    if device != "cpu" and not config.FAKE_ENGINE:
        gpu = gpus.by_index([int(device)])[0]
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu.uuid
        device = "cuda"
    elif device != "cpu":
        device = "cpu"

    def progress(done, total, text):
        emit({"type": "progress", "done": done, "total": total, "text": text})

    bundles.ensure(src)
    result = convert.convert(bundles.bundle_dir(src), bundles.bundle_dir(convert.int8_name(src)), device, progress)
    emit({"type": "result", **result})


class TaskManager:
    def __init__(self, gpu_lock):
        self.gpu_lock = gpu_lock
        self.current = None
        self.history = []
        self._proc = None
        self._lock = threading.Lock()

    def get(self, task_id):
        with self._lock:
            for task in ([self.current] if self.current else []) + self.history:
                if task["id"] == task_id:
                    return task
        raise KeyError(task_id)

    def snapshot(self):
        with self._lock:
            tasks = ([self.current] if self.current else []) + self.history
            return [dict(task, lines=list(task["lines"])) for task in tasks]

    def start(self, kind, params):
        if kind not in ("bench", "convert"):
            raise ValueError(f"unknown task {kind}")
        uses_gpu = kind == "bench" or str(params.get("device", "cpu")) != "cpu"
        with self._lock:
            if self.current is not None:
                raise ValueError(f"a {self.current['kind']} task is already running")
            if uses_gpu and not self.gpu_lock.acquire(blocking=False):
                raise ValueError("a job is using the GPUs - pause it or wait until it finishes")
            task = {
                "id": uuid.uuid4().hex[:12], "kind": kind, "params": params, "status": "running",
                "started": time.time(), "finished": None, "lines": [], "points": [], "info": {},
                "progress": None, "result": None, "error": None, "uses_gpu": uses_gpu,
            }
            self.current = task
        log.info("starting %s task %s: %s", kind, task["id"], params)
        ctx = mp.get_context("spawn")
        out = ctx.Queue()
        task["log_path"] = str(logs.task_log_path(task["id"]))
        proc = ctx.Process(target=_entry, args=(kind, params, out, task["log_path"]), name=f"{kind}-task",
                           daemon=True)
        try:
            proc.start()
        except BaseException:
            self._finish(task, "failed", "could not start the task process")
            raise
        self._proc = proc
        threading.Thread(target=self._watch, args=(task, proc, out), name=f"{kind}-watch", daemon=True).start()
        return task

    def cancel(self):
        proc = self._proc
        if self.current is None or proc is None:
            raise ValueError("no task is running")
        log.warning("cancelling %s task %s", self.current["kind"], self.current["id"])
        self.current["cancel"] = True
        proc.terminate()

    def _watch(self, task, proc, out):
        status, error = None, None
        try:
            while True:
                try:
                    message = out.get(timeout=0.5)
                except queue.Empty:
                    if not proc.is_alive():
                        break
                    continue
                self._handle(task, message)
                if message["type"] == "result":
                    status = "done"
                elif message["type"] == "error":
                    status, error = "failed", message["error"] + "\n" + message.get("traceback", "")
            proc.join(10)
            code = proc.exitcode
            if task.get("cancel"):
                status, error = "cancelled", None
            elif status is None:
                status = "failed"
                error = f"task process exited with code {code}" + _exit_hint(code)
            elif code not in (0, None) and status == "done":
                log.warning("%s task exited with code %s after its result", task["kind"], code)
        except Exception as exc:  # keep the manager usable
            log.exception("task watcher failed")
            status, error = "failed", str(exc)
        self._finish(task, status, error)

    def _handle(self, task, message):
        kind = message["type"]
        with self._lock:
            if kind == "point":
                task["points"].append(message)
                auto = " (added automatically)" if message.get("auto") else ""
                if message.get("oom"):
                    self._line(task, f"{message['size']}x{message['size']}: out of VRAM{auto}")
                else:
                    self._line(task, f"{message['size']}x{message['size']}: peak {message['peak_bytes'] / 2**30:.2f} GiB, "
                                     f"{message['fps']:.2f} fps" + ("" if message.get("finite", True) else " NON-FINITE OUTPUT")
                                     + auto)
            elif kind == "progress":
                task["progress"] = message
                self._line(task, message["text"], replace_last=True)
            elif kind in ("info", "loaded"):
                task["info"].update({k: v for k, v in message.items() if k != "type"})
                if kind == "loaded":
                    self._line(task, f"model loaded in {message['seconds']} s, "
                                     f"weights {message['weights_bytes'] / 2**30:.2f} GiB in VRAM")
            elif kind == "result":
                task["result"] = {k: v for k, v in message.items() if k != "type"}
                if message.get("smallest_oom"):
                    self._line(task, f"largest size that runs: {message.get('largest_ok')}², "
                                     f"out of VRAM from {message['smallest_oom']}²")
            elif kind == "error":
                self._line(task, "ERROR " + message["error"])

    @staticmethod
    def _line(task, text, replace_last=False):
        line = time.strftime("%H:%M:%S ") + text
        if replace_last and task["lines"] and task["lines"][-1][9:].startswith("read "):
            task["lines"][-1] = line
        else:
            task["lines"].append(line)
        del task["lines"][:-MAX_LINES]

    def _finish(self, task, status, error):
        with self._lock:
            task["status"] = status
            task["error"] = error
            task["finished"] = time.time()
            self.history.insert(0, task)
            del self.history[HISTORY:]
            self.current = None
            self._proc = None
        if task["uses_gpu"]:
            try:
                self.gpu_lock.release()
            except RuntimeError:
                pass
        level = logging.INFO if status == "done" else logging.WARNING if status == "cancelled" else logging.ERROR
        log.log(level, "%s task %s %s%s", task["kind"], task["id"], status, f": {error}" if error else "")


def _exit_hint(code):
    if code == -9:
        return " (killed - host out of memory?)"
    if code == -11:
        return " (segmentation fault - see the container log for the stack trace)"
    if code == -6:
        return " (aborted - see the container log)"
    return ""
