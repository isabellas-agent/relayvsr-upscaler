"""Live GPU / host resource usage for the web UI's GPUs page.

A sampler thread runs ``nvidia-smi`` every ``INTERVAL`` seconds while someone is looking
(it stops ``IDLE_STOP`` seconds after the last request) and keeps ``KEEP`` samples of history,
so opening the page shows the last minutes right away.
"""

import collections
import logging
import math
import os
import random
import shutil
import subprocess
import threading
import time

from . import config

log = logging.getLogger(__name__)

INTERVAL = 2.0
KEEP = 300  # 10 min at 2 s
IDLE_STOP = 60.0

# index, uuid, name first; the rest are optional numbers ("[N/A]" on cards without sensors)
BASE_FIELDS = ["index", "uuid", "name", "utilization.gpu", "utilization.memory", "memory.used", "memory.total",
               "temperature.gpu", "power.draw", "power.limit", "clocks.sm", "clocks.max.sm", "fan.speed", "pstate",
               "pcie.link.gen.current", "pcie.link.width.current"]
EXTRA_FIELDS = ["utilization.encoder", "utilization.decoder"]  # newer drivers only
MIN_FIELDS = ["index", "uuid", "name", "utilization.gpu", "memory.used", "memory.total"]


def _number(value):
    value = value.strip()
    try:
        number = float(value)
    except ValueError:
        return None
    return int(number) if number.is_integer() else round(number, 1)


class Monitor:
    def __init__(self):
        self._lock = threading.Lock()
        self._thread = None
        self._last_request = 0.0
        self._history = collections.deque(maxlen=KEEP)
        self._fields = BASE_FIELDS + EXTRA_FIELDS
        self._cpu_prev = None
        self._error = None

    # ------------------------------------------------------------------ public
    def snapshot(self, since=0.0):
        """Current sample plus history newer than ``since`` (unix time)."""
        with self._lock:
            self._last_request = time.time()
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, daemon=True, name="gpu-monitor")
                self._thread.start()
        if not since:
            # first request after a pause: wait for the sampler's first sample (nvidia-smi can be slow
            # while GPUs are busy) instead of running a second nvidia-smi in the request
            deadline = time.time() + 12
            while not self._history and time.time() < deadline:
                time.sleep(0.1)
        with self._lock:
            history = [sample for sample in self._history if sample["t"] > since]
            error = self._error
        if not history and not since and error is None:
            error = "no sample yet: nvidia-smi did not answer within 12 s"
        return {"interval": INTERVAL, "keep": KEEP, "error": error, "samples": history}

    # ------------------------------------------------------------------ sampling
    def _run(self):
        while time.time() - self._last_request < IDLE_STOP:
            started = time.time()
            try:
                sample = self._sample()
            except Exception as error:  # never let the sampler die silently
                log.warning("GPU monitor sample failed: %s", error)
                sample = None
            with self._lock:
                if sample is not None:
                    self._history.append(sample)
            time.sleep(max(0.2, INTERVAL - (time.time() - started)))

    def _sample(self):
        return {"t": round(time.time(), 2), "gpus": self._gpus(), "apps": self._apps(), "host": self._host()}

    def _query(self, args):
        started = time.time()
        out = subprocess.run(["nvidia-smi", *args], check=True, capture_output=True, text=True, timeout=10).stdout
        if time.time() - started > 3:
            log.info("GPU monitor: nvidia-smi %s took %.1f s", args[0], time.time() - started)
        return out

    def _gpus(self):
        if config.FAKE_ENGINE and shutil.which("nvidia-smi") is None:
            return _fake_gpus()
        try:
            out = self._query([f"--query-gpu={','.join(self._fields)}", "--format=csv,noheader,nounits"])
        except subprocess.CalledProcessError as error:
            supported = self._supported_fields()
            if supported == self._fields:
                self._error = f"nvidia-smi failed: {(error.stderr or error.stdout or str(error)).strip()[:300]}"
                return []
            dropped = [field for field in self._fields if field not in supported]
            log.info("GPU monitor: this nvidia-smi does not support %s; using %s", dropped, supported)
            self._fields = supported
            return self._gpus()
        except (OSError, subprocess.SubprocessError) as error:
            self._error = f"nvidia-smi failed: {error}"
            return []
        self._error = None
        gpus = []
        for line in out.strip().splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < len(self._fields):
                continue
            row = dict(zip(self._fields, parts))
            gpu = {"index": int(row["index"]), "uuid": row["uuid"], "name": row["name"],
                   "pstate": row.get("pstate", "")}
            for key in self._fields[3:]:
                if key != "pstate":
                    gpu[key] = _number(row[key])
            gpus.append(gpu)
        return gpus

    def _supported_fields(self):
        """The wanted fields this driver's nvidia-smi knows (names differ between driver versions)."""
        try:
            known = self._query(["--help-query-gpu"])
        except (OSError, subprocess.SubprocessError):
            known = ""
        fields = [field for field in BASE_FIELDS + EXTRA_FIELDS if f'"{field}"' in known]
        if not all(field in fields for field in ("index", "uuid", "name", "memory.used", "memory.total")):
            fields = MIN_FIELDS
        if fields == self._fields and self._fields != MIN_FIELDS:
            fields = MIN_FIELDS  # help lists them but the query still fails: fall back to the basics
        return fields

    def _apps(self):
        """Processes using GPU memory (the GPU workers, NVENC, other containers sharing the GPU)."""
        if config.FAKE_ENGINE and shutil.which("nvidia-smi") is None:
            return []
        try:
            out = self._query(["--query-compute-apps=gpu_uuid,pid,used_memory,process_name",
                               "--format=csv,noheader,nounits"])
        except (OSError, subprocess.SubprocessError):
            return []
        apps = []
        for line in out.strip().splitlines():
            parts = [part.strip() for part in line.split(",", 3)]
            if len(parts) == 4:
                apps.append({"gpu_uuid": parts[0], "pid": _number(parts[1]), "memory_mb": _number(parts[2]),
                             "name": os.path.basename(parts[3])})
        return apps

    def _host(self):
        host = {}
        try:
            with open("/proc/stat") as handle:
                values = [int(v) for v in handle.readline().split()[1:]]
            idle, total = values[3] + values[4], sum(values)
            if self._cpu_prev and total > self._cpu_prev[1]:
                host["cpu_pct"] = round(100 * (1 - (idle - self._cpu_prev[0]) / (total - self._cpu_prev[1])), 1)
            self._cpu_prev = (idle, total)
            meminfo = {}
            with open("/proc/meminfo") as handle:
                for line in handle:
                    key, value = line.split(":", 1)
                    meminfo[key] = int(value.split()[0]) * 1024
            host["ram_total"] = meminfo.get("MemTotal")
            host["ram_used"] = meminfo.get("MemTotal", 0) - meminfo.get("MemAvailable", 0)
            host["cpus"] = os.cpu_count()
        except (OSError, ValueError, IndexError):
            pass
        try:
            usage = shutil.disk_usage(config.SCRATCH_DIR if config.SCRATCH_DIR.exists() else "/")
            host["scratch_total"], host["scratch_used"] = usage.total, usage.used
        except OSError:
            pass
        return host


def _fake_gpus():
    """Plausible moving numbers so the page can be tried without a GPU (VSR_FAKE_ENGINE=1)."""
    from .gpus import _FAKE

    now = time.time()
    gpus = []
    for gpu in _FAKE:
        wave = 0.5 + 0.5 * math.sin(now / 20 + gpu.index)
        util = int(min(100, max(0, 60 * wave + random.uniform(0, 35))))
        gpus.append({
            "index": gpu.index, "uuid": gpu.uuid, "name": gpu.name, "pstate": "P0",
            "utilization.gpu": util, "utilization.memory": util // 2,
            "memory.used": int(gpu.memory_total_mb * (0.15 + 0.6 * wave)), "memory.total": gpu.memory_total_mb,
            "temperature.gpu": 40 + util // 3, "power.draw": round(60 + 2.2 * util, 1), "power.limit": 280,
            "clocks.sm": 1100 + 4 * util, "clocks.max.sm": 1620, "fan.speed": None,
            "pcie.link.gen.current": 1, "pcie.link.width.current": 4,
            "utilization.encoder": 0, "utilization.decoder": 0,
        })
    return gpus


monitor = Monitor()
