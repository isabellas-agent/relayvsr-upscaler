"""Persistent job queue (SQLite) and the single background runner.

One job runs at a time.  While a job is paused the queue is held, so pausing really frees the
GPUs.  Jobs that were running when the container stopped come back as ``paused`` and can be
resumed from their last finished segment.
"""

import json
import logging
import shutil
import sqlite3
import threading
import time
import traceback
import uuid
from pathlib import Path

from . import config, settings as job_settings
from .pipeline import Pipeline

log = logging.getLogger(__name__)

ACTIVE = ("running", "pausing", "aborting")
STATUSES = ("queued", "running", "pausing", "paused", "aborting", "aborted", "failed", "done")


class JobStore:
    def __init__(self, path=None):
        self.path = Path(path or config.DB_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, created REAL, updated REAL, position REAL,
                status TEXT, settings TEXT, state TEXT, progress TEXT, error TEXT)"""
        )
        self._db.commit()

    def _row(self, row):
        if row is None:
            return None
        return {
            "id": row["id"],
            "created": row["created"],
            "updated": row["updated"],
            "position": row["position"],
            "status": row["status"],
            "settings": json.loads(row["settings"]),
            "state": json.loads(row["state"] or "{}"),
            "progress": json.loads(row["progress"] or "{}"),
            "error": row["error"],
        }

    def create(self, settings):
        job_id = uuid.uuid4().hex
        now = time.time()
        with self._lock:
            self._db.execute(
                "INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?)",
                (job_id, now, now, now, "queued", json.dumps(settings), "{}", "{}", None),
            )
            self._db.commit()
        return self.get(job_id)

    def get(self, job_id):
        with self._lock:
            return self._row(self._db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def list(self):
        with self._lock:
            rows = self._db.execute("SELECT * FROM jobs ORDER BY position").fetchall()
        return [self._row(row) for row in rows]

    def update(self, job_id, **fields):
        fields["updated"] = time.time()
        columns, values = [], []
        for key, value in fields.items():
            if key in ("settings", "state", "progress"):
                value = json.dumps(value)
            columns.append(f"{key}=?")
            values.append(value)
        with self._lock:
            self._db.execute(f"UPDATE jobs SET {', '.join(columns)} WHERE id=?", (*values, job_id))
            self._db.commit()

    def delete(self, job_id):
        with self._lock:
            self._db.execute("DELETE FROM jobs WHERE id=?", (job_id,))
            self._db.commit()

    def next_queued(self):
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM jobs WHERE status='queued' ORDER BY position LIMIT 1"
            ).fetchone()
        return self._row(row)

    def any_with_status(self, *statuses):
        marks = ",".join("?" * len(statuses))
        with self._lock:
            row = self._db.execute(f"SELECT id FROM jobs WHERE status IN ({marks}) LIMIT 1", statuses).fetchone()
        return row is not None

    def recover(self):
        """Called at start-up: interrupted jobs become paused (resumable)."""
        with self._lock:
            self._db.execute("UPDATE jobs SET status='paused' WHERE status IN ('running','pausing')")
            self._db.execute("UPDATE jobs SET status='aborted' WHERE status='aborting'")
            self._db.commit()


class JobRunner:
    def __init__(self, store):
        self.store = store
        self.current = None  # job id
        self._pause = threading.Event()
        self._abort = threading.Event()
        self._wake = threading.Event()
        self._stop = False
        self._live_progress = {}
        # held while a job runs and while a GPU maintenance task (benchmark) runs
        self.gpu_lock = threading.Lock()
        self.waiting_for_task = False
        self._thread = threading.Thread(target=self._loop, name="job-runner", daemon=True)

    def start(self):
        self.store.recover()
        self._thread.start()

    def stop(self):
        self._stop = True
        self._wake.set()

    # ------------------------------------------------------------- control
    def enqueue(self, raw_settings):
        settings = job_settings.normalize(raw_settings)
        job = self.store.create(settings)
        log.info("job %s queued: %s, mode %s, model %s, GPUs %s", job["id"], settings["input"], settings["mode"],
                 settings["model"], settings["gpus"])
        self._wake.set()
        return job

    def pause(self, job_id):
        job = self._require(job_id)
        if job_id == self.current and job["status"] == "running":
            log.info("job %s: pause requested", job_id)
            self.store.update(job_id, status="pausing")
            self._pause.set()
        else:
            raise ValueError(f"cannot pause a {job['status']} job")

    def resume(self, job_id):
        job = self._require(job_id)
        if job["status"] not in ("paused", "failed"):
            raise ValueError(f"cannot resume a {job['status']} job")
        # resumed jobs go to the front of the queue
        first = min([j["position"] for j in self.store.list()] or [time.time()])
        self.store.update(job_id, status="queued", position=first - 1, error=None)
        log.info("job %s: %s -> queued (front)", job_id, job["status"])
        self._wake.set()

    def abort(self, job_id):
        job = self._require(job_id)
        log.info("job %s: abort requested (%s)", job_id, job["status"])
        if job_id == self.current and job["status"] in ACTIVE:
            self.store.update(job_id, status="aborting")
            self._abort.set()
        elif job["status"] in ("queued", "paused", "failed"):
            self.store.update(job_id, status="aborted")
            _cleanup_job_files(job_id)
        else:
            raise ValueError(f"cannot abort a {job['status']} job")

    def delete(self, job_id):
        job = self._require(job_id)
        if job_id == self.current:
            raise ValueError("abort the running job before deleting it")
        if job["status"] in ("queued",):
            raise ValueError("abort the queued job before deleting it")
        _cleanup_job_files(job_id)
        self.store.delete(job_id)
        log.info("job %s removed", job_id)

    def move(self, job_id, direction):
        jobs = [j for j in self.store.list() if j["status"] == "queued"]
        ids = [j["id"] for j in jobs]
        if job_id not in ids:
            raise ValueError("only queued jobs can be reordered")
        i = ids.index(job_id)
        j = i - 1 if direction == "up" else i + 1
        if 0 <= j < len(jobs):
            a, b = jobs[i], jobs[j]
            self.store.update(a["id"], position=b["position"])
            self.store.update(b["id"], position=a["position"])

    def _require(self, job_id):
        job = self.store.get(job_id)
        if job is None:
            raise KeyError(job_id)
        return job

    def locked_files(self):
        paths = set()
        for job in self.store.list():
            if job["status"] in ("queued", "running", "pausing", "paused", "aborting", "failed"):
                paths.add(str(Path(job["settings"]["input"]).resolve()))
            if job["status"] in ACTIVE:
                out = job["state"].get("output_path")
                if out:
                    paths.add(str(Path(out).resolve()))
        return paths

    # ------------------------------------------------------------- loop
    def _loop(self):
        while not self._stop:
            job = None if self.store.any_with_status("paused", "pausing") else self.store.next_queued()
            if job is None:
                self._wake.wait(2)
                self._wake.clear()
                continue
            if not self.gpu_lock.acquire(timeout=2):
                if not self.waiting_for_task:
                    log.info("job %s waits for the running benchmark to finish", job["id"])
                self.waiting_for_task = True
                continue
            self.waiting_for_task = False
            try:
                self._run(job)
            except Exception:  # never let the runner thread die
                log.exception("job runner error")
            finally:
                self.gpu_lock.release()

    def _run(self, job):
        job_id = job["id"]
        self.current = job_id
        self._pause.clear()
        self._abort.clear()
        self.store.update(job_id, status="running", error=None)
        log_handler = _job_log_handler(job_id)
        logging.getLogger().addHandler(log_handler)

        def report(state, progress):
            self.store.update(job_id, state=state, progress=progress)

        started = time.time()
        log.info("job %s started (input %s, mode %s, model %s, GPUs %s)", job_id, job["settings"]["input"],
                 job["settings"]["mode"], job["settings"]["model"], job["settings"]["gpus"])
        try:
            pipeline = Pipeline(job_id, job["settings"], job["state"], report, self._pause, self._abort)
            outcome = pipeline.run()
            status = {"done": "done", "paused": "paused", "aborted": "aborted"}[outcome]
            log.info("job %s %s after %.0f s (%s frames written)", job_id, status, time.time() - started,
                     pipeline.state.get("frames_written"))
            fields = {"status": status, "state": pipeline.state}
            if status == "done":
                fields["progress"] = {**pipeline.progress, "phase": "done"}
            self.store.update(job_id, **fields)
            if status == "aborted":
                _cleanup_job_files(job_id)
        except Exception as error:
            log.exception("job %s failed after %.0f s", job_id, time.time() - started)
            current = self.store.get(job_id)
            if current and current["status"] == "aborting":
                self.store.update(job_id, status="aborted")
                _cleanup_job_files(job_id)
            else:
                self.store.update(job_id, status="failed", error=f"{error}\n{traceback.format_exc(limit=5)}")
        finally:
            logging.getLogger().removeHandler(log_handler)
            log_handler.close()
            self.current = None


def _job_log_handler(job_id):
    job_dir = config.JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(job_dir / "job.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.setLevel(logging.INFO)
    return handler


def _cleanup_job_files(job_id):
    shutil.rmtree(config.SCRATCH_DIR / job_id, ignore_errors=True)
    shutil.rmtree(config.JOBS_DIR / job_id / "segments", ignore_errors=True)
