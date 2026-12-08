"""FastAPI app: REST API, WebSocket live state, resumable uploads, file manager, static UI.

No authentication by design - run it behind the reverse proxy that handles auth.
"""

import asyncio
import hashlib
import json
import logging
import re
import shutil
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import bundles, config, gpus, logs, roi, settings as job_settings, video_io, vram
from .monitor import monitor
from .jobs import JobRunner, JobStore
from .tasks import TaskManager

log = logging.getLogger(__name__)
WEB_DIR = Path(__file__).parent / "web"
PARTIAL_DIR_NAME = ".partial"

store: JobStore | None = None
runner: JobRunner | None = None
tasks: TaskManager | None = None


@asynccontextmanager
async def lifespan(_app):
    global store, runner, tasks
    logs.setup("server")
    config.ensure_dirs()
    (config.UPLOAD_DIR / PARTIAL_DIR_NAME).mkdir(parents=True, exist_ok=True)
    _log_startup()
    store = JobStore()
    runner = JobRunner(store)
    tasks = TaskManager(runner.gpu_lock)
    runner.start()
    yield
    log.info("shutting down")
    runner.stop()


def _log_startup():
    from . import __version__

    log.info("relayvsr-upscaler %s starting; data %s, models %s, scratch %s, log level %s%s", __version__,
             config.DATA_DIR, config.MODELS_DIR, config.SCRATCH_DIR, logging.getLevelName(logs.level()),
             " [FAKE ENGINE]" if config.FAKE_ENGINE else "")
    log.info("RAM budget %.0f GB, VRAM margin %.1f GB, segment %d frames", config.RAM_BUDGET_GB,
             config.VRAM_MARGIN_GB, config.SEGMENT_FRAMES)
    try:
        for gpu in gpus.list_gpus():
            log.info("GPU %d: %s, %d MiB, NVENC %s, %s", gpu.index, gpu.name, gpu.memory_total_mb,
                     "yes" if gpu.nvenc else "no", gpu.uuid)
    except Exception:
        log.exception("GPU inventory failed")
    for name, info in bundles.discover().items():
        log.info("model %s: %s", name, "installed" if info["installed"] else "not installed")
    for path in (config.SCRATCH_DIR,):
        try:
            usage = shutil.disk_usage(path)
            log.info("%s: %.1f GiB free", path, usage.free / 2**30)
        except OSError:
            pass


app = FastAPI(title="Relay-VSR Upscaler", lifespan=lifespan)


@app.exception_handler(ValueError)
async def _value_error(_request, error):
    return JSONResponse({"detail": str(error)}, status_code=400)


@app.exception_handler(KeyError)
async def _key_error(_request, error):
    return JSONResponse({"detail": f"not found: {error}"}, status_code=404)


@app.exception_handler(Exception)
async def _unexpected(request, error):
    log.error("%s %s failed", request.method, request.url.path, exc_info=error)
    return JSONResponse({"detail": f"internal error: {type(error).__name__}: {error}"}, status_code=500)


# ------------------------------------------------------------------ system
@app.get("/api/system")
def system():
    usage = shutil.disk_usage(config.DATA_DIR)
    return {
        "gpus": [gpu.to_dict() for gpu in gpus.list_gpus()],
        "models": list(bundles.discover().values()),
        "presets": job_settings.presets_public(),
        "defaults": job_settings.DEFAULTS,
        "fake_engine": config.FAKE_ENGINE,
        "disk": {"total": usage.total, "free": usage.free},
    }


@app.get("/api/gpus/usage")
def gpu_usage(since: float = 0.0):
    """Resource usage samples (GPUs, GPU processes, host) newer than ``since``; see monitor.py."""
    from .pipeline import WORKER_PIDS

    data = monitor.snapshot(since)
    data["samples"] = [{**sample, "apps": [{**info, "label": WORKER_PIDS.get(info["pid"], "")} for info in sample["apps"]]}
                       for sample in data["samples"]]
    job = store.get(runner.current) if runner.current else None
    data["job"] = ({"id": job["id"], "input": Path(job["settings"]["input"]).name, "gpus": job["settings"]["gpus"],
                    "status": job["status"]} if job else None)
    return data


@app.post("/api/models/{name}/download")
def download_model(name: str):
    if name not in bundles.CATALOGUE:
        raise HTTPException(404, "unknown model")
    threading.Thread(target=_safe_download, args=(name,), daemon=True).start()
    return {"started": True}


def _safe_download(name):
    try:
        bundles.download(name)
        log.info("download of %s finished", name)
    except Exception:
        log.exception("download of %s failed", name)


@app.post("/api/models/{name}/convert")
async def convert_model(name: str, request: Request):
    body = await _json(request)
    info = bundles.discover().get(name)
    if info is None:
        raise HTTPException(404, "unknown model")
    if info.get("quant") == "int8":
        raise ValueError(f"{name} is already INT8")
    return _public_task(tasks.start("convert", {"model": name, "device": str(body.get("device", "cpu"))}))


# ------------------------------------------------------------------ benchmark / calibration
async def _json(request):
    try:
        return await request.json()
    except ValueError:
        return {}


def _public_task(task):
    return {key: value for key, value in task.items() if key != "cancel"}


@app.get("/api/tasks")
def list_tasks():
    return [_public_task(task) for task in tasks.snapshot()]


@app.post("/api/tasks/cancel")
def cancel_task():
    tasks.cancel()
    return {"cancelled": True}


@app.post("/api/bench")
async def start_bench(request: Request):
    body = await _json(request)
    gpu = int(body["gpu"])
    gpus.by_index([gpu])
    model = body.get("model") or "RelayVSR_X4"
    if model not in bundles.discover():
        raise ValueError(f"unknown model {model}")
    sizes = [int(size) for size in body.get("sizes") or []]
    if any(size < 64 or size > 4096 for size in sizes):
        raise ValueError("tile sizes must be between 64 and 4096 px")
    params = {
        "gpu": gpu, "model": model, "offload": body.get("offload", "auto"), "sizes": sizes,
        "frames": int(body.get("frames", 6)), "save": bool(body.get("save", True)),
    }
    if params["offload"] not in ("auto", "on", "off"):
        raise ValueError("offload must be auto, on or off")
    return _public_task(tasks.start("bench", params))


@app.get("/api/calibration")
def calibration(offload: str = "auto"):
    gpu_list = gpus.list_gpus(probe_nvenc=False)
    result = []
    for name, info in bundles.discover().items():
        if not info["installed"]:
            continue
        try:
            result.append({**vram.report(bundles.spec_for(name), gpu_list, offload), "scale": info["scale"],
                           "quant": info.get("quant")})
        except Exception as error:
            log.exception("calibration report for %s failed", name)
            result.append({"model": name, "error": str(error)})
    return {"models": result, "margin_gb": config.VRAM_MARGIN_GB, "path": str(config.CALIBRATION_PATH)}


@app.put("/api/calibration/{model}")
async def set_calibration(model: str, request: Request):
    body = await request.json()
    per_mp = float(body["gib_per_megapixel"])
    fixed = float(body["fixed_gib"])
    vram.set_calibration(model, per_mp * 2**30 / 1e6, fixed * 2**30)
    return {"saved": model}


@app.delete("/api/calibration/{model}")
def delete_calibration(model: str):
    vram.delete_calibration(model)
    return {"deleted": model}


# ------------------------------------------------------------------ jobs
def _public_job(job):
    job = dict(job)
    job["input_name"] = Path(job["settings"]["input"]).name
    out = job["state"].get("output_path")
    job["output_name"] = Path(out).name if out and job["status"] == "done" else None
    state = job["state"]
    job["resolved"] = state.get("resolved")
    job["state"] = {key: state.get(key) for key in ("frames_written", "next_chunk", "last_roi")}
    return job


@app.get("/api/jobs")
def list_jobs():
    return [_public_job(job) for job in store.list()]


@app.post("/api/jobs")
async def create_job(request: Request):
    body = await request.json()
    name = body.get("input", "")
    body["input"] = str(_resolve_file("uploads", name))
    job = runner.enqueue(body)
    return _public_job(job)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(404)
    return _public_job(job)


@app.post("/api/jobs/{job_id}/{action}")
def job_action(job_id: str, action: str):
    if action == "pause":
        runner.pause(job_id)
    elif action == "resume":
        runner.resume(job_id)
    elif action == "abort":
        runner.abort(job_id)
    elif action in ("up", "down"):
        runner.move(job_id, action)
    else:
        raise HTTPException(404, "unknown action")
    return _public_job(store.get(job_id))


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    runner.delete(job_id)
    return {"deleted": job_id}


@app.get("/api/jobs/{job_id}/preview.jpg")
def job_preview(job_id: str):
    path = config.JOBS_DIR / job_id / "preview.jpg"
    if not path.exists():
        return Response(status_code=204)  # no preview yet (first chunk not done) - not an error
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


def _log_response(paths, tail, download, filename, headers=None):
    """Text of log files (oldest first).  tail > 0: only the last ``tail`` lines.

    ``paths`` items are a path or (path, start byte offset)."""
    items = [(item, 0) if isinstance(item, Path) else item for item in paths]
    items = [(path, start) for path, start in items if path.exists()]
    headers = dict(headers or {})
    if download:
        def chunks():
            for path, start in items:
                with open(path, "rb") as handle:
                    handle.seek(start)
                    while block := handle.read(1 << 20):
                        yield block

        headers["Content-Disposition"] = f'attachment; filename="{filename}"'
        return StreamingResponse(chunks(), media_type="text/plain; charset=utf-8", headers=headers)
    if not items:
        return Response("", media_type="text/plain", headers=headers)
    lines = []
    for path, start in reversed(items):
        with open(path, "rb") as handle:
            size = handle.seek(0, 2)
            available = max(0, size - start)
            want = min(available, max(1, tail) * 512) if tail > 0 else available
            handle.seek(size - want)
            text = handle.read().decode("utf-8", errors="replace")
        part = text.splitlines()
        if want < available and part:
            part = part[1:]  # first line is probably cut
        lines = part + lines
        if tail > 0 and len(lines) >= tail:
            break
    if tail > 0:
        lines = lines[-tail:]
    return Response("\n".join(lines) + "\n" if lines else "", media_type="text/plain; charset=utf-8",
                    headers=headers)


@app.get("/api/jobs/{job_id}/log")
def job_log(job_id: str, tail: int = 200, download: bool = False):
    """The job's log (server side + its GPU workers).  tail=0 returns everything."""
    if not re.fullmatch(r"[\w-]+", job_id) or (store.get(job_id) is None and not (config.JOBS_DIR / job_id).exists()):
        raise HTTPException(404, "unknown job")
    return _log_response([config.JOBS_DIR / job_id / "job.log"], tail, download, f"relayvsr-job-{job_id}.log")


@app.get("/api/logs")
def app_log(tail: int = 500, download: bool = False, previous: bool = False):
    """Application log (all processes), the same lines as `docker logs`.

    By default only the current server run (since the last start); ``previous=true`` adds the
    lines from earlier runs, including the rotated relayvsr.log.1."""
    main = logs.main_log_path()
    session = logs.session_start
    headers = {}
    if session is not None and session[0] == main.absolute():
        headers["X-Log-Session-Start"] = str(session[2])
    if previous or not headers:
        return _log_response([main.with_name(main.name + ".1"), main], tail, download, "relayvsr-all.log", headers)
    return _log_response([(main, session[1])], tail, download, "relayvsr.log", headers)


@app.get("/api/tasks/{task_id}/log")
def task_log(task_id: str, tail: int = 0, download: bool = False):
    if not re.fullmatch(r"[0-9a-f]{6,32}", task_id):
        raise HTTPException(404, "unknown task")
    return _log_response([logs.task_log_path(task_id)], tail, download, f"relayvsr-task-{task_id}.log")


@app.websocket("/api/ws")
async def live(websocket: WebSocket):
    await websocket.accept()
    last = None
    try:
        while True:
            payload = json.dumps({
                "jobs": [_public_job(job) for job in store.list()], "current": runner.current,
                "tasks": [_public_task(task) for task in tasks.snapshot()],
            }, default=str)
            if payload != last:
                await websocket.send_text(payload)
                last = payload
            await asyncio.sleep(1)
    except (WebSocketDisconnect, RuntimeError):
        return


@app.get("/api/probe")
def probe(input: str):
    return video_io.probe(_resolve_file("uploads", input))


# ------------------------------------------------------------------ ROI preview (AR)
@app.get("/api/roi-preview")
def roi_preview(input: str, frames: int = 60, border: str = "5"):
    path = _resolve_file("uploads", input)
    reader = video_io.FrameReader(path)
    acc = last = None
    try:
        for i, frame in enumerate(reader):
            if acc is None:
                acc = roi.RoiAccumulator(frame.shape[1], frame.shape[0], roi.parse_border(border))
            acc.add(frame)
            last = frame
            if i + 1 >= frames:
                break
    finally:
        reader.close()
    if last is None:
        raise HTTPException(400, "no frames")
    boxes = acc.result()
    bgr = cv2.cvtColor(last, cv2.COLOR_RGB2BGR)
    for box in boxes.values():
        if box:
            cv2.rectangle(bgr, tuple(box[:2]), tuple(box[2:]), (0, 200, 255), max(2, last.shape[1] // 400))
    scale = min(1.0, 1600 / bgr.shape[1])
    bgr = cv2.resize(bgr, (int(bgr.shape[1] * scale), int(bgr.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(jpeg.tobytes(), media_type="image/jpeg",
                    headers={"X-ROI": json.dumps(boxes), "Cache-Control": "no-store"})


# ------------------------------------------------------------------ uploads (resumable)
_SAFE = re.compile(r"[^A-Za-z0-9._ -]+")


def _safe_name(name):
    name = _SAFE.sub("_", Path(name).name).strip(" .")
    return name or "upload"


def _unique(directory, name):
    candidate = directory / name
    stem, suffix = Path(name).stem, Path(name).suffix
    counter = 1
    while candidate.exists():
        candidate = directory / f"{stem}_{counter}{suffix}"
        counter += 1
    return candidate


def _same_upload(directory, name, size):
    """An existing upload of this name (or its automatic renames name_1, name_2, ...) with this byte size."""
    stem, suffix = Path(name).stem, Path(name).suffix
    candidate, counter = directory / name, 1
    while candidate.exists():
        if candidate.is_file() and candidate.stat().st_size == size:
            return candidate
        candidate = directory / f"{stem}_{counter}{suffix}"
        counter += 1
    return None


def _partial(upload_id):
    if not re.fullmatch(r"[0-9a-f]{32}", upload_id):
        raise HTTPException(404)
    base = config.UPLOAD_DIR / PARTIAL_DIR_NAME
    return base / f"{upload_id}.part", base / f"{upload_id}.json"


@app.post("/api/uploads")
async def upload_start(request: Request):
    body = await request.json()
    size = int(body["size"])
    if size <= 0:
        raise HTTPException(400, "empty file")
    name = _safe_name(body["filename"])
    existing = _same_upload(config.UPLOAD_DIR, name, size)
    if existing is not None:
        # same name and byte size: already uploaded, nothing to transfer (a different size gets name_1, ...)
        log.info("upload of %s skipped: already stored as %s (%.1f MiB)", name, existing.name, size / 2**20)
        return {"id": None, "offset": size, "done": True, "name": existing.name, "existing": True}
    upload_id = uuid.uuid4().hex
    log.info("upload %s started: %s (%.1f MiB)", upload_id, body["filename"], size / 2**20)
    part, meta = _partial(upload_id)
    meta.write_text(json.dumps({"filename": name, "size": size}))
    part.touch()
    return {"id": upload_id, "offset": 0}


@app.get("/api/uploads/{upload_id}")
def upload_status(upload_id: str):
    part, meta = _partial(upload_id)
    if not meta.exists():
        raise HTTPException(404)
    return {"id": upload_id, "offset": part.stat().st_size, **json.loads(meta.read_text())}


@app.put("/api/uploads/{upload_id}")
async def upload_chunk(upload_id: str, request: Request, offset: int):
    part, meta = _partial(upload_id)
    if not meta.exists():
        raise HTTPException(404)
    info = json.loads(meta.read_text())
    current = part.stat().st_size
    if offset != current:
        return JSONResponse({"detail": "offset mismatch", "offset": current}, status_code=409)
    with part.open("ab") as handle:
        async for data in request.stream():
            handle.write(data)
            if handle.tell() > info["size"]:
                raise HTTPException(400, "more data than announced")
    current = part.stat().st_size
    if current < info["size"]:
        return {"offset": current, "done": False}
    meta.unlink(missing_ok=True)
    existing = _same_upload(config.UPLOAD_DIR, info["filename"], current)
    if existing is not None:  # the same file finished uploading in parallel (e.g. two browser tabs)
        part.unlink(missing_ok=True)
        log.info("upload complete: %s is already stored as %s; kept one copy", info["filename"], existing.name)
        return {"offset": current, "done": True, "name": existing.name, "existing": True}
    target = _unique(config.UPLOAD_DIR, info["filename"])
    part.replace(target)
    log.info("upload complete: %s (%.1f MiB)%s", target.name, current / 2**20,
             "" if target.name == info["filename"] else f"; renamed, {info['filename']} exists with another size")
    return {"offset": current, "done": True, "name": target.name}


@app.delete("/api/uploads/{upload_id}")
def upload_cancel(upload_id: str):
    part, meta = _partial(upload_id)
    part.unlink(missing_ok=True)
    meta.unlink(missing_ok=True)
    return {"cancelled": upload_id}


# ------------------------------------------------------------------ files
def _kind_dir(kind):
    if kind == "uploads":
        return config.UPLOAD_DIR
    if kind == "outputs":
        return config.OUTPUT_DIR
    raise HTTPException(404, "unknown file kind")


def _resolve_file(kind, name):
    directory = _kind_dir(kind).resolve()
    path = (directory / name).resolve()
    if path.parent != directory or not path.is_file():
        raise HTTPException(404, f"file not found: {name}")
    return path


@app.get("/api/files")
def list_files():
    locked = runner.locked_files()
    result = {}
    for kind in ("uploads", "outputs"):
        entries = []
        directory = _kind_dir(kind)
        for path in sorted(directory.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not path.is_file() or path.name.startswith(".") or path.name.endswith(".part"):
                continue
            stat = path.stat()
            entries.append({
                "name": path.name, "size": stat.st_size, "mtime": stat.st_mtime,
                "locked": str(path.resolve()) in locked,
            })
        result[kind] = entries
    partial = []
    for meta in (config.UPLOAD_DIR / PARTIAL_DIR_NAME).glob("*.json"):
        info = json.loads(meta.read_text())
        part = meta.with_suffix(".part")
        partial.append({"id": meta.stem, **info, "offset": part.stat().st_size if part.exists() else 0})
    result["partial_uploads"] = partial
    usage = shutil.disk_usage(config.DATA_DIR)
    result["disk"] = {"total": usage.total, "free": usage.free}
    return result


@app.get("/api/files/{kind}/{name}")
def download_file(kind: str, name: str):
    path = _resolve_file(kind, name)
    return FileResponse(path, filename=path.name, media_type="application/octet-stream")


@app.delete("/api/files/{kind}/{name}")
def delete_file(kind: str, name: str):
    path = _resolve_file(kind, name)
    if str(path) in runner.locked_files():
        raise HTTPException(409, "file is used by a queued, running, paused or failed job")
    path.unlink()
    log.info("deleted %s/%s", kind, name)
    return {"deleted": name}


@app.post("/api/files/delete")
async def delete_files(request: Request):
    body = await request.json()
    locked = runner.locked_files()
    deleted, skipped = [], []
    for item in body.get("files", []):
        try:
            path = _resolve_file(item["kind"], item["name"])
        except HTTPException:
            skipped.append(item)
            continue
        if str(path) in locked:
            skipped.append(item)
            continue
        path.unlink()
        log.info("deleted %s/%s", item["kind"], item["name"])
        deleted.append(item)
    return {"deleted": deleted, "skipped": skipped}


# ------------------------------------------------------------------ UI
def _asset_version(name):
    """Short content hash of a web asset: a new image means new URLs, so browsers never run a stale app.js."""
    return hashlib.sha256((WEB_DIR / name).read_bytes()).hexdigest()[:12]


@app.get("/", include_in_schema=False)
@app.get("/index.html", include_in_schema=False)
def index():
    html = (WEB_DIR / "index.html").read_text()
    for name in ("app.js", "style.css"):
        html = html.replace(f'"{name}"', f'"{name}?v={_asset_version(name)}"')
    return Response(html, media_type="text/html", headers={"Cache-Control": "no-cache"})


class _RevalidatedStatic(StaticFiles):
    """Static files with Cache-Control: no-cache (revalidate with the ETag on every load).

    Without it browsers cache app.js heuristically and a reload after an update can pair the
    new index.html with the old script (e.g. an empty new tab)."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/", _RevalidatedStatic(directory=str(WEB_DIR), html=True), name="web")
