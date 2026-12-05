"""FastAPI app: REST API, WebSocket live state, resumable uploads, file manager, static UI.

No authentication by design - run it behind the reverse proxy that handles auth.
"""

import asyncio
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
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import bundles, config, gpus, roi, settings as job_settings, video_io
from .jobs import JobRunner, JobStore

log = logging.getLogger(__name__)
WEB_DIR = Path(__file__).parent / "web"
PARTIAL_DIR_NAME = ".partial"

store: JobStore | None = None
runner: JobRunner | None = None


@asynccontextmanager
async def lifespan(_app):
    global store, runner
    logging.getLogger("vsrapp").setLevel(logging.INFO)
    config.ensure_dirs()
    (config.UPLOAD_DIR / PARTIAL_DIR_NAME).mkdir(parents=True, exist_ok=True)
    store = JobStore()
    runner = JobRunner(store)
    runner.start()
    yield
    runner.stop()


app = FastAPI(title="Relay-VSR Upscaler", lifespan=lifespan)


@app.exception_handler(ValueError)
async def _value_error(_request, error):
    return JSONResponse({"detail": str(error)}, status_code=400)


@app.exception_handler(KeyError)
async def _key_error(_request, error):
    return JSONResponse({"detail": f"not found: {error}"}, status_code=404)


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


@app.post("/api/models/{name}/download")
def download_model(name: str):
    if name not in bundles.CATALOGUE:
        raise HTTPException(404, "unknown model")
    threading.Thread(target=_safe_download, args=(name,), daemon=True).start()
    return {"started": True}


def _safe_download(name):
    try:
        bundles.download(name)
    except Exception:
        log.exception("download of %s failed", name)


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
        raise HTTPException(404)
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/jobs/{job_id}/log")
def job_log(job_id: str, tail: int = 200):
    path = config.JOBS_DIR / job_id / "job.log"
    if not path.exists():
        return Response("", media_type="text/plain")
    lines = path.read_text(errors="replace").splitlines()[-tail:]
    return Response("\n".join(lines), media_type="text/plain")


@app.websocket("/api/ws")
async def live(websocket: WebSocket):
    await websocket.accept()
    last = None
    try:
        while True:
            payload = json.dumps({"jobs": [_public_job(job) for job in store.list()], "current": runner.current})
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
    upload_id = uuid.uuid4().hex
    part, meta = _partial(upload_id)
    meta.write_text(json.dumps({"filename": _safe_name(body["filename"]), "size": size}))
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
    target = _unique(config.UPLOAD_DIR, info["filename"])
    part.replace(target)
    meta.unlink(missing_ok=True)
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
        deleted.append(item)
    return {"deleted": deleted, "skipped": skipped}


# ------------------------------------------------------------------ UI
app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
