"""One upscale job: streaming reader -> multi-GPU units -> reassembler -> segmented encoder.

Temporal chunking follows the Comfyui-Relay-VSR streaming node: chunk k covers source frames
[k*step, k*step + chunk_len) with step = chunk_len - overlap; the first ``overlap`` frames of a
chunk are crossfaded with the previous chunk's tail.  Chunks and spatial tiles are independent
work units that go to whichever GPU is free.  Peak host RAM is bounded by the number of chunks
in flight, never by the video length.

Resume: after every closed segment the job state records ``next_chunk``.  On resume the
previous chunk is recomputed only to regenerate the crossfade tail (``pending``), so the output
is identical to an uninterrupted run.
"""

import logging
import multiprocessing as mp
import queue
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import bundles, config, gpus as gpu_inventory, layout, roi, settings as job_settings, video_io, vram, worker

log = logging.getLogger(__name__)

_EOS = "eos"
_PAUSED = "paused"


class JobAborted(Exception):
    pass


class JobPaused(Exception):
    pass


@dataclass
class Chunk:
    index: int
    start: int
    frames: int
    input_path: Path
    regions: list
    roi_boxes: dict | None
    discard: bool = False  # recomputed only for the crossfade tail after a resume
    remaining: int = 0
    units: int = 0
    new_frames: int = 0  # frames this chunk adds to the output (without the overlap it repeats)
    done: threading.Event = field(default_factory=threading.Event)
    outputs: dict = field(default_factory=dict)  # (region, tile) -> path


def resolve_chunk_len(settings, src, out_w, out_h, n_gpus):
    if settings["chunk_len"]:
        return settings["chunk_len"]
    in_flight = max(2, n_gpus + 1)
    per_frame = src["width"] * src["height"] * 3 + out_w * out_h * 3 * 1.4
    length = int(config.RAM_BUDGET_GB * 1024**3 / (in_flight * per_frame))
    frames = int(src.get("frames") or 0)
    if n_gpus > 1 and frames:
        # GPUs share the work by chunk (and by tile when a frame needs several tiles), so a short
        # video in one 48-frame chunk would keep all but one GPU idle: split it into >= one chunk per GPU
        length = min(length, -(-frames // n_gpus) + settings["chunk_overlap"])
    return max(settings["chunk_overlap"] + 4, min(48, max(8, length)))


def choose_encoder(settings, all_gpus, width):
    """Returns (gpu index or None, description)."""
    choice = settings["encoder"]
    codec = settings["codec"]
    nvenc_limit = 8192 if codec == "hevc" else 4096
    if choice.startswith("nvenc:"):
        index = int(choice.split(":", 1)[1])
        if width > nvenc_limit:
            raise ValueError(f"NVENC {codec} supports at most {nvenc_limit} px width")
        if not gpu_inventory.nvenc_available(index):
            raise ValueError(f"GPU {index} has no usable NVENC")
        return index, f"{codec}_nvenc on GPU {index}"
    if choice == "auto" and width <= nvenc_limit:
        for gpu in all_gpus:
            if gpu.nvenc:
                return gpu.index, f"{codec}_nvenc on GPU {gpu.index}"
    return None, ("libx265" if codec == "hevc" else "libx264") + " (CPU)"


# pid -> label of the running GPU worker processes (shown next to nvidia-smi's process list)
WORKER_PIDS = {}


class Pipeline:
    def __init__(self, job_id, settings, state, report, pause_event, abort_event):
        self.job_id = job_id
        self.s = settings
        self.state = state  # persisted between runs (resume)
        self.report = report  # callable(state dict, progress dict)
        self.pause_event = pause_event
        self.abort_flag = abort_event
        self.job_dir = config.JOBS_DIR / job_id
        self.segment_dir = self.job_dir / "segments"
        self.scratch = config.SCRATCH_DIR / job_id
        self.error = None
        self.progress = {}
        self._lock = threading.Lock()
        self._units = {}
        self._unit_progress = {}  # unit id -> fraction done, from the GPU workers
        self._inflight = {}  # chunk index -> Chunk, dispatched and not yet released
        self._last_tick = 0.0
        self._gpu_stats = {}
        self._last_preview = 0.0
        self._finished = False

    # ------------------------------------------------------------------ setup
    def _resolve(self):
        s = self.s
        src = video_io.probe(s["input"])
        job_settings.check_input(s, src)
        if not config.FAKE_ENGINE:
            self._phase("downloading model")
            bundles.ensure(s["model"])
        spec = bundles.spec_for(s["model"])
        selected = gpu_inventory.by_index(s["gpus"])
        notes = []
        downscale, output_width = s["input_downscale"], s["output_width"]
        if s.get("output_height"):
            downscale, output_width = layout.size_for_height(src["width"], src["height"], s["output_height"], spec.scale)
            native = src["height"] * spec.scale
            note = (f"output height {s['output_height']}: input downscale {downscale:g} "
                    f"({100 / downscale:.1f} % of {src['width']}x{src['height']}), output width {output_width}")
            if s["output_height"] > native:
                note += f"; above the model's native {native} px, the last step resizes up"
            log.info(note)
            notes.append(note)
        out_w, out_h = layout.output_size(src["width"], src["height"], output_width, downscale, spec.scale)
        fit_w, fit_h = video_io.fit_level(s["codec"], s["level"], out_w, out_h, src["fps"])
        if (fit_w, fit_h) != (out_w, out_h):
            note = (f"output {out_w}x{out_h} at {src['fps']:.2f} fps exceeds {s['codec'].upper()} level {s['level']}; "
                    f"scaled to {fit_w}x{fit_h} (same aspect ratio)")
            log.warning(note)
            notes.append(note)
            out_w, out_h = fit_w, fit_h
        max_tile = vram.max_tile_pixels(spec, selected, s["offload"])
        all_gpus = gpu_inventory.list_gpus()
        encoder_gpu, encoder_label = choose_encoder(s, all_gpus, out_w)
        self._phase("checking encoder")
        codec, options = video_io.encoder_options(s, encoder_gpu)
        try:
            out_w, out_h = self._check_encoder(codec, options, out_w, out_h, src, notes)
        except ValueError:
            if s["encoder"] != "auto" or encoder_gpu is None:
                raise
            note = f"{encoder_label} failed the encoder check; using the CPU encoder instead (see log)"
            log.warning(note)
            notes.append(note)
            encoder_gpu, encoder_label = None, ("libx265" if s["codec"] == "hevc" else "libx264") + " (CPU)"
            out_w, out_h = self._check_encoder(*video_io.encoder_options(s, None), out_w, out_h, src, notes)
        chunk_len = resolve_chunk_len(s, src, out_w, out_h, len(selected))
        overlap = min(s["chunk_overlap"], chunk_len - 1)
        resolved = {
            "src": src,
            "out_w": out_w,
            "out_h": out_h,
            "scale": spec.scale,
            "input_downscale": downscale,
            "wan_stride": spec.wan_stride,
            "max_tile_pixels": max_tile,
            "chunk_len": chunk_len,
            "overlap": overlap,
            "encoder_gpu": encoder_gpu,
            "encoder": encoder_label,
            "offload": {g.index: vram.offload_for(g.memory_total_mb, s["offload"]) for g in selected},
            "notes": notes,
        }
        if src["fps"] > 60.5 and s["preset"].startswith("quest3"):
            log.warning("Source is %.2f fps; the Quest 3 decodes 8K up to 60 fps", src["fps"])
        return resolved, selected

    def _check_encoder(self, codec, options, out_w, out_h, src, notes):
        """Encoder check; with a level set, a refused size is shrunk 3 % at a time and retried.

        fit_level already applies the level's limits, but encoders round and pad differently
        (NVENC, other x265 builds), so the encoder itself has the last word.
        """
        w, h = out_w, out_h
        attempts = 8 if self.s["level"] else 1
        for attempt in range(attempts):
            try:
                video_io.check_encoder(codec, options, w, h, src["fps_fraction"])
                break
            except ValueError:
                if attempt == attempts - 1:
                    raise
                w, h = video_io.shrink(w, h, 0.97)
                log.warning("encoder %s refused the size; retrying at %dx%d", codec, w, h)
        if (w, h) != (out_w, out_h):
            note = f"{codec} refused {out_w}x{out_h} at level {self.s['level']}; scaled to {w}x{h}"
            log.warning(note)
            notes.append(note)
        return w, h

    def _phase(self, phase):
        self.progress["phase"] = phase
        self.report(self.state, self.progress)

    # ------------------------------------------------------------------ main
    def run(self):
        """Returns 'done', 'paused' or 'aborted'; raises on failure."""
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.segment_dir.mkdir(parents=True, exist_ok=True)
        if "resolved" in self.state and not self.state.get("segments") and not self.state.get("frames_written"):
            # nothing committed yet (e.g. retry after an early failure): plan again with current code/calibration
            log.info("job %s: no output committed yet; planning from scratch", self.job_id)
            for key in ("resolved", "next_chunk", "segments", "frames_written", "last_roi"):
                self.state.pop(key, None)
        if "resolved" not in self.state:
            self._phase("preparing")
            self.state["resolved"], selected = self._resolve()
            self.state.setdefault("segments", [])
            self.state.setdefault("next_chunk", 0)
            self.state.setdefault("frames_written", 0)
            self.report(self.state, self.progress)
        else:
            if not config.FAKE_ENGINE:
                bundles.ensure(self.s["model"])
            selected = gpu_inventory.by_index(self.s["gpus"])
        r = self.state["resolved"]
        log.info("job %s: %s", self.job_id, {k: v for k, v in r.items() if k != "src"})
        log.info("source: %s", r["src"])
        if self.state.get("next_chunk"):
            log.info("resuming at chunk %s (%s segments kept)", self.state["next_chunk"], len(self.state["segments"]))
        self._drop_uncommitted_segments()

        if self.s["mode"] == "ar_roi" and not self.s["roi_per_chunk"] and "global_roi" not in self.state:
            self.state["global_roi"] = self._scan_global_roi(r)
            self.report(self.state, self.progress)

        if self.state["next_chunk"] == "finished":
            return self._finalize(r)

        ctx = mp.get_context("spawn")
        self.task_q, self.result_q = ctx.Queue(), ctx.Queue()
        self.worker_abort = ctx.Event()
        procs = []
        try:
            self._phase("loading model")
            for gpu in selected:
                proc = ctx.Process(
                    target=worker.run,
                    args=(gpu.uuid, gpu.index, self.s["model"], r["offload"].get(gpu.index, r["offload"].get(str(gpu.index), True)),
                          self.task_q, self.result_q, self.worker_abort, config.FAKE_ENGINE,
                          str(self.job_dir / "job.log")),
                    name=f"gpu-worker-{gpu.index}", daemon=True,
                )
                proc.start()
                WORKER_PIDS[proc.pid] = f"GPU {gpu.index} worker, job {self.job_id[:8]}"
                log.info("started GPU worker for GPU %d (%s) pid %d", gpu.index, gpu.name, proc.pid)
                procs.append(proc)
                self._gpu_stats[gpu.index] = {"name": gpu.name, "units": 0, "busy_s": 0.0, "state": "loading"}
            self._procs = procs
            self._wait_ready(procs)
            self._phase("upscaling")
            outcome = self._stream(r, len(procs))
        except JobAborted:
            outcome = "aborted"
        finally:
            self._finished = True
            self._stop_workers(procs)
            shutil.rmtree(self.scratch, ignore_errors=True)
        if outcome == "done":
            return self._finalize(r)
        if outcome == "aborted":
            self.cleanup()
        return outcome

    def cleanup(self):
        shutil.rmtree(self.scratch, ignore_errors=True)
        shutil.rmtree(self.job_dir / "segments", ignore_errors=True)

    def _drop_uncommitted_segments(self):
        keep = set(self.state.get("segments", []))
        for path in self.segment_dir.glob("seg_*.mp4"):
            if path.name not in keep:
                path.unlink(missing_ok=True)

    def _wait_ready(self, procs):
        ready = set()
        while len(ready) < len(procs):
            self._check_abort()
            try:
                message = self.result_q.get(timeout=0.5)
            except queue.Empty:
                dead = [proc for proc in procs if not proc.is_alive()]
                if dead:
                    # the load_error message may still be in flight
                    try:
                        message = self.result_q.get(timeout=2)
                    except queue.Empty:
                        raise RuntimeError(
                            f"{dead[0].name} exited with code {dead[0].exitcode} while loading the model"
                            f"{_exit_hint(dead[0].exitcode)}") from None
                else:
                    continue
            if message["type"] == "ready":
                ready.add(message["gpu"])
                self._gpu_stats[message["gpu"]]["state"] = "ready"
                self.report(self.state, self._progress_snapshot())
            elif message["type"] == "load_error":
                log.error("GPU %s: model load failed: %s", message["gpu"], message["error"])
                raise RuntimeError(f"GPU {message['gpu']}: model load failed: {message['error']}")

    def _stop_workers(self, procs):
        if self.worker_abort.is_set() if hasattr(self, "worker_abort") else False:
            self._drain(self.task_q)
        for _ in procs:
            try:
                self.task_q.put(None)
            except Exception:
                pass
        deadline = time.time() + 60
        for proc in procs:
            proc.join(timeout=max(1, deadline - time.time()))
            if proc.is_alive():
                log.warning("%s did not stop within 60 s; terminating", proc.name)
                proc.terminate()
                proc.join(5)
            elif proc.exitcode not in (0, None):
                log.warning("%s exited with code %s%s", proc.name, proc.exitcode, _exit_hint(proc.exitcode))
        for proc in procs:
            WORKER_PIDS.pop(proc.pid, None)
        for stats in self._gpu_stats.values():
            stats["state"] = "stopped"

    @staticmethod
    def _drain(q):
        try:
            while True:
                q.get_nowait()
        except Exception:
            pass

    def _check_abort(self):
        if self.abort_flag.is_set():
            self.worker_abort.set() if hasattr(self, "worker_abort") else None
            raise JobAborted()
        if self.error:
            raise RuntimeError(self.error)

    # ------------------------------------------------------------------ streaming
    def _stream(self, r, n_workers):
        s = self.s
        chunk_len, overlap = r["chunk_len"], r["overlap"]
        step = chunk_len - overlap
        next_chunk = self.state["next_chunk"]
        first_chunk = next_chunk - 1 if (next_chunk > 0 and overlap) else next_chunk
        in_flight = threading.Semaphore(max(2, n_workers + 1))
        chunk_q = queue.Queue()
        stop_reading = threading.Event()

        collector = threading.Thread(target=self._collect, daemon=True, name="collector")
        collector.start()
        reader = threading.Thread(
            target=self._read, args=(r, first_chunk, next_chunk, step, chunk_q, in_flight, stop_reading),
            daemon=True, name="reader",
        )
        reader.start()

        writer_gpu = r["encoder_gpu"]
        codec, options = video_io.encoder_options(s, writer_gpu)
        writer = video_io.SegmentWriter(
            self.segment_dir, r["out_w"], r["out_h"], r["src"]["fps_fraction"], codec, options,
            first_index=len(self.state["segments"]),
        )
        pending = None
        started = time.time()
        frames_at_start = self.state["frames_written"]
        try:
            while True:
                self._check_abort()
                try:
                    item = chunk_q.get(timeout=0.5)
                except queue.Empty:
                    self._tick(started, frames_at_start)
                    continue
                if item == _EOS:
                    for frame in pending or []:
                        writer.write(frame)
                        self.state["frames_written"] += 1
                    name = writer.finish()
                    if name:
                        self.state["segments"].append(name)
                    self.state["next_chunk"] = "finished"
                    self.report(self.state, self._progress_snapshot(started, frames_at_start))
                    return "done"
                if item == _PAUSED:
                    log.info("paused after chunk %s; stopping GPU workers", self.state["next_chunk"])
                    name = writer.finish()
                    if name:
                        self.state["segments"].append(name)
                    self.report(self.state, self._progress_snapshot(started, frames_at_start))
                    return "paused"
                chunk = item
                while not chunk.done.wait(0.5):
                    self._check_abort()
                    self._tick(started, frames_at_start)
                self._check_abort()
                pending = self._assemble(chunk, r, overlap, pending, writer)
                self._release_chunk(chunk)
                in_flight.release()
                if not chunk.discard:
                    self.state["next_chunk"] = chunk.index + 1
                    if chunk.roi_boxes:
                        self.state["last_roi"] = chunk.roi_boxes
                    if writer.frames_in_segment >= config.SEGMENT_FRAMES:
                        name = writer.close_segment()
                        if name:
                            self.state["segments"].append(name)
                self.report(self.state, self._progress_snapshot(started, frames_at_start, chunk))
                log.info("chunk %d: %d frames%s, regions %s, %d/%s frames written", chunk.index, chunk.frames,
                         " (crossfade tail only)" if chunk.discard else "",
                         [(rg.name, rg.in_w, rg.in_h, len(rg.tiles)) for rg in chunk.regions],
                         self.state["frames_written"], r["src"].get("frames") or "?")
                if self.pause_event.is_set():
                    stop_reading.set()
        except BaseException:
            stop_reading.set()
            self.worker_abort.set()
            writer.abort()
            raise
        finally:
            stop_reading.set()
            # unblock the reader if it waits for a slot
            for _ in range(4):
                in_flight.release()

    def _read(self, r, first_chunk, next_chunk, step, chunk_q, in_flight, stop_reading):
        try:
            self._read_chunks(r, first_chunk, next_chunk, step, chunk_q, in_flight, stop_reading)
        except Exception as error:  # surfaced through _check_abort
            log.exception("reader failed")
            self.error = f"reading/planning failed: {error}"

    def _read_chunks(self, r, first_chunk, next_chunk, step, chunk_q, in_flight, stop_reading):
        s = self.s
        chunk_len, overlap = r["chunk_len"], r["overlap"]
        src = r["src"]
        width, height = src["width"], src["height"]
        frame_bytes = width * height * 3
        reader = video_io.FrameReader(s["input"])
        frames_iter = iter(reader)
        try:
            skip = first_chunk * step
            for _ in range(skip):
                if next(frames_iter, None) is None:
                    break
            index = first_chunk
            tail = []
            last_roi = self.state.get("last_roi")
            while True:
                if stop_reading.is_set() and index > first_chunk:
                    chunk_q.put(_PAUSED)
                    return
                while not in_flight.acquire(timeout=0.5):
                    if self.abort_flag.is_set() or self.error:
                        return
                if self.abort_flag.is_set() or self.error:
                    return
                if stop_reading.is_set() and index > first_chunk:
                    in_flight.release()
                    chunk_q.put(_PAUSED)
                    return
                want = chunk_len - len(tail)
                path = self.scratch / f"in_{index:06d}.u8"
                buffer = np.memmap(path, dtype=np.uint8, mode="w+", shape=(chunk_len, height, width, 3))
                for i, frame in enumerate(tail):
                    buffer[i] = frame
                count = len(tail)
                new = 0
                while new < want:
                    frame = next(frames_iter, None)
                    if frame is None:
                        break
                    if frame.shape[:2] != (height, width):
                        raise ValueError("frame size changes inside the video")
                    buffer[count] = frame
                    count += 1
                    new += 1
                if new == 0:
                    del buffer
                    path.unlink(missing_ok=True)
                    in_flight.release()
                    chunk_q.put(_EOS)
                    return
                buffer.flush()
                tail = [np.array(buffer[i]) for i in range(max(0, count - overlap), count)] if overlap else []
                boxes = None
                if s["mode"] == "ar_roi":
                    boxes, last_roi = self._chunk_roi(buffer, count, width, height, last_roi)
                del buffer
                chunk = self._plan_chunk(r, index, index * step, count, path, boxes)
                chunk.discard = index < next_chunk
                chunk.new_frames = 0 if chunk.discard else new
                self._dispatch(chunk, r)
                chunk_q.put(chunk)
                index += 1
        finally:
            reader.close()

    def _chunk_roi(self, buffer, count, width, height, last_roi):
        if not self.s["roi_per_chunk"]:
            return self.state["global_roi"], last_roi
        acc = roi.RoiAccumulator(width, height, tuple(self.s["roi_border"]),
                                 self.s["roi_analysis_downscale"], self.s["roi_step"])
        for i in range(count):
            acc.add(np.asarray(buffer[i]))
        boxes = acc.result()
        half = width // 2
        whole = {"left": [0, 0, half, height], "right": [half, 0, width, height]}
        result = {}
        for eye in ("left", "right"):
            result[eye] = boxes[eye] or (last_roi or {}).get(eye) or whole[eye]
            if not boxes[eye]:
                log.warning("ROI %s eye: no AR markers in this chunk; using %s", eye,
                            "the previous chunk's box" if (last_roi or {}).get(eye) else "the whole eye")
        log.debug("chunk ROI boxes: %s", result)
        return result, result

    def _scan_global_roi(self, r):
        self._phase("scanning ROI")
        src = r["src"]
        acc = roi.RoiAccumulator(src["width"], src["height"], tuple(self.s["roi_border"]),
                                 self.s["roi_analysis_downscale"], self.s["roi_step"])
        reader = video_io.FrameReader(self.s["input"])
        try:
            for i, frame in enumerate(reader):
                if self.abort_flag.is_set():
                    raise JobAborted()
                acc.add(frame)
                if i % 100 == 0:
                    self.progress["scan_frames"] = i
                    self.report(self.state, self.progress)
        finally:
            reader.close()
        boxes = acc.result()
        half = src["width"] // 2
        whole = {"left": [0, 0, half, src["height"]], "right": [half, 0, src["width"], src["height"]]}
        result = {eye: boxes[eye] or whole[eye] for eye in ("left", "right")}
        log.info("whole-video ROI: %s%s", result,
                 "" if all(boxes.values()) else " (no markers found for some eye; using the whole eye)")
        return result

    def _plan_chunk(self, r, index, start, count, path, boxes):
        s = self.s
        src = r["src"]
        if s["mode"] == "ar_roi":
            rects = [("left", boxes["left"]), ("right", boxes["right"])]
        else:
            rects = layout.base_regions(s["mode"], src["width"], src["height"])
        regions = layout.plan_regions(
            rects, src["width"], src["height"], r["out_w"], r["out_h"], r.get("input_downscale", s["input_downscale"]),
            r["wan_stride"],
            s["spatial_overlap"], (s["grid_cols"], s["grid_rows"]), r["max_tile_pixels"],
        )
        return Chunk(index, start, count, path, regions, boxes)

    def _dispatch(self, chunk, r):
        src = r["src"]
        units = []
        for ri, region in enumerate(chunk.regions):
            for tile in region.tiles:
                unit_id = f"{chunk.index}:{ri}:{tile.index}"
                out_path = self.scratch / f"out_{chunk.index:06d}_{ri}_{tile.index}.u8"
                chunk.outputs[(ri, tile.index)] = out_path
                units.append({
                    "unit": unit_id,
                    "input": str(chunk.input_path),
                    "frames": chunk.frames,
                    "height": src["height"],
                    "width": src["width"],
                    "crop": [region.x0, region.y0, region.x1, region.y1],
                    "model_input": [region.in_w, region.in_h],
                    "tile": [tile.x0, tile.x1, tile.y0, tile.y1],
                    "out_size": [tile.out_w, tile.out_h],
                    "output": str(out_path),
                    "seed": self.s["seed"],
                    "overlap": self.s["spatial_overlap"],
                    "stride": r["wan_stride"],
                })
        chunk.remaining = chunk.units = len(units)
        with self._lock:
            self._inflight[chunk.index] = chunk
            for unit in units:
                self._units[unit["unit"]] = chunk
        for unit in units:
            self.task_q.put(unit)

    def _collect(self):
        while True:
            try:
                message = self.result_q.get(timeout=0.5)
            except queue.Empty:
                if self.abort_flag.is_set() or self.error or self._finished:
                    return
                dead = [proc for proc in getattr(self, "_procs", []) if proc.exitcode is not None]
                if dead and not self._finished:
                    proc = dead[0]
                    self.error = (f"{proc.name} died with exit code {proc.exitcode}{_exit_hint(proc.exitcode)}; "
                                  "see the container log (docker logs) for details")
                    log.error(self.error)
                    self.worker_abort.set()
                    return
                continue
            except (EOFError, OSError):
                return
            kind = message["type"]
            if kind == "progress":
                with self._lock:
                    if message["unit"] in self._units:
                        self._unit_progress[message["unit"]] = float(message["fraction"])
                        stats = self._gpu_stats.setdefault(message["gpu"], {"units": 0, "busy_s": 0.0})
                        stats["state"] = "running"
                        stats["unit"] = message["unit"]
                        stats["unit_pct"] = round(100 * float(message["fraction"]), 1)
            elif kind == "done":
                with self._lock:
                    chunk = self._units.pop(message["unit"], None)
                    self._unit_progress.pop(message["unit"], None)
                    stats = self._gpu_stats.setdefault(message["gpu"], {"units": 0, "busy_s": 0.0})
                    stats["units"] += 1
                    stats["busy_s"] += message["seconds"]
                    stats["last_unit_s"] = round(message["seconds"], 2)
                    stats["state"] = "running"
                    stats.pop("unit", None)
                    stats.pop("unit_pct", None)
                if chunk is not None:
                    chunk.remaining -= 1
                    if chunk.remaining == 0:
                        chunk.done.set()
            elif kind == "error":
                self.error = f"GPU {message['gpu']} failed on unit {message['unit']}: {message['error']}"
                log.error(self.error)
                self.worker_abort.set()
                return
            elif kind == "oom":
                self._on_oom(message)
            elif kind == "aborted":
                continue

    def _on_oom(self, message):
        """A worker ran out of VRAM and is redoing the unit with smaller sub-tiles.

        Plan the following chunks with tiles that fit, and remember the limit for later jobs."""
        r = self.state["resolved"]
        limit = int(message["limit"])
        with self._lock:
            previous = r["max_tile_pixels"]
            r["max_tile_pixels"] = min(previous, limit)
            self.progress["oom_retries"] = self.progress.get("oom_retries", 0) + 1
            notes = r.setdefault("notes", [])
            note = (f"GPU {message['gpu']} ran out of VRAM on a {message['pixels']} px tile; tiles reduced to "
                    f"<= {r['max_tile_pixels']} px (~{int(r['max_tile_pixels'] ** 0.5)}² px) automatically")
            if len(notes) < 20:
                notes.append(note)
        log.warning("%s (was %d px)", note, previous)
        try:
            gpu = next((g for g in gpu_inventory.by_index([int(message["gpu"])])), None)
            if gpu is not None:
                offload = r["offload"].get(gpu.index, r["offload"].get(str(gpu.index), False))
                vram.record_limit(self.s["model"], gpu.memory_total_mb, offload, limit, source="job OOM")
        except Exception:
            log.warning("could not store the VRAM limit", exc_info=True)

    def _assemble(self, chunk, r, overlap, pending, writer):
        """Compose, crossfade and emit one chunk's frames; returns the new pending tail."""
        out_w, out_h = r["out_w"], r["out_h"]
        tiles = {}
        for (ri, ti), path in chunk.outputs.items():
            tile = chunk.regions[ri].tiles[ti]
            tiles[(ri, ti)] = np.memmap(path, dtype=np.uint8, mode="r", shape=(chunk.frames, tile.out_h, tile.out_w, 3))
        src_frames = None
        if self.s["mode"] == "ar_roi":
            src = r["src"]
            src_frames = np.memmap(chunk.input_path, dtype=np.uint8, mode="r",
                                   shape=(chunk.frames, src["height"], src["width"], 3))
        outputs = []
        for i in range(chunk.frames):
            if src_frames is not None:
                canvas = cv2.resize(np.asarray(src_frames[i]), (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
            else:
                canvas = np.empty((out_h, out_w, 3), dtype=np.uint8)
            for ri, region in enumerate(chunk.regions):
                frames = [tiles[(ri, tile.index)][i] for tile in region.tiles]
                canvas[region.oy0:region.oy1, region.ox0:region.ox1] = layout.compose_region(frames, region)
            outputs.append(canvas)

        if pending is not None and overlap:
            for i in range(min(overlap, len(pending), len(outputs))):
                weight = (i + 0.5) / overlap
                blended = pending[i].astype(np.float32) * (1.0 - weight) + outputs[i].astype(np.float32) * weight
                outputs[i] = np.clip(blended + 0.5, 0, 255).astype(np.uint8)

        if chunk.discard:
            return outputs[-overlap:] if overlap else None
        emit = outputs[:-overlap] if overlap else outputs
        new_pending = outputs[-overlap:] if overlap else None
        if overlap and len(outputs) <= overlap:
            emit, new_pending = [], outputs
        for frame in emit:
            writer.write(frame)
            self.state["frames_written"] += 1
        self._maybe_preview(outputs[-1], chunk, r)
        return new_pending

    def _release_chunk(self, chunk):
        with self._lock:
            self._inflight.pop(chunk.index, None)
        chunk.input_path.unlink(missing_ok=True)
        for path in chunk.outputs.values():
            Path(path).unlink(missing_ok=True)

    def _maybe_preview(self, frame, chunk, r):
        now = time.time()
        if now - self._last_preview < 5:
            return
        self._last_preview = now
        scale = 1280 / frame.shape[1]
        small = cv2.resize(frame, (1280, max(2, int(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
        if self.s["mode"] == "ar_roi":
            for region in chunk.regions:
                p0 = (int(region.ox0 * scale), int(region.oy0 * scale))
                p1 = (int(region.ox1 * scale), int(region.oy1 * scale))
                cv2.rectangle(bgr, p0, p1, (0, 200, 255), 2)
        self.job_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.job_dir / "preview.tmp.jpg"
        cv2.imwrite(str(tmp), bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        tmp.replace(self.job_dir / "preview.jpg")

    def _frames_in_progress(self):
        """Frames of the dispatched chunks that the GPUs have already upscaled (estimate).

        A chunk is only written once all its tiles are done, which with a slow model can take
        minutes; the workers report per-frame progress so the bar moves in between."""
        with self._lock:
            done = 0.0
            for chunk in self._inflight.values():
                if not chunk.units or not chunk.new_frames:
                    continue
                partial = sum(f for unit, f in self._unit_progress.items() if self._units.get(unit) is chunk)
                fraction = min(1.0, (chunk.units - chunk.remaining + partial) / chunk.units)
                done += chunk.new_frames * fraction
            return done

    def _tick(self, started, frames_at_start, every=2.0):
        """Report progress while waiting for chunks (throttled)."""
        now = time.time()
        if now - self._last_tick >= every:
            self._last_tick = now
            self.report(self.state, self._progress_snapshot(started, frames_at_start))

    def _progress_snapshot(self, started=None, frames_at_start=0, chunk=None):
        r = self.state.get("resolved", {})
        total = r.get("src", {}).get("frames") or 0
        written = self.state.get("frames_written", 0)
        estimate = written + self._frames_in_progress()
        if total:
            estimate = min(estimate, total)
        progress = dict(self.progress)
        with self._lock:
            gpu_stats = {index: dict(stats) for index, stats in self._gpu_stats.items()}
        progress.update({"frames_written": written, "frames_done": round(max(written, estimate), 1),
                         "frames_total": total, "gpus": gpu_stats})
        if started:
            elapsed = max(1e-6, time.time() - started)
            fps = (estimate - frames_at_start) / elapsed
            progress["fps"] = round(max(0.0, fps), 3)
            if fps > 0 and total:
                progress["eta_s"] = int(max(0, total - estimate) / fps)
        if chunk is not None:
            progress["chunk"] = chunk.index
            progress["regions"] = [region.to_dict() for region in chunk.regions]
        self.progress = progress
        return progress

    # ------------------------------------------------------------------ finalize
    def _finalize(self, r):
        self._phase("muxing")
        paths = [self.segment_dir / name for name in self.state["segments"]]
        if not paths:
            raise RuntimeError("no video frames were produced")
        out_path = Path(self.state.get("output_path") or self._output_path(r))
        log.info("muxing %d segment(s) + source audio into %s", len(paths), out_path)
        video_io.finalize(paths, self.s["input"], out_path, hvc1=self.s["codec"] == "hevc")
        log.info("output written: %s (%.1f MiB)", out_path, out_path.stat().st_size / 2**20)
        self.state["output_path"] = str(out_path)
        shutil.rmtree(self.segment_dir, ignore_errors=True)
        self.report(self.state, self.progress)
        return "done"

    def _output_path(self, r):
        stem = Path(self.s["input"]).stem
        name = f"{stem}_{self.s['mode']}_{r['out_w']}x{r['out_h']}_{self.job_id[:8]}.mp4"
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        return config.OUTPUT_DIR / name


def _exit_hint(code):
    return {
        -9: " (SIGKILL - most likely the host ran out of RAM; lower VSR_RAM_BUDGET_GB / chunk_len)",
        -11: " (segmentation fault)",
        -6: " (aborted)",
        -7: " (bus error - /dev/shm too small? raise shm_size)",
    }.get(code, "")
