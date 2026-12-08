"""End-to-end tests with the fake (bicubic) engine - no GPU needed."""

import importlib
import os
import sys
import threading
from pathlib import Path

import av
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import make_video  # noqa: E402


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("VSR_FAKE_ENGINE", "1")
    monkeypatch.setenv("VSR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("VSR_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("VSR_SCRATCH_DIR", str(tmp_path / "scratch"))
    monkeypatch.setenv("VSR_SEGMENT_FRAMES", "8")
    import vsrapp.config

    importlib.reload(vsrapp.config)
    vsrapp.config.ensure_dirs()
    for name in ("bundles", "gpus", "vram", "pipeline", "jobs"):
        module = sys.modules.get(f"vsrapp.{name}")
        if module:
            importlib.reload(module)
    return tmp_path


def decode(path):
    with av.open(str(path)) as container:
        return [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]


def run_job(tmp_path, settings, pause_after=None, job_id="job1"):
    from vsrapp import pipeline, settings as job_settings

    s = job_settings.normalize(settings)
    state = {}
    pause, abort = threading.Event(), threading.Event()
    chunks = []

    def report(st, progress):
        if "chunk" in progress and progress["chunk"] not in chunks:
            chunks.append(progress["chunk"])
            if pause_after is not None and len(chunks) >= pause_after:
                pause.set()

    outcome = pipeline.Pipeline(job_id, s, state, report, pause, abort).run()
    while outcome == "paused":
        pause.clear()
        pause_after = None
        outcome = pipeline.Pipeline(job_id, s, state, report, pause, abort).run()
    assert outcome == "done"
    return Path(state["output_path"]), state


def lossless(**extra):
    base = {"codec": "h264", "crf": 0, "encoder": "libx264", "x_preset": "ultrafast", "preset": "native"}
    base.update(extra)
    return base


def test_layout_tiles_cover_and_blend():
    from vsrapp import layout

    region = layout.make_region("full", (0, 0, 1000, 600), 1000, 600, 3000, 1800, 1.0, 8)
    layout.plan_tiles(region, 3, 2, 64, 8)
    weight = np.zeros((region.out_h, region.out_w, 1), np.float32)
    for tile in region.tiles:
        weight[tile.oy0:tile.oy1, tile.ox0:tile.ox1] += tile.alpha()
    assert weight.min() > 0.99 and weight.max() < 1.01


def test_auto_grid_respects_budget():
    from vsrapp import layout

    cols, rows = layout.auto_grid(2880, 2880, 700_000, 64, 8)
    tw, _ = layout.tile_extent(2880, cols, 64, 8)
    th, _ = layout.tile_extent(2880, rows, 64, 8)
    assert tw * th <= 700_000 and cols * rows <= 16


def test_vram_budget_uses_smallest_gpu(app):
    from vsrapp import bundles, gpus, vram

    spec = bundles.fake_spec("RelayVSR_X4")
    both = vram.max_tile_pixels(spec, gpus.list_gpus(probe_nvenc=False))
    cmp_only = vram.max_tile_pixels(spec, gpus.list_gpus(probe_nvenc=False)[:1])
    assert cmp_only > both > 256 * 256


def test_sbs_tiled_matches_reference(app):
    src = app / "in.mp4"
    make_video.make(src, width=256, height=128, frames=30)
    out, state = run_job(app, {"input": str(src), "gpus": [0, 1], "mode": "sbs", "chunk_len": 10,
                               "grid_cols": 2, "grid_rows": 2, "spatial_overlap": 16, **lossless()})
    frames, source = decode(out), decode(src)
    assert len(frames) == len(source) == 30
    assert frames[0].shape == (512, 1024, 3)
    with av.open(str(out)) as container:
        assert container.streams.audio, "audio track missing"


def test_pause_resume_is_identical(app):
    src = app / "in.mp4"
    make_video.make(src, width=192, height=96, frames=45, audio=False)
    common = {"input": str(src), "gpus": [0], "mode": "2d", "chunk_len": 8, "chunk_overlap": 3, **lossless()}
    straight, _ = run_job(app, common, job_id="straight")
    resumed, state = run_job(app, common, pause_after=2, job_id="resumed")
    a, b = decode(straight), decode(resumed)
    assert len(a) == len(b) == 45
    for x, y in zip(a, b):
        assert np.array_equal(x, y)


def test_ar_roi_mode(app):
    src = app / "ar.mp4"
    make_video.make(src, width=640, height=320, frames=24, ar_markers=True)
    out, state = run_job(app, {"input": str(src), "gpus": [1], "mode": "ar_roi", "chunk_len": 8,
                               "output_width": 1280, "input_downscale": 1.5,
                               "roi_analysis_downscale": 1, **lossless(preset="quest3_8k")})
    frames = decode(out)
    assert len(frames) == 24 and frames[0].shape == (640, 1280, 3)
    roi = state["last_roi"]
    assert roi["left"][2] <= 320 and roi["right"][0] >= 320
    assert roi["left"][2] - roi["left"][0] < 300  # a real ROI, not the whole eye


def test_job_runner_queue(app):
    from vsrapp import jobs, logs

    logs.setup()  # INFO level like the server

    src = app / "in.mp4"
    make_video.make(src, width=128, height=64, frames=12, audio=False)
    store = jobs.JobStore()
    runner = jobs.JobRunner(store)
    runner.start()
    job = runner.enqueue({"input": str(src), "gpus": [0], "chunk_len": 6, **lossless()})
    for _ in range(300):
        current = store.get(job["id"])
        if current["status"] in ("done", "failed"):
            break
        threading.Event().wait(0.2)
    runner.stop()
    assert current["status"] == "done", current["error"]
    assert os.path.exists(current["state"]["output_path"])
    log_text = (Path(os.environ["VSR_DATA_DIR"]) / "jobs" / job["id"] / "job.log").read_text()
    assert "gpu0-worker" in log_text and "encoder check ok" in log_text  # worker lines land in the job log


def test_level_fit_and_encoder_check(app):
    from vsrapp import video_io

    w, h = video_io.fit_level("hevc", "6.1", 8640, 4320)  # 4x of 2160p SBS: too big for level 6.1
    assert w * h <= 35651584 and w % 2 == 0 and h % 2 == 0 and abs(w / h - 2) < 0.01
    assert video_io.fit_level("hevc", "6.1", 8192, 4096) == (8192, 4096)
    assert video_io.fit_level("hevc", "", 20000, 10000) == (20000, 10000)
    # x265 checks the level on the frame padded to 16: 5970x5970 counts as 5984x5984 and is refused
    assert video_io.fit_level("hevc", "6.1", 8192, 8192, 30) == (5968, 5968)
    assert video_io.fit_level("hevc", "6.1", 8192, 4096, 60) == (8192, 4096)
    w, h = video_io.fit_level("hevc", "6.1", 8192, 4096, 90)  # luma sample rate limit
    assert w * h * 90 <= 2139095040 and abs(w / h - 2) < 0.01
    codec, options = video_io.encoder_options({"codec": "hevc", "crf": 18, "maxrate_mbps": 10, "level": "4"})
    fw, fh = video_io.fit_level("hevc", "4", 2000, 1100, 30)
    video_io.check_encoder(codec, options, fw, fh, [30, 1])
    codec, options = video_io.encoder_options({"codec": "hevc", "crf": 18, "maxrate_mbps": 10, "level": "4"})
    video_io.check_encoder(codec, options, 1280, 720, [30, 1])
    with pytest.raises(ValueError, match="refuses"):
        video_io.check_encoder(codec, options, 2048, 1152, [30, 1])  # > level 4 picture size
    for _ in range(4):  # repeated checks in one process (the in-memory MP4 version broke on the third)
        video_io.check_encoder(codec, options, 640, 360, [30, 1])


def test_encoder_refusal_shrinks_and_retries(app):
    from types import SimpleNamespace

    from vsrapp import pipeline, video_io

    codec, options = video_io.encoder_options({"codec": "hevc", "crf": 18, "maxrate_mbps": 10, "level": "4"})
    notes = []
    fake = SimpleNamespace(s={"level": "4"})  # 2064x1104 is just over level 4 (2228224 samples)
    w, h = pipeline.Pipeline._check_encoder(fake, codec, options, 2064, 1104, {"fps_fraction": [30, 1]}, notes)
    assert (w, h) != (2064, 1104) and w % 16 == 0 and notes
    video_io.check_encoder(codec, options, w, h, [30, 1])
    with pytest.raises(ValueError):  # without a level there is nothing to shrink towards
        pipeline.Pipeline._check_encoder(SimpleNamespace(s={"level": ""}), "libx265",
                                         {"x265-params": "level-idc=4"}, 4096, 2176, {"fps_fraction": [30, 1]}, [])


def test_oom_recovery_splits_tiles(app, monkeypatch):
    src = app / "in.mp4"
    make_video.make(src, width=640, height=320, frames=12, audio=False)
    common = {"input": str(src), "gpus": [0], "mode": "sbs", "chunk_len": 6, "spatial_overlap": 16, **lossless()}
    reference, _ = run_job(app, common, job_id="ref")
    # every 320x320 eye (102400 px) "runs out of VRAM" above 60000 px
    monkeypatch.setenv("VSR_FAKE_OOM_PIXELS", "60000")
    out, state = run_job(app, common, job_id="oom")
    a, b = decode(reference), decode(out)
    assert len(a) == len(b) == 12
    diff = max(float(np.abs(x.astype(int) - y.astype(int)).mean()) for x, y in zip(a, b))
    assert diff < 2.0, diff
    assert state["resolved"]["max_tile_pixels"] <= 71680
    assert any("ran out of VRAM" in note for note in state["resolved"]["notes"])
    from vsrapp import vram

    limits = vram.tile_limits("RelayVSR_X4")
    assert limits and min(v["pixels"] for v in limits.values()) <= 71680


def test_vr_modes_require_full_sbs(app):
    from vsrapp import jobs, settings as job_settings

    src = app / "wide.mp4"
    make_video.make(src, width=320, height=180, frames=4, audio=False)
    store = jobs.JobStore()
    runner = jobs.JobRunner(store)  # not started: only enqueue validation
    for mode in ("sbs", "ar_roi"):
        with pytest.raises(ValueError, match="width = 2 x height"):
            runner.enqueue({"input": str(src), "gpus": [0], "mode": mode, **lossless()})
    assert runner.enqueue({"input": str(src), "gpus": [0], "mode": "2d", **lossless()})
    assert runner.enqueue({"input": str(src), "gpus": [0], "mode": "sbs", "allow_any_aspect": True, **lossless()})
    check = job_settings.check_input
    sbs = job_settings.normalize({"input": "x", "gpus": [0], "mode": "sbs"})
    check(sbs, {"width": 5760, "height": 2880})
    check(sbs, {"width": 4098, "height": 2048})  # within 1 %
    with pytest.raises(ValueError, match="half side-by-side"):
        check(sbs, {"width": 3840, "height": 1080})
    with pytest.raises(ValueError, match="top-bottom"):
        check(sbs, {"width": 1920, "height": 1920})


def test_short_video_is_split_across_gpus(app):
    from vsrapp.pipeline import resolve_chunk_len

    base = {"chunk_len": 0, "chunk_overlap": 4}
    src = {"width": 2048, "height": 2048, "frames": 40}
    assert resolve_chunk_len(base, src, 4096, 4096, 1) == 48  # 1 GPU: one chunk
    two = resolve_chunk_len(base, src, 4096, 4096, 2)
    assert two == 24 and 40 - (two - 4) > 0  # 2 GPUs: two chunks of 24 (20 + 4 overlap)
    assert resolve_chunk_len(base, {**src, "frames": 10000}, 4096, 4096, 2) == 48
    assert resolve_chunk_len({**base, "chunk_len": 30}, src, 4096, 4096, 2) == 30  # explicit value wins


def test_progress_moves_inside_a_chunk(app, monkeypatch):
    """One chunk only: the bar must move before the chunk is written (per-frame worker progress)."""
    from vsrapp import pipeline, settings as job_settings

    monkeypatch.setenv("VSR_FAKE_DELAY", "0.15")
    src = app / "one_chunk.mp4"
    make_video.make(src, width=64, height=64, frames=30, audio=False)
    s = job_settings.normalize({"input": str(src), "gpus": [0], "mode": "2d", "chunk_len": 30, **lossless()})
    reports = []
    outcome = pipeline.Pipeline("progress", s, {}, lambda st, p: reports.append(dict(p)),
                                threading.Event(), threading.Event()).run()
    assert outcome == "done"
    partial = [p for p in reports if p.get("frames_written") == 0 and 0 < p.get("frames_done", 0) < 30]
    assert partial, [(p.get("frames_done"), p.get("frames_written")) for p in reports]
    assert any(g.get("unit_pct") for p in partial for g in p["gpus"].values())
    assert reports[-1]["frames_done"] == 30


def test_output_height_sets_downscale(app):
    from vsrapp import layout, video_io

    assert layout.size_for_height(3400, 1700, 2160, 2) == (round(3400 / 2160, 4), 4320)
    assert layout.size_for_height(3400, 1700, 4000, 2) == (1.0, 8000)  # above native 3400: no downscale
    src = app / "h.mp4"
    make_video.make(src, width=256, height=128, frames=12, audio=False)
    out, state = run_job(app, {"input": str(src), "gpus": [0], "mode": "sbs", "chunk_len": 12, "output_height": 256,
                               "output_width": 7777, **lossless()})
    r = state["resolved"]
    assert r["input_downscale"] == 2.0  # 128 px x4 model = 512 native, 256 wanted
    assert (r["out_w"], r["out_h"]) == (512, 256)  # output_width is ignored when sizing by height
    info = video_io.probe(str(out))
    assert (info["width"], info["height"]) == (512, 256)
