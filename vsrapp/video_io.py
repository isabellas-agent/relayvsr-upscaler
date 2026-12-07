"""Streaming video decode, segmented encode and final mux (PyAV only, no ffmpeg CLI)."""

import io
import logging
import math
import queue
import threading
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

log = logging.getLogger(__name__)

# Audio codecs MP4 can carry untouched.
MP4_AUDIO_COPY = {"aac", "mp3", "ac3", "eac3", "alac", "opus", "flac"}


def probe(path):
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("Input has no video stream")
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate or Fraction(30)
        frames = stream.frames
        if not frames and stream.duration and stream.time_base:
            frames = int(round(float(stream.duration * stream.time_base) * float(rate)))
        if not frames and container.duration:
            frames = int(round(container.duration / av.time_base * float(rate)))
        width, height = stream.codec_context.width, stream.codec_context.height
        rotation = 0
        # Decode one frame for the real (rotation-aware) size.
        for frame in container.decode(stream):
            rotation = _rotation_quadrant(frame)
            break
        if rotation % 2:
            width, height = height, width
        audio = container.streams.audio[0] if container.streams.audio else None
        return {
            "width": width,
            "height": height,
            "fps": float(rate),
            "fps_fraction": [rate.numerator, rate.denominator],
            "frames": int(frames or 0),
            "codec": stream.codec_context.name,
            "duration": (container.duration / av.time_base) if container.duration else None,
            "audio": audio.codec_context.name if audio else None,
        }


def _rotation_quadrant(frame):
    rotation = getattr(frame, "rotation", 0) or 0
    return int(round(rotation // 90)) % 4


class FrameReader:
    """Sequential decoder yielding HWC uint8 RGB frames; never holds more than one frame."""

    def __init__(self, path):
        self.container = av.open(str(path))
        self.stream = self.container.streams.video[0]
        self.stream.thread_type = "AUTO"
        self._frames = self.container.decode(self.stream)

    def __iter__(self):
        for frame in self._frames:
            pixels = frame.to_ndarray(format="rgb24")
            quadrant = _rotation_quadrant(frame)
            if quadrant:
                pixels = np.ascontiguousarray(np.rot90(pixels, k=quadrant, axes=(0, 1)))
            yield pixels

    def close(self):
        self.container.close()


# ----------------------------------------------------------------------------- encoding

# Max luma samples per picture (MaxLumaPs) per level.  HEVC: ITU-T H.265 table A.8; H.264:
# MaxFS (macroblocks) x 256 from H.264 table A-1.  Width and height are each limited to
# sqrt(8 * MaxLumaPs) as well.  Encoders refuse to open when the frame exceeds the level
# ("picture dimensions are out of range for specified level").
HEVC_LEVEL_PIXELS = {
    "4": 2228224, "4.1": 2228224, "5": 8912896, "5.1": 8912896, "5.2": 8912896,
    "6": 35651584, "6.1": 35651584, "6.2": 35651584,
}
H264_LEVEL_PIXELS = {
    "4": 8192 * 256, "4.1": 8192 * 256, "4.2": 8704 * 256, "5": 22080 * 256, "5.1": 36864 * 256,
    "5.2": 36864 * 256, "6": 139264 * 256, "6.1": 139264 * 256, "6.2": 139264 * 256,
}


def level_limit(codec, level):
    """(max pixels, max side) for a codec level; None when there is no (known) level."""
    level = str(level or "").strip()
    if not level:
        return None
    if level.endswith(".0"):
        level = level[:-2]
    table = HEVC_LEVEL_PIXELS if codec == "hevc" else H264_LEVEL_PIXELS
    pixels = table.get(level)
    if pixels is None:
        return None
    return pixels, int(math.sqrt(8 * pixels))


def fit_level(codec, level, width, height):
    """Largest even (width, height) with the same aspect ratio that the codec level allows."""
    limit = level_limit(codec, level)
    if limit is None:
        return width, height
    max_pixels, max_side = limit
    if width * height <= max_pixels and max(width, height) <= max_side:
        return width, height
    aspect = height / width
    w = width
    w = min(w, int(math.sqrt(max_pixels / aspect)), max_side, int(max_side / aspect))
    w -= w % 2
    while w > 2:
        h = max(2, int(round(w * aspect / 2.0)) * 2)
        if w * h <= max_pixels and h <= max_side:
            return w, h
        w -= 2
    return width, height


def check_encoder(codec, options, width, height, fps_fraction):
    """Open the encoder with the job's settings and encode one black frame, in memory.

    Runs before any GPU work so a bad combination (frame too big for the level, NVENC not
    usable, unknown option) fails the job in seconds instead of after the first chunk.
    """
    options = dict(options)
    if codec in ("libx265", "libx264"):
        options["preset"] = "ultrafast"  # level / size checks do not depend on the preset
    buffer = io.BytesIO()
    try:
        with av.open(buffer, mode="w", format="mp4") as output:
            stream = output.add_stream(codec, rate=Fraction(*fps_fraction))
            stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
            stream.options = options
            frame = av.VideoFrame(width, height, "yuv420p")
            for plane in frame.planes:
                plane.update(bytes(plane.buffer_size))
            frame.pts = 0
            for packet in stream.encode(frame):
                output.mux(packet)
            for packet in stream.encode(None):
                output.mux(packet)
    except Exception as error:
        log.error("encoder check failed: %s %dx%d options %s: %s", codec, width, height, options, error)
        raise ValueError(
            f"the encoder {codec} refuses {width}x{height} with options {options}: {error}. "
            "The container log has the encoder's own message (e.g. 'x265 [error]: ...'). Typical causes: the "
            "frame is too large for the selected level, or NVENC is not usable on this GPU/driver."
        ) from error
    log.info("encoder check ok: %s %dx%d, options %s", codec, width, height, options)


def encoder_options(settings, gpu_index=None):
    """(codec name, options dict) for the job's codec / encoder selection."""
    codec = settings["codec"]
    crf = int(settings["crf"])
    maxrate = float(settings.get("maxrate_mbps") or 0)
    level = settings.get("level") or ""
    if gpu_index is not None:
        name = "hevc_nvenc" if codec == "hevc" else "h264_nvenc"
        options = {
            "gpu": str(gpu_index),
            "preset": settings.get("nvenc_preset", "p5"),
            "rc": "vbr",
            "cq": str(min(51, crf + 1)),
            "b": "0",
        }
        if codec == "hevc":
            options["profile"] = "main"
        if maxrate:
            options["maxrate"] = f"{int(maxrate)}M"
            options["bufsize"] = f"{int(maxrate * 2)}M"
        if level:
            options["level"] = level
        return name, options
    if codec == "hevc":
        params = ["log-level=warning"]  # x265 explains failures on stderr (docker logs)
        if maxrate:
            params += [f"vbv-maxrate={int(maxrate * 1000)}", f"vbv-bufsize={int(maxrate * 2000)}"]
        if level:
            params.append(f"level-idc={level}")
        return "libx265", {
            "crf": str(crf),
            "preset": settings.get("x_preset", "medium"),
            "x265-params": ":".join(params),
        }
    options = {"crf": str(crf), "preset": settings.get("x_preset", "medium")}
    if maxrate:
        options.update({"maxrate": f"{int(maxrate)}M", "bufsize": f"{int(maxrate * 2)}M"})
    if level:
        options["level"] = level
    return "libx264", options


class SegmentWriter:
    """Encodes frames into numbered MP4 segments on a background thread.

    Each segment is an independent, closed-GOP file; :func:`finalize` concatenates them and adds
    the source audio.  ``close_segment()`` is what makes pause/resume and crash recovery cheap.
    """

    def __init__(self, directory, width, height, fps_fraction, codec, options, first_index=0, queue_depth=6):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.width, self.height = width, height
        self.rate = Fraction(*fps_fraction)
        self.codec, self.options = codec, options
        self.index = first_index
        self.frames_in_segment = 0
        self._queue = queue.Queue(maxsize=queue_depth)
        self._error = None
        self._output = None
        self._stream = None
        self._closed_segments = []
        self._thread = threading.Thread(target=self._run, name="encoder", daemon=True)
        self._thread.start()

    # --- producer side
    def write(self, frame):
        self._put(("frame", frame))

    def close_segment(self):
        """Close the current segment; returns its file name (None if it was empty)."""
        done = threading.Event()
        holder = {}
        self._put(("close", (done, holder)))
        while not done.wait(0.2):
            self._raise()
        self._raise()
        return holder.get("name")

    def finish(self):
        name = self.close_segment()
        self._put(None)
        self._thread.join()
        self._raise()
        return name

    def abort(self):
        try:
            self._queue.put(None, timeout=5)
        except queue.Full:
            pass
        self._thread.join(timeout=30)

    def _put(self, item):
        while True:
            self._raise()
            if not self._thread.is_alive():
                raise RuntimeError("encoder thread stopped")
            try:
                self._queue.put(item, timeout=0.2)
                return
            except queue.Full:
                continue

    def _raise(self):
        if self._error is not None:
            raise RuntimeError(f"video encoding failed: {self._error}") from self._error

    # --- encoder thread
    def segment_name(self, index):
        return f"seg_{index:05d}.mp4"

    def _open(self):
        path = self.directory / self.segment_name(self.index)
        self._output = av.open(str(path), mode="w", format="mp4")
        stream = self._output.add_stream(self.codec, rate=self.rate)
        stream.width, stream.height, stream.pix_fmt = self.width, self.height, "yuv420p"
        stream.options = dict(self.options)
        self._time_base = Fraction(self.rate.denominator, self.rate.numerator)
        stream.time_base = self._time_base  # the muxer may change stream.time_base later
        self._stream = stream
        self._pts = 0
        log.info("encoder: segment %s, %s %dx%d @ %s fps, options %s", path.name, self.codec, self.width,
                 self.height, float(self.rate), self.options)

    def _close(self):
        if self._output is None:
            return None
        for packet in self._stream.encode(None):
            self._output.mux(packet)
        self._output.close()
        name = self.segment_name(self.index)
        log.info("encoder: segment %s closed (%d frames)", name, self.frames_in_segment)
        self._output = None
        self.index += 1
        self.frames_in_segment = 0
        return name

    def _run(self):
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                kind, payload = item
                if kind == "close":
                    done, holder = payload
                    try:
                        holder["name"] = self._close()
                    finally:
                        done.set()
                    continue
                if self._output is None:
                    self._open()
                frame = av.VideoFrame.from_ndarray(payload, format="rgb24").reformat(format="yuv420p")
                frame.pts = self._pts
                frame.time_base = self._time_base
                self._pts += 1
                for packet in self._stream.encode(frame):
                    self._output.mux(packet)
                self.frames_in_segment += 1
        except BaseException as error:  # surfaced to the producer through _raise()
            log.exception("encoder %s failed (segment %d, %dx%d, options %s)", self.codec, self.index,
                          self.width, self.height, self.options)
            self._error = error
        finally:
            if self._output is not None:
                try:
                    self._output.close()
                except Exception:
                    pass


def finalize(segment_paths, source, output_path, hvc1=True):
    """Concatenate segments (stream copy) and add the source's first audio track."""
    output_path = Path(output_path)
    tmp = output_path.with_name(output_path.name + ".part")
    inputs = [av.open(str(path)) for path in segment_paths]
    src = av.open(str(source))
    try:
        out = av.open(str(tmp), mode="w", format="mp4", options={"movflags": "+faststart"})
        template = inputs[0].streams.video[0]
        vout = out.add_stream_from_template(template)
        if hvc1 and template.codec_context.name == "hevc":
            vout.codec_tag = "hvc1"

        audio_in = src.streams.audio[0] if src.streams.audio else None
        aout = transcoder = resampler = None
        rate = 48000
        if audio_in is not None:
            log.info("audio: %s %s Hz -> %s", audio_in.codec_context.name, audio_in.codec_context.sample_rate,
                     "copy" if audio_in.codec_context.name in MP4_AUDIO_COPY else "aac")
            if audio_in.codec_context.name in MP4_AUDIO_COPY:
                aout = out.add_stream_from_template(audio_in)
            else:
                rate = audio_in.codec_context.sample_rate or 48000
                layout = "mono" if audio_in.codec_context.layout.nb_channels == 1 else "stereo"
                aout = out.add_stream("aac", rate=rate, layout=layout)
                transcoder = True
                resampler = av.AudioResampler(format="fltp", layout=layout, rate=rate)

        def video_packets():
            offset = 0
            for container in inputs:
                stream = container.streams.video[0]
                last = 0
                for packet in container.demux(stream):
                    if packet.dts is None:
                        continue
                    shift = int(offset / stream.time_base) if offset else 0
                    packet.pts = (packet.pts or 0) + shift
                    packet.dts += shift
                    last = max(last, float((packet.pts + (packet.duration or 0)) * stream.time_base))
                    packet.stream = vout
                    yield float(packet.dts * stream.time_base), packet
                offset = last

        def audio_packets():
            if audio_in is None:
                return
            if not transcoder:
                for packet in src.demux(audio_in):
                    if packet.dts is None:
                        continue
                    packet.stream = aout
                    yield float(packet.dts * audio_in.time_base), packet
                return
            samples = 0
            for packet in src.demux(audio_in):
                for frame in packet.decode():
                    for resampled in resampler.resample(frame):
                        resampled.pts = samples
                        resampled.time_base = Fraction(1, rate)
                        samples += resampled.samples
                        for out_packet in aout.encode(resampled):
                            yield samples / rate, out_packet
            for out_packet in aout.encode(None):
                yield samples / rate, out_packet

        # Interleave by timestamp so players can stream the file.
        video_iter, audio_iter = video_packets(), audio_packets()
        v = next(video_iter, None)
        a = next(audio_iter, None)
        video_end = None
        while v is not None or a is not None:
            if a is None or (v is not None and v[0] <= a[0]):
                out.mux(v[1])
                video_end = v[0]
                v = next(video_iter, None)
            else:
                if video_end is not None and v is None and a[0] > video_end + 1.0:
                    break  # drop audio beyond the video's end
                out.mux(a[1])
                a = next(audio_iter, None)
        out.close()
    finally:
        for container in inputs:
            container.close()
        src.close()
    tmp.replace(output_path)
    return output_path
