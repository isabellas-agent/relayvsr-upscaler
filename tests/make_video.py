"""Synthetic test clips (moving gradient + optional AR markers) with an AAC tone."""

import sys
from pathlib import Path
from fractions import Fraction

import av
import cv2
import numpy as np


def pack_alpha(frame, alpha):
    """Inverse of roi.get_boundary's unpacking: write an alpha matte into the overlay corners."""
    ah, aw = alpha.shape
    lw, rw4, hh = int(aw * 0.4) // 2, int(aw * 0.4) // 4, int(ah * 0.4) // 2
    full = cv2.resize(alpha, (lw + 2 * rw4, 2 * hh), interpolation=cv2.INTER_NEAREST)
    left, right = full[:, :lw], full[:, lw:]
    pieces = [
        ((aw // 2 - int(0.4 * aw / 2) // 2, ah - int(0.4 * ah / 2)), left[:hh]),
        ((aw // 2 - int(0.4 * aw / 2) // 2, 0), left[hh:]),
        ((aw - int(0.4 * aw / 4), ah - int(0.4 * ah / 2)), right[:hh, :rw4]),
        ((aw - int(0.4 * aw / 4), 0), right[hh:, :rw4]),
        ((0, ah - int(0.4 * ah / 2)), right[:hh, rw4:]),
        ((0, 0), right[hh:, rw4:]),
    ]
    for (x, y), piece in pieces:
        h = min(piece.shape[0], ah - y)
        w = min(piece.shape[1], aw - x)
        frame[y:y + h, x:x + w] = piece[:h, :w, None]
    return frame


def make(path, width=320, height=160, frames=50, fps=25, audio=True, ar_markers=False):
    out = av.open(str(path), "w")
    video = out.add_stream("libx264", rate=fps)
    video.width, video.height, video.pix_fmt = width, height, "yuv420p"
    video.options = {"crf": "18", "preset": "ultrafast"}
    astream = out.add_stream("aac", rate=48000, layout="stereo") if audio else None
    if ar_markers:
        mask = cv2.resize(cv2.imread(str(Path(__file__).resolve().parent.parent / "vsrapp/assets/ar_control_mask.png"), cv2.IMREAD_GRAYSCALE), (width, height))
    samples = 0
    for i in range(frames):
        yy, xx = np.mgrid[0:height, 0:width]
        img = np.stack([(xx * 255 // width + i * 3) % 256, (yy * 255 // height) % 256,
                        np.full_like(xx, (i * 5) % 256)], -1).astype(np.uint8)
        if ar_markers:
            # fisheye content inside the control mask, packed alpha matte (moving box) in the corners
            img[mask != 255] = 0
            alpha = np.zeros((height, width), np.uint8)
            half = width // 2
            for x_off in (0, half):
                x0 = x_off + half // 4 + 2 * i
                alpha[height // 3: 2 * height // 3, x0: x0 + half // 3] = 255
            pack_alpha(img, alpha)
        frame = av.VideoFrame.from_ndarray(img, format="rgb24")
        for packet in video.encode(frame):
            out.mux(packet)
        if astream is not None:
            n = 48000 // fps
            t = (np.arange(n) + samples) / 48000
            tone = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
            aframe = av.AudioFrame.from_ndarray(np.stack([tone, tone]), format="fltp", layout="stereo")
            aframe.sample_rate = 48000
            aframe.pts = samples
            aframe.time_base = Fraction(1, 48000)
            samples += n
            for packet in astream.encode(aframe):
                out.mux(packet)
    for packet in video.encode(None):
        out.mux(packet)
    if astream is not None:
        for packet in astream.encode(None):
            out.mux(packet)
    out.close()


if __name__ == "__main__":
    make(sys.argv[1], ar_markers="--ar" in sys.argv)
