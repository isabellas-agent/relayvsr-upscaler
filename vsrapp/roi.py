"""AR side-by-side ROI detection.

Port of ``get_boundary`` from vr2ar-converter-v3 ``test/extract-roi-videos.py``
(https://github.com/michael-mueller-git/vr2ar-converter-v3 @ 16511d40d98dcd2efe8a5676dafcf196d09f707b),
using the same fixed control mask (``assets/ar_control_mask.png``).  Instead of one pass over
the whole video, a :class:`RoiAccumulator` is fed the frames of one temporal chunk and returns
that chunk's union box per eye; the whole-video variant is the same accumulator over all frames.
"""

from pathlib import Path

import cv2
import numpy as np

MASK_PATH = Path(__file__).parent / "assets" / "ar_control_mask.png"
_mask = None


def control_mask():
    global _mask
    if _mask is None:
        _mask = cv2.imread(str(MASK_PATH), cv2.IMREAD_GRAYSCALE)
        if _mask is None:
            raise FileNotFoundError(MASK_PATH)
    return _mask


def choose_scale(width, downscale=0):
    if downscale:
        return downscale
    return 4 if width >= 6144 else 2


def get_boundary(small, mask_analysis, ow, oh):
    """Same algorithm as the original script; ``small`` is BGR or RGB (channel-max is symmetric)."""
    ah, aw = small.shape[:2]
    scaled_w, scaled_h = int(aw * 0.4), int(ah * 0.4)

    overlay_positions = {
        "left_top": (aw // 2 - int(0.4 * aw / 2) // 2, ah - int(0.4 * ah / 2)),
        "left_bottom": (aw // 2 - int(0.4 * aw / 2) // 2, 0),
        "right_top_left": (aw - int(0.4 * aw / 4), ah - int(0.4 * ah / 2)),
        "right_bottom_left": (aw - int(0.4 * aw / 4), 0),
        "right_top_right": (0, ah - int(0.4 * ah / 2)),
        "right_bottom_right": (0, 0),
    }

    def extract_region(frame, pos, a):
        w, h = scaled_w // (2 * a), scaled_h // 2
        x, y = pos
        return frame[y:y + h, x:x + w]

    left_top = extract_region(small, overlay_positions["left_top"], 1)
    left_bottom = extract_region(small, overlay_positions["left_bottom"], 1)
    right_top_left = extract_region(small, overlay_positions["right_top_left"], 2)
    right_bottom_left = extract_region(small, overlay_positions["right_bottom_left"], 2)
    right_top_right = extract_region(small, overlay_positions["right_top_right"], 2)
    right_bottom_right = extract_region(small, overlay_positions["right_bottom_right"], 2)

    left_half = np.vstack((left_top, left_bottom))
    right_top = np.hstack((right_top_left, right_top_right))
    right_bottom = np.hstack((right_bottom_left, right_bottom_right))
    right_half = np.vstack((right_top, right_bottom))

    full_scaled_mask = np.hstack((left_half, right_half))
    mask_full = cv2.resize(full_scaled_mask, (aw, ah), interpolation=cv2.INTER_LINEAR)

    bright = mask_full.max(axis=2) >= 128
    out = np.zeros_like(mask_analysis)
    out[bright & (mask_analysis == 255)] = 255

    k = max(2, int(5 * aw / ow + 0.5))
    kernel = np.ones((k, k), np.uint8)
    out_clean = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel)

    mid = aw // 2

    def get_rectangle(part):
        contours, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = np.vstack(contours)
            x, y, w, h = cv2.boundingRect(c)
            x0 = x * ow // aw
            y0 = y * oh // ah
            x1 = (x + w) * ow // aw + (1 if (x + w) * ow % aw else 0)
            y1 = (y + h) * oh // ah + (1 if (y + h) * oh % ah else 0)
            return [x0, y0, x1, y1]
        return None

    return {"left": get_rectangle(out_clean[:, :mid]), "right": get_rectangle(out_clean[:, mid:])}


class RoiAccumulator:
    """Union of detected boxes over the frames fed so far, in full-frame source coords."""

    def __init__(self, width, height, border=(5, 5, 5, 5), analysis_downscale=0, step=1):
        self.w, self.h = width, height
        self.border = border
        self.step = max(1, int(step))
        scale = choose_scale(width, analysis_downscale)
        self.aw, self.ah = max(1, width // scale), max(1, height // scale)
        self.mask = cv2.resize(control_mask(), (self.aw, self.ah))
        self.reset()

    def reset(self):
        self.area = {"left": [self.w // 2, self.h, 0, 0], "right": [self.w // 2, self.h, 0, 0]}
        self.found = {"left": False, "right": False}
        self.count = 0

    def add(self, frame):
        self.count += 1
        if (self.count - 1) % self.step:
            return
        small = cv2.resize(frame, (self.aw, self.ah), interpolation=cv2.INTER_AREA)
        boxes = get_boundary(small, self.mask, self.w, self.h)
        for eye, box in boxes.items():
            if box is None:
                continue
            area = self.area[eye]
            area[0], area[1] = min(area[0], box[0]), min(area[1], box[1])
            area[2], area[3] = max(area[2], box[2]), max(area[3], box[3])
            self.found[eye] = True

    def result(self):
        """{'left': [x0,y0,x1,y1] | None, 'right': ...} with border, clamped to each eye."""
        bl, bt, br, bb = self.border
        half = self.w // 2
        boxes = {}
        for eye in ("left", "right"):
            if not self.found[eye]:
                boxes[eye] = None
                continue
            x0, y0, x1, y1 = self.area[eye]
            offset = half if eye == "right" else 0
            x0, x1 = x0 + offset, x1 + offset
            lo, hi = (0, half) if eye == "left" else (half, self.w)
            box = [max(x0 - bl, lo), max(y0 - bt, 0), min(x1 + br, hi), min(y1 + bb, self.h)]
            boxes[eye] = box if box[2] > box[0] and box[3] > box[1] else None
        return boxes


def parse_border(value):
    if isinstance(value, (int, float)):
        values = [int(value)]
    elif isinstance(value, str):
        values = [int(part) for part in value.replace(",", " ").split()]
    else:
        values = [int(part) for part in value]
    if len(values) == 1:
        return tuple(values * 4)
    if len(values) == 4:
        return tuple(values)
    raise ValueError("ROI border needs 1 value or 4 values (left top right bottom)")
