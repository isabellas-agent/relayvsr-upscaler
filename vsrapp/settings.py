"""Job settings: defaults, output presets and validation."""

import copy

MODES = ("2d", "sbs", "ar_roi")
CODECS = ("hevc", "h264")

PRESETS = {
    "quest3_8k": {
        "label": "Meta Quest 3 - 8K HEVC (default)",
        "description": "SBS/AR: 8192 wide (8192x4096 for 2:1), 2D: 7680 wide. HEVC Main 8-bit, "
        "level 6.1 (8K60), max 100 Mbit/s, MP4 with hvc1 tag.",
        "output_width": {"2d": 7680, "sbs": 8192, "ar_roi": 8192},
        "codec": "hevc",
        "crf": 18,
        "maxrate_mbps": 100,
        "level": "6.1",
    },
    "quest3_6k": {
        "label": "Meta Quest 3 - 6K HEVC",
        "description": "SBS/AR: 6144 wide, 2D: 5760 wide. HEVC, level 6.1, max 80 Mbit/s.",
        "output_width": {"2d": 5760, "sbs": 6144, "ar_roi": 6144},
        "codec": "hevc",
        "crf": 18,
        "maxrate_mbps": 80,
        "level": "6.1",
    },
    "uhd_2d": {
        "label": "4K UHD 2D - HEVC",
        "description": "3840 wide, HEVC, level 5.1.",
        "output_width": {"2d": 3840, "sbs": 3840, "ar_roi": 3840},
        "codec": "hevc",
        "crf": 18,
        "maxrate_mbps": 60,
        "level": "5.1",
    },
    "native": {
        "label": "Native model scale",
        "description": "Output = input / downscale x model scale (e.g. 4x). Check codec limits (HEVC <= 8192).",
        "output_width": {"2d": 0, "sbs": 0, "ar_roi": 0},
        "codec": "hevc",
        "crf": 18,
        "maxrate_mbps": 0,
        "level": "",
    },
}

DEFAULTS = {
    "input": "",
    "mode": "2d",
    "model": "RelayVSR_X4",
    "gpus": [],
    "preset": "quest3_8k",
    "input_downscale": 1.0,
    "output_height": 0,  # > 0: size the job by the final height; input_downscale and output_width follow from it
    # filled from the preset unless set explicitly
    "output_width": None,
    "codec": None,
    "crf": None,
    "maxrate_mbps": None,
    "level": None,
    "encoder": "auto",  # auto | nvenc:<gpu index> | libx265 (libx264 for h264)
    "x_preset": "medium",
    "nvenc_preset": "p5",
    "chunk_len": 0,  # 0 = auto (host RAM)
    "chunk_overlap": 4,
    "grid_cols": 0,  # 0 = auto (smallest selected VRAM)
    "grid_rows": 0,
    "spatial_overlap": 64,
    "seed": 0,
    "offload": "auto",  # auto | on | off (auto: off on >= 32 GB cards)
    "roi_per_chunk": True,
    "roi_border": [5, 5, 5, 5],
    "roi_analysis_downscale": 0,
    "roi_step": 1,
    # VR modes expect full side-by-side (width = 2 x height); set to accept any aspect ratio
    "allow_any_aspect": False,
}

SBS_TOLERANCE = 0.01  # 1 % (rounding, odd crop sizes)


def check_input(settings, src):
    """Reject inputs that do not look like the selected format (raises ValueError).

    VR SBS / AR ROI split the frame in the middle into two eyes, so the source must be full
    side-by-side: width = 2 x height.  Anything else (2D, half-SBS, top-bottom) would be cut wrongly."""
    if settings["mode"] not in ("sbs", "ar_roi") or settings.get("allow_any_aspect"):
        return
    width, height = int(src["width"]), int(src["height"])
    if not width or not height or abs(width - 2 * height) > SBS_TOLERANCE * 2 * height:
        label = "VR SBS" if settings["mode"] == "sbs" else "AR ROI (SBS)"
        hint = ""
        if width and height:
            ratio = width / height
            if abs(ratio - 32 / 9) < 0.05:
                hint = " It looks like half side-by-side (32:9); only full SBS (2:1) is supported."
            elif abs(ratio - 1) < 0.02:
                hint = " It is square - probably top-bottom (over/under) or a single eye, not side-by-side."
            elif ratio < 1.95:
                hint = " It looks like a normal (2D) video - choose mode 2D."
        raise ValueError(
            f"{label} needs a full side-by-side video (width = 2 x height), but the input is {width}x{height} "
            f"(2 x height = {2 * height}).{hint} To process it anyway, tick 'Accept any aspect ratio' (Advanced).")


def normalize(raw):
    """Merge defaults + preset, validate, return a clean settings dict (raises ValueError)."""
    s = copy.deepcopy(DEFAULTS)
    s.update({key: value for key, value in (raw or {}).items() if key in DEFAULTS and value is not None})
    if s["mode"] not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    preset = PRESETS.get(s["preset"])
    if preset is None:
        raise ValueError(f"unknown preset {s['preset']!r}")
    if s["output_width"] is None:
        s["output_width"] = preset["output_width"][s["mode"]]
    for key in ("codec", "crf", "maxrate_mbps", "level"):
        if s[key] is None:
            s[key] = preset[key]
    if s["codec"] not in CODECS:
        raise ValueError(f"codec must be one of {CODECS}")
    if not s["input"]:
        raise ValueError("input file is required")
    if not s["gpus"]:
        raise ValueError("select at least one GPU")
    s["gpus"] = sorted({int(index) for index in s["gpus"]})
    s["input_downscale"] = float(s["input_downscale"])
    if not 1.0 <= s["input_downscale"] <= 16:
        raise ValueError("input_downscale must be between 1.0 and 16")
    s["output_height"] = int(s["output_height"] or 0)
    if s["output_height"] and not 64 <= s["output_height"] <= 16384:
        raise ValueError("output_height must be 0 (off) or 64..16384")
    s["output_width"] = int(s["output_width"] or 0)
    if s["output_width"] and not 64 <= s["output_width"] <= 16384:
        raise ValueError("output_width must be 0 (native) or 64..16384")
    s["crf"] = int(s["crf"])
    s["maxrate_mbps"] = float(s["maxrate_mbps"] or 0)
    s["chunk_len"] = int(s["chunk_len"] or 0)
    s["chunk_overlap"] = max(0, int(s["chunk_overlap"]))
    if s["chunk_len"] and not 2 <= s["chunk_len"] <= 256:
        raise ValueError("chunk_len must be 0 (auto) or 2..256")
    if s["chunk_len"] and s["chunk_overlap"] >= s["chunk_len"]:
        raise ValueError("chunk_overlap must be smaller than chunk_len")
    s["grid_cols"] = max(0, int(s["grid_cols"] or 0))
    s["grid_rows"] = max(0, int(s["grid_rows"] or 0))
    s["spatial_overlap"] = max(0, int(s["spatial_overlap"]))
    s["seed"] = int(s["seed"])
    if s["offload"] not in ("auto", "on", "off"):
        raise ValueError("offload must be auto, on or off")
    encoder = str(s["encoder"])
    if not (encoder in ("auto", "libx265", "libx264") or encoder.startswith("nvenc:")):
        raise ValueError("encoder must be auto, nvenc:<gpu>, libx265 or libx264")
    if encoder.startswith("nvenc:"):
        int(encoder.split(":", 1)[1])
    from .roi import parse_border

    s["roi_border"] = list(parse_border(s["roi_border"]))
    s["roi_step"] = max(1, int(s["roi_step"]))
    s["roi_analysis_downscale"] = max(0, int(s["roi_analysis_downscale"]))
    s["roi_per_chunk"] = bool(s["roi_per_chunk"])
    s["allow_any_aspect"] = bool(s["allow_any_aspect"])
    return s


def presets_public():
    return {name: {k: v for k, v in preset.items()} for name, preset in PRESETS.items()}
