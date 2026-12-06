"""Convert a BF16 Relay-VSR bundle to INT8 conv-rotation weights (comfy-kitchen format).

Same output as the plugin's ``convert_to_int8_convrot.py``: only the attention/FFN linear layers
in ``blocks.*`` are quantized (per-row INT8 + Hadamard group rotation, group 256); convolutions,
norms, biases, embeddings and ``proj_out`` keep full precision, Flash is copied unchanged.
Works for the 4x and the 2x bundle (files are found through their metadata, not their names).

The Wan backbone shrinks from ~9.4 GB to ~5 GB, which roughly halves weight VRAM (no offload)
or the per-block PCIe traffic (offload).  Runs on the CPU by default (~5-10 min, no VRAM).
"""

import json
import logging
import os
import shutil
import time
from pathlib import Path

log = logging.getLogger(__name__)

GROUP_SIZE = 256
QUANT_MODULES = (
    "attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0",
    "attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0",
    "ffn.net.0.proj", "ffn.net.2",
)
SUFFIX = "_INT8"
# relative error of the dequantized weight vs the original above which conversion fails
MAX_REL_ERROR = 0.08


def int8_name(name):
    return name + SUFFIX


def is_int8(wan_path):
    """True when the Wan file carries comfy-kitchen quantized modules (header read only)."""
    from safetensors import safe_open

    with safe_open(str(wan_path), framework="pt", device="cpu") as handle:
        return any(key.endswith(".comfy_quant") for key in handle.keys())


def _quantizable(name):
    if not name.startswith("blocks.") or not name.endswith(".weight"):
        return False
    module = name[: -len(".weight")]
    return any(module.endswith("." + suffix) for suffix in QUANT_MODULES)


def _quantize(tensor, name, device):
    import torch
    from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout

    if tensor.shape[-1] % GROUP_SIZE:
        raise ValueError(f"{name} input dim {tensor.shape[-1]} is not divisible by {GROUP_SIZE}")
    original = tensor.to(device)
    qdata, params = TensorWiseINT8Layout.quantize(
        original, is_weight=True, per_channel=True, convrot=True, convrot_groupsize=GROUP_SIZE,
    )
    restored = TensorWiseINT8Layout.dequantize(qdata, params).float()
    error = ((restored - original.float()).norm() / original.float().norm().clamp_min(1e-12)).item()
    conf = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": GROUP_SIZE}
    module = name[: -len(".weight")]
    return {
        name: qdata.to("cpu"),
        module + ".weight_scale": params.scale.to("cpu", dtype=torch.float32),
        module + ".comfy_quant": torch.tensor(list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8),
    }, error


def convert(src_dir, dst_dir, device="cpu", progress=None):
    tmp_dir = Path(dst_dir).with_name(Path(dst_dir).name + ".converting")
    try:
        return _convert(src_dir, dst_dir, device, progress)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def _convert(src_dir, dst_dir, device, progress):
    """Write ``dst_dir`` (Wan INT8 + copied Flash).  ``progress(done, total, text)`` is optional."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from .model.checkpoints import inspect_bundle

    info = inspect_bundle(src_dir)
    if info is None:
        raise FileNotFoundError(f"No Relay-VSR bundle in {src_dir}")
    if is_int8(info.wan_path):
        raise ValueError(f"{src_dir} is already INT8")
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    tmp_dir = dst_dir.with_name(dst_dir.name + ".converting")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True)
    log.info("INT8 conversion %s -> %s on %s (torch threads %d)", src_dir, dst_dir, device, torch.get_num_threads())

    started = time.time()
    quantized, worst = 0, (0.0, "")
    with safe_open(str(info.wan_path), framework="pt", device="cpu") as handle:
        metadata = dict(handle.metadata() or {})
        names = list(handle.keys())
        output = {}
        for index, name in enumerate(names, 1):
            if _quantizable(name):
                tensors, error = _quantize(handle.get_tensor(name), name, device)
                output.update(tensors)
                quantized += 1
                if error > worst[0]:
                    worst = (error, name)
                if error > MAX_REL_ERROR:
                    raise RuntimeError(f"{name}: INT8 relative error {error:.3f} > {MAX_REL_ERROR}")
            else:
                output[name] = handle.get_tensor(name)
            if progress and (index % 20 == 0 or index == len(names)):
                progress(index, len(names), f"read {index}/{len(names)} tensors, quantized {quantized}")
    if not quantized:
        raise RuntimeError("no quantizable layers found - is this a Relay-VSR Wan checkpoint?")
    log.info("quantized %d layers; worst relative weight error %.4f (%s)", quantized, worst[0], worst[1])

    wan_out = tmp_dir / f"{info.wan_path.stem}_int8_convrot.safetensors"
    save_file(output, str(wan_out), metadata=metadata)
    del output
    flash_out = tmp_dir / info.flash_path.name
    try:  # same filesystem: a hard link costs no space
        os.link(info.flash_path, flash_out)
    except OSError:
        shutil.copy2(info.flash_path, flash_out)
    size = wan_out.stat().st_size
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    tmp_dir.rename(dst_dir)
    seconds = time.time() - started
    log.info("INT8 conversion done: %s (%.2f GiB) in %.0f s", dst_dir, size / 2**30, seconds)
    return {"output": str(dst_dir), "wan_bytes": size, "layers": quantized,
            "worst_error": round(worst[0], 5), "seconds": round(seconds, 1)}
