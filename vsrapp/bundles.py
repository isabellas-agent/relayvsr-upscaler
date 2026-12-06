"""Model bundle catalogue, discovery and download."""

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

from . import config

log = logging.getLogger(__name__)

# Known downloadable bundles: directory name -> (HF repo, files, native scale)
CATALOGUE = {
    "RelayVSR_X4": ("kopper/RelayVSR", ["wan.safetensors", "flash.safetensors"], 4),
    "RelayVSR_X2": ("lightx2v/RelayVSR_X2", ["wan_x2.safetensors", "flash_x2.safetensors"], 2),
}


@dataclass
class BundleSpec:
    """Numbers the planner needs, read from safetensors headers only (cheap)."""

    name: str
    scale: int
    wan_bytes: int
    flash_bytes: int
    wan_layers: int
    wan_dim: int
    wan_temporal_frames: int
    flash_depth: int
    flash_kv_dim: int

    @property
    def wan_stride(self):
        return 2 * (16 // self.scale)

    @property
    def latent_stride(self):
        return 16 // self.scale


_download_lock = threading.Lock()
_download_state = {}  # name -> {"status": ..., "error": ...}


def bundle_dir(name):
    return config.MODELS_DIR / name


def discover():
    """Return {name: info dict} for every bundle directory that holds a Wan/Flash pair."""
    from .model.checkpoints import inspect_bundle

    found = {}
    if config.MODELS_DIR.is_dir():
        for directory in sorted(config.MODELS_DIR.iterdir()):
            if directory.name.startswith(".") or directory.name.endswith(".converting"):
                continue
            try:
                info = inspect_bundle(directory)
            except Exception as error:  # mixed scales etc.
                log.warning("Skipping %s: %s", directory, error)
                continue
            if info is not None:
                found[directory.name] = {"name": directory.name, "scale": info.scale, "installed": True,
                                         "quant": _quant(info.wan_path),
                                         "wan_bytes": info.wan_path.stat().st_size}
    if config.FAKE_ENGINE:
        for name, (_, _, scale) in CATALOGUE.items():
            found.setdefault(name, {"name": name, "scale": scale, "installed": True, "fake": True, "quant": "bf16"})
    for name, (_, _, scale) in CATALOGUE.items():
        if name not in found:
            state = _download_state.get(name, {})
            found[name] = {
                "name": name,
                "scale": scale,
                "installed": False,
                "download": state.get("status"),
                "error": state.get("error"),
            }
    from .convert import int8_name

    for name, info in found.items():
        if info.get("installed") and info.get("quant") == "bf16" and not info.get("fake"):
            info["int8_variant"] = int8_name(name)
            info["int8_installed"] = int8_name(name) in found and found[int8_name(name)].get("installed", False)
    return found


_quant_cache = {}


def _quant(wan_path):
    """'int8' or 'bf16', cached per file (mtime) - discover() runs on every /api/system call."""
    from .convert import is_int8

    key = (str(wan_path), wan_path.stat().st_mtime_ns)
    if key not in _quant_cache:
        try:
            _quant_cache[key] = "int8" if is_int8(wan_path) else "bf16"
        except Exception as error:
            log.warning("cannot read %s: %s", wan_path, error)
            return "unknown"
    return _quant_cache[key]


def resolve(name):
    """BundleInfo for an installed bundle, raising a readable error otherwise."""
    from .model.checkpoints import inspect_bundle

    info = inspect_bundle(bundle_dir(name))
    if info is None:
        raise FileNotFoundError(f"Model bundle {name!r} is not installed under {config.MODELS_DIR}")
    return info


def ensure(name):
    """Make sure a bundle is present, downloading catalogue bundles when allowed."""
    try:
        return resolve(name)
    except FileNotFoundError:
        if name not in CATALOGUE or not config.AUTO_DOWNLOAD:
            raise
    download(name)
    return resolve(name)


def download(name):
    from huggingface_hub import hf_hub_download

    repo, files, _ = CATALOGUE[name]
    with _download_lock:
        _download_state[name] = {"status": "downloading"}
        try:
            target = bundle_dir(name)
            target.mkdir(parents=True, exist_ok=True)
            for filename in files:
                log.info("Downloading %s/%s", repo, filename)
                hf_hub_download(repo_id=repo, filename=filename, local_dir=str(target))
            _download_state[name] = {"status": "done"}
        except Exception as error:
            _download_state[name] = {"status": "failed", "error": str(error)}
            raise


def spec(name):
    """Read the dimensions that drive VRAM use without loading any tensor data."""
    from safetensors import safe_open

    from .model.checkpoints import checkpoint_config

    info = resolve(name)
    wan_config = checkpoint_config(info.wan_path, "wan", info.scale)
    with safe_open(str(info.wan_path), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        layers = len({key.split(".")[1] for key in keys if key.startswith("blocks.")})
        wan_dim = handle.get_slice("blocks.0.attn1.to_k.weight").get_shape()[0]
    with safe_open(str(info.flash_path), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        depth = len({key.split(".")[2] for key in keys if key.startswith("backbone.blocks.")})
        kv_dim = handle.get_slice("backbone.blocks.0.attention.key.weight").get_shape()[0]
    return BundleSpec(
        name=name,
        scale=info.scale,
        wan_bytes=info.wan_path.stat().st_size,
        flash_bytes=info.flash_path.stat().st_size,
        wan_layers=layers,
        wan_dim=int(wan_dim),
        wan_temporal_frames=int(wan_config.get("temporal_context_frames", 4)),
        flash_depth=depth,
        flash_kv_dim=int(kv_dim),
    )


def spec_dict(name):
    return json.loads(json.dumps(spec(name).__dict__))


def fake_spec(name):
    scale = CATALOGUE.get(name, (None, None, 4))[2]
    return BundleSpec(
        name=name, scale=scale, wan_bytes=9_400_000_000, flash_bytes=120_000_000, wan_layers=30,
        wan_dim=3072, wan_temporal_frames=4, flash_depth=10, flash_kv_dim=128,
    )


def spec_for(name):
    """spec(), or a synthetic spec in fake-engine mode when the weights are absent."""
    if config.FAKE_ENGINE:
        try:
            return spec(name)
        except Exception:
            return fake_spec(name)
    return spec(name)
