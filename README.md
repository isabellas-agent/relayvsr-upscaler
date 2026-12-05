# relayvsr-upscaler

A self-hosted web app (Docker) that upscales videos with [Relay-VSR](https://github.com/kopperx/RelayVSR)
(4× and 2× weights). It streams long videos with bounded RAM, spreads work over several GPUs, and
has special modes for VR side-by-side and AR side-by-side (ROI-only) videos.

The model code comes from [Comfyui-Relay-VSR](https://github.com/bbaudio-2025/Comfyui-Relay-VSR), with
ComfyUI removed (`vsrapp/model/`).

## Features

- **Web UI** (FastAPI and a plain JS SPA, no build step). Jobs keep running in the background, and the UI shows live state over a WebSocket.
- **Job queue** that runs one job at a time and survives container restarts:
  - **Pause** finishes the chunks in flight, closes the current output segment and stops the GPU workers, so all VRAM is freed.
  - **Resume** continues from the last segment and gives pixel-identical output.
  - **Abort** deletes the partial output.
  - Reorder queued jobs, and retry failed jobs from their last segment.
- **Streaming**:
  - The reader decodes sequentially into temporal chunks (`chunk_len`, crossfade `chunk_overlap`).
  - Peak RAM depends on the number of chunks in flight, not on video length.
  - Output is encoded in segments, then stream-copied into one MP4 together with the source audio.
- **Multi-GPU**:
  - One worker process per selected GPU, each with its own engine.
  - `(chunk, tile)` units go to the next free GPU.
  - Relay-VSR keeps no state between temporal chunks (`restore()` creates fresh seeded KV caches), so output does not depend on which GPU processed a chunk.
- **Auto tiling**: the spatial grid is sized from the **smallest VRAM among the selected GPUs**, using a VRAM model. VRAM grows with tile area, not with `chunk_len`. `chunk_len` is sized from host RAM.
- **Input modes**:
  - `2d`: the whole frame, with optional overlapping tiles.
  - `sbs`: a VR SBS video is split into the left and right eye. Nothing is blended across the center seam. Each eye can be tiled with overlap.
  - `ar_roi`: for AR SBS videos, only the passthrough ROI of each eye goes through the model, and the rest is a Lanczos resize of the original frame. The ROI is detected **per chunk** with the control-mask method from vr2ar-converter-v3 (or once per video). The upscaled ROI is pasted back sharp, with no feathering.
- **Input downscale ×N**, available in every mode, before the model runs.
- **Output presets**:
  - Default **Meta Quest 3 8K**: 8192 wide for SBS, 7680 for 2D. HEVC Main, level 6.1, 100 Mbit/s cap, `hvc1` tag.
  - Also Quest 6K, 4K UHD and native.
- **Encoder dropdown**: `auto`, `nvenc:<gpu>`, `libx265` or `libx264`. `auto` uses NVENC on any GPU that has it, even one not selected for upscaling.
- **Uploads, downloads and file manager**:
  - Uploads are chunked and resumable, so multi-GB files and reverse-proxy body-size limits are not a problem.
  - Downloads support HTTP Range.
  - The file manager shows disk usage and supports single and bulk delete. Files used by jobs are locked. Nothing is deleted automatically.

## Run

```bash
mkdir -p data models
docker compose up -d        # see docker-compose.yml
# open http://<host>:8000  (put it behind your reverse proxy; there is no auth; WebSockets must be allowed)
```

Requirements:

- NVIDIA Container Toolkit.
- An NVIDIA driver **>= 570** for the default `cu128` image. For newer drivers you can build with
  `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu132 --build-arg TORCH_VERSION=2.15.0`.
- The `video` driver capability (set in the compose file), which NVENC needs.

Model weights are downloaded from Hugging Face into `/models` when a job first needs them, or when you click
"Download weights" in the UI:

| Bundle | Source | Files |
| --- | --- | --- |
| `RelayVSR_X4` | `kopper/RelayVSR` | `wan.safetensors`, `flash.safetensors` |
| `RelayVSR_X2` | `lightx2v/RelayVSR_X2` | `wan_x2.safetensors`, `flash_x2.safetensors` |

### Volumes and environment

| Path / variable | Purpose |
| --- | --- |
| `/data/uploads`, `/data/outputs` | uploaded inputs and finished videos (persistent) |
| `/data/jobs`, `/data/jobs.sqlite3` | job state, logs, previews and resumable segments |
| `/models` | weight bundles |
| `/dev/shm/relayvsr` (`VSR_SCRATCH_DIR`) | chunk exchange with the GPU workers. Set `shm_size` large enough |
| `VSR_RAM_BUDGET_GB` (20) | host RAM for in-flight chunk buffers. Drives auto `chunk_len` |
| `VSR_VRAM_MARGIN_GB` (3) | VRAM kept free per GPU |
| `VSR_SEGMENT_FRAMES` (600) | frames per output segment. This is the resume granularity |

## VRAM calibration (recommended once per GPU type)

Auto tiling starts from an analytic estimate. For the 4× weights this is about 27 GB per megapixel of model-input tile, mostly the Wan KV cache. Measure the real numbers on your cards:

```bash
docker exec -it relayvsr python -m vsrapp bench --gpu 1 --model RelayVSR_X4
```

This writes `/data/vram_calibration.json`, and auto tiling uses it from then on. If a job still runs out of memory, set
the grid manually (Advanced → grid cols/rows) or raise the input downscale.

## CLI

```bash
python -m vsrapp upscale /data/uploads/clip.mp4 --gpus 0 1 --mode sbs --preset quest3_8k
python -m vsrapp gpus
python -m vsrapp download RelayVSR_X2
```

## Development (no GPU needed)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
python -m pytest -q tests                      # uses the bicubic fake engine
VSR_FAKE_ENGINE=1 VSR_DATA_DIR=./data VSR_MODELS_DIR=./models VSR_SCRATCH_DIR=./scratch python -m vsrapp serve
```

With `VSR_FAKE_ENGINE=1`, the model is replaced by a bicubic upscaler, and two fake GPUs are listed if `nvidia-smi`
is missing.

## How it works

```
reader thread ── chunk k (chunk_len frames, memmap in /dev/shm)
   │  (AR: ROI per chunk)          plan regions × tiles
   └─► task queue ──► GPU worker 0 ┐  crop → downscale → Relay-VSR → resize to output scale
                  └─► GPU worker n ┘  (on the GPU) → tile memmap
assembler ◄── chunk complete ── stitch tiles (linear blend), paste regions (SBS split / AR background),
          temporal crossfade with previous chunk tail ──► encoder thread ──► seg_00000.mp4 …
finalize: stream-copy segments + source audio ─► outputs/<name>.mp4
```

## License

Apache-2.0. Vendored and derived code:

- `vsrapp/model/`: from Comfyui-Relay-VSR (Apache-2.0), which ports RelayVSR and LightX2V (Apache-2.0).
- `vsrapp/roi.py` and `vsrapp/assets/ar_control_mask.png`: from vr2ar-converter-v3 (`test/extract-roi-videos.py`, `test/mask.png`).

Model weights are not included. They are governed by their own terms on Hugging Face.
