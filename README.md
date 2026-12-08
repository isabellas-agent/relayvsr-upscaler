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
- **Auto tiling**: the spatial grid is sized from the **smallest VRAM among the selected GPUs**, using a VRAM model. VRAM grows with tile area, not with `chunk_len`. `chunk_len` is sized from host RAM, and with several GPUs a short video is cut into at least one chunk per GPU (e.g. 40 frames on 2 GPUs: 2 chunks of 24 with 4 frames overlap), because GPUs share the work by chunk and by tile.
- **Input modes**:
  - `2d`: the whole frame, with optional overlapping tiles.
  - `sbs`: a VR SBS video is split into the left and right eye. Nothing is blended across the center seam. Each eye can be tiled with overlap.
  - Both VR modes require full side-by-side input (width = 2 × height, 1 % tolerance). Anything else (2D, half-SBS 32:9, top-bottom) is refused when the job is queued, and the job form only offers the VR modes for side-by-side files. Advanced → *Accept any aspect ratio* overrides this.
  - `ar_roi`: for AR SBS videos, only the passthrough ROI of each eye goes through the model, and the rest is a Lanczos resize of the original frame. The ROI is detected **per chunk** with the control-mask method from vr2ar-converter-v3 (or once per video). The upscaled ROI is pasted back sharp, with no feathering.
- **Input downscale ×N**, available in every mode, before the model runs.
- **Output presets**:
  - Default **Meta Quest 3 8K**: 8192 wide for SBS, 7680 for 2D. HEVC Main, level 6.1, 100 Mbit/s cap, `hvc1` tag.
  - Also Quest 6K, 4K UHD and native.
- **Encoder dropdown**: `auto`, `nvenc:<gpu>`, `libx265` or `libx264`. `auto` uses NVENC on any GPU that has it, even one not selected for upscaling.
- **Uploads, downloads and file manager**:
  - Uploads are chunked and resumable, so multi-GB files and reverse-proxy body-size limits are not a problem.
  - The New job form has only an **Upload video** button (no list of all uploads). A file with the same name and byte size as one on the server is not uploaded again; a different file with the same name is stored as `name_1.ext`. Earlier uploads: Files tab → **New job**.
  - **Input downscale ÷** divides width and height before the model upscales: 2.0 = 50 %, 4.0 = 25 %; the form shows the resulting size.
  - **Size by**: give either the input downscale or the **output height** you want (one field at a time). With a height, the downscale is source height × model scale ÷ height and the output width follows the aspect ratio, so the model produces that height directly (e.g. 3400×1700 SBS, ×2 model, 2160 → ÷ 1.574, 4320×2160). A height above the model's native output keeps downscale 1 and resizes up at the end. API/CLI: `output_height` / `--output-height`.
  - Downloads support HTTP Range.
  - The file manager shows disk usage and supports single and bulk delete. Files used by jobs are locked. Nothing is deleted automatically.
- **GPUs tab**: live usage of every GPU from `nvidia-smi` every 2 s: load %, VRAM, temperature, power, SM clock, NVENC/NVDEC load, PCIe link, the processes using each GPU, and charts of load and VRAM for the last 10 minutes. It also shows host CPU, RAM and scratch space (`/dev/shm`) and which GPUs the running job uses. Sampling runs only while the page is open (it stops 60 s after the last request). The same data is at `GET /api/gpus/usage`.
- **Updates reach the browser**: the web files are served with `Cache-Control: no-cache`, and `index.html` loads `app.js` / `style.css` with a content hash in the URL, so a reload after pulling a new image never runs an old script.
- **Progress per frame**: GPU workers report how far they are inside a chunk, so the progress bar, fps and ETA move while a chunk is being upscaled, not only when it has been written. The running-job card shows the frames upscaled, the frames already encoded, and each GPU's current unit in %.
- **Benchmark & models tab**: GPU benchmark (peak VRAM and fps per tile size), VRAM calibration (view, edit, reset), model download and INT8 conversion.
- **INT8 weights** (optional): BF16 bundles can be converted to INT8 conv-rotation weights, which roughly halves the Wan weights (9.4 → ~5 GB).
- **Logging to stdout** from every process (server, GPU workers, benchmark/conversion tasks), so `docker logs relayvsr` shows the whole story. The same log is in the web UI (Logs tab, per-job and per-task logs) with copy and download buttons.
- **Automatic out-of-VRAM recovery:** tiles are split and later chunks planned smaller; the benchmark finds the largest tile that runs by bisection.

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
| `VSR_LOG_LEVEL` (INFO) | `DEBUG` adds per-unit tile details and per-chunk ROI boxes |

## Benchmark and VRAM calibration (recommended once per GPU type and model)

Auto tiling starts from an analytic estimate. For the 4× weights this is about 27 GB per megapixel of model-input tile,
mostly the Wan KV cache. Measure the real numbers in the web UI: **Benchmark & models → Run benchmark** (pick the GPU,
model, offload and tile sizes). The benchmark loads the model on that GPU in a separate process, runs random tiles of
increasing size, and shows peak VRAM, fps and whether the output is finite for each size. With "Save as calibration"
the fitted line is stored in `/data/vram_calibration.json` and auto tiling uses it from then on. The
calibration table shows each model's current numbers and the resulting max tile per GPU, and lets you edit them by
hand or reset to the estimate.

Only one GPU task runs at a time. It is refused while a job runs (pause the job first, which frees the VRAM), and
queued jobs wait until it finishes. The same benchmark is available on the command line:

```bash
docker exec -it relayvsr python -m vsrapp bench --gpu 1 --model RelayVSR_X4 [--sizes 256 512 768] [--no-save]
```

### Out of VRAM is handled automatically

- **Benchmark:** a size that runs out of VRAM does not end the run. Sizes between the largest one that worked and
  the smallest one that failed are bisected (up to 4 extra runs) to find the real maximum. If even the first size
  fails, smaller ones are tried (×0.7 down to 128 px). If only one size worked, a smaller one is added so a line can
  be fitted. The largest size that ran is saved as a **hard tile limit** for GPUs of that size (e.g. `64GB:resident`).
  Auto tiling never plans tiles above that limit, even when the fitted line would allow more.
- **Jobs:** when a GPU worker runs out of VRAM on a tile, it frees the memory and redoes that tile as a grid of
  smaller overlapping sub-tiles (70 % of the failed area, repeated down to 160² px). The sub-tiles are blended with the
  same ramps as normal tiles. The pipeline then plans all later chunks with the smaller tiles and stores the limit for
  later jobs. The job page shows a note and the number of recoveries. A worker that runs out of VRAM while loading
  the weights retries with weight offload. The number of frames per chunk does not change VRAM for Relay-VSR
  (fixed-size KV caches), so tile size is what gets reduced.

If even 160² px tiles do not fit, the job fails with a hint (weight offload on, INT8 model, or a larger input downscale).

### Output size vs. codec level

HEVC/H.264 levels cap the picture size (level 6.1: 35.6 MP, e.g. 8192×4096) and the pixels per second (level 6.1:
about 2.14 G/s, so 8192×4096 up to 60 fps; at 90 fps the limit is 6880×3440). Encoders check the frame rounded up to
whole 16-pixel blocks: x265 counts 5970×5970 as 5984×5984 and refuses it. If the planned output is too large (for
example 8192 wide from a square source = 8192×8192), it is scaled down to the largest size with the same aspect
ratio that the level allows at the source frame rate (5968×5968 at 30 fps), with the width a multiple of 16, and the
job shows a note. The job form shows the same warning before you queue the job.
Before any GPU work, the encoder is opened once with the job's real settings. If it still refuses the size while a
level is set, the size is reduced 3 % at a time (up to 7 times) until it accepts; other failures stop the job in
seconds with the encoder's message, and in `auto` mode a failing NVENC falls back to the CPU encoder.

## INT8 weights

**Benchmark & models → Convert to INT8** (or `python -m vsrapp convert RelayVSR_X4 [--device cpu|<gpu>]`) writes a
new bundle `RelayVSR_X4_INT8` next to the original; it then shows up as its own model in the job form. The format is
the same as the ComfyUI plugin's `convert_to_int8_convrot.py`: only the attention/FFN linear layers in the Wan blocks
are quantized (per-row INT8 with a 256-group Hadamard rotation), everything else and the Flash decoder stay as they
are. The kernels come from the standalone [`comfy-kitchen`](https://pypi.org/project/comfy-kitchen/) package (CUDA
backend, Triton fallback; needs compute capability 8.0+, i.e. Ampere or newer).

- Conversion runs on the CPU by default (minutes, no VRAM). Each layer's quantization error is checked.
- When a GPU worker loads an INT8 bundle it logs the available comfy-kitchen backends and compares one INT8 GEMM with
  a dequantized GEMM. If that check fails the job stops with a clear error instead of producing garbage.
- Calibration is per model, so run the benchmark for the `_INT8` model too.
- Quality is close to BF16 but not identical. Compare on a short clip before converting a long video.

## Logs

Everything goes to the container's stdout: `docker logs -f relayvsr`. Each line names its process (`server`,
`gpu0-worker`, `bench-task`, ...). The log includes start-up configuration (GPUs, models, free scratch space), job
lifecycle, resolved job settings, worker load times and VRAM, per-unit timings, encoder settings and segments, ROI
fallbacks, muxing, and full tracebacks for every failure, including the exit code of a GPU worker that dies
(`-9` usually means the host ran out of RAM). Segfaults inside CUDA kernels print a Python stack trace through
`faulthandler`.

The same lines are written to files, which the web UI can show, copy and download:

| File | In the web UI |
| --- | --- |
| `/data/logs/relayvsr.log` (all processes; moved to `.1` at 50 MB on start) | **Logs** tab: live tail of the current server run (since the last start); tick **include older runs** for earlier runs and `relayvsr.log.1`. **Copy all** and **Download log** follow the checkbox (`/api/logs?previous=true`). |
| `/data/jobs/<id>/job.log` (the job, including its GPU workers) | job row **Log**, error details **Copy error / Copy job log / Download job log**, running job **Show log** |
| `/data/logs/tasks/<id>.log` (one benchmark / conversion) | task card → log → **Copy full log / Download full log** |

Endpoints: `GET /api/logs?tail=500`, `/api/jobs/<id>/log?tail=0`, `/api/tasks/<id>/log` (add `&download=true` for a file).

## CLI

```bash
python -m vsrapp upscale /data/uploads/clip.mp4 --gpus 0 1 --mode sbs --preset quest3_8k
python -m vsrapp gpus
python -m vsrapp download RelayVSR_X2
python -m vsrapp convert RelayVSR_X4            # -> RelayVSR_X4_INT8
python -m vsrapp bench --gpu 0 --model RelayVSR_X4_INT8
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
