"""INT8 conversion/loading, benchmark + calibration API (fake engine, CPU only)."""

import os
import importlib
import json
import logging
import sys
import time

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

BLOCK_LINEARS = ("attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0",
                 "attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0", "ffn.net.0.proj", "ffn.net.2")


def make_tiny_bundle(directory, layers=2, dim=256):
    """A structurally valid x4 bundle with small random weights (metadata as the official files)."""
    directory.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    wan = {"lq_proj.conv1.weight": torch.randn(8, 3 * 16 * 16, 1, 1, generator=g).bfloat16(),
           "proj_out.weight": torch.randn(64, dim, generator=g).bfloat16()}
    for i in range(layers):
        for name in BLOCK_LINEARS:
            out_dim = 2 * dim if name == "ffn.net.0.proj" else dim
            in_dim = 2 * dim if name == "ffn.net.2" else dim
            wan[f"blocks.{i}.{name}.weight"] = torch.randn(out_dim, in_dim, generator=g).bfloat16()
            wan[f"blocks.{i}.{name}.bias"] = torch.randn(out_dim, generator=g).bfloat16()
        wan[f"blocks.{i}.norm2.weight"] = torch.ones(dim).bfloat16()
    save_file(wan, str(directory / "wan.safetensors"), metadata={
        "format": "refvsr-wan-v1", "config": json.dumps({"num_layers": layers, "lq_proj_hidden_dim1": 8})})
    flash = {"backbone.blocks.0.attention.key.weight": torch.randn(128, 512, generator=g).bfloat16()}
    save_file(flash, str(directory / "flash.safetensors"), metadata={"format": "refvsr-flash-v1", "config": "{}"})
    return wan


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("VSR_FAKE_ENGINE", "1")
    monkeypatch.setenv("VSR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("VSR_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("VSR_SCRATCH_DIR", str(tmp_path / "scratch"))
    monkeypatch.setenv("VSR_AUTO_DOWNLOAD", "0")
    import vsrapp.config

    importlib.reload(vsrapp.config)
    vsrapp.config.ensure_dirs()
    for name in ("bundles", "gpus", "vram", "pipeline", "jobs", "tasks", "server"):
        module = sys.modules.get(f"vsrapp.{name}")
        if module:
            importlib.reload(module)
    return tmp_path


def test_int8_convert_and_load(env):
    from vsrapp import convert
    from vsrapp.model.checkpoints import inspect_bundle
    from vsrapp.model.weights import Checkpoint, _get

    src, dst = env / "models" / "Tiny_X4", env / "models" / "Tiny_X4_INT8"
    original = make_tiny_bundle(src)
    progress = []
    result = convert.convert(src, dst, "cpu", lambda done, total, text: progress.append(done))
    assert result["layers"] == 20 and progress and progress[-1] == len(original)
    info = inspect_bundle(dst)
    assert info is not None and info.scale == 4 and convert.is_int8(info.wan_path)
    assert not convert.is_int8(src / "wan.safetensors")
    assert not (env / "models" / "Tiny_X4_INT8.converting").exists()
    assert info.wan_path.stat().st_size < (src / "wan.safetensors").stat().st_size * 0.7

    x = torch.randn(16, 256, dtype=torch.bfloat16)
    with safe_open(str(info.wan_path), framework="pt", device="cpu") as handle:
        checkpoint = Checkpoint(handle)
        weight = _get(checkpoint, "blocks.1.attn1.to_q.weight", "cpu", torch.bfloat16)
        bias = _get(checkpoint, "blocks.1.attn1.to_q.bias", "cpu", torch.bfloat16)
        plain = _get(checkpoint, "proj_out.weight", "cpu", torch.bfloat16)
    assert type(weight).__name__ == "QuantizedTensor" and type(plain).__name__ == "Tensor"
    assert torch.equal(bias, original["blocks.1.attn1.to_q.bias"])
    reference = F.linear(x.float(), original["blocks.1.attn1.to_q.weight"].float())
    error = (F.linear(x, weight).float() - reference).norm() / reference.norm()
    assert error < 0.05
    # block offload path: staging buffer + copy_ keep the quantized layout
    staging = torch.empty_like(weight, device="cpu")
    staging.copy_(weight)
    assert torch.allclose(F.linear(x, staging).float(), F.linear(x, weight).float())

    with pytest.raises(ValueError):
        convert.convert(dst, env / "models" / "again", "cpu")


def wait_task(client, timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        tasks = client.get("/api/tasks").json()
        if tasks and tasks[0]["status"] != "running":
            return tasks[0]
        time.sleep(0.3)
    raise AssertionError("task did not finish")


def test_bench_calibration_and_convert_api(env):
    from fastapi.testclient import TestClient

    from vsrapp import server

    make_tiny_bundle(env / "models" / "Tiny_X4")
    with TestClient(server.app) as client:
        models = {m["model"]: m for m in client.get("/api/calibration").json()["models"]}
        assert models["RelayVSR_X4"]["calibrated"] is False
        assert [g["index"] for g in models["RelayVSR_X4"]["gpus"]] == [0, 1]
        cmp_tile, rtx_tile = (g["max_tile_pixels"] for g in models["RelayVSR_X4"]["gpus"])
        assert cmp_tile > rtx_tile  # 64 GB card fits bigger tiles than the 24 GB card

        # benchmark -> calibration (fake engine: timed bicubic + analytic peaks)
        task = client.post("/api/bench", json={"gpu": 1, "model": "RelayVSR_X4", "sizes": [64, 128, 192],
                                               "frames": 2}).json()
        assert task["status"] == "running" and task["uses_gpu"]
        assert client.post("/api/bench", json={"gpu": 0, "sizes": [64, 128]}).status_code == 400  # one at a time
        done = wait_task(client)
        assert done["status"] == "done", done
        assert [p["size"] for p in done["points"]] == [64, 128, 192]
        assert done["result"]["saved"] and done["result"]["bytes_per_pixel"] > 0
        calib = {m["model"]: m for m in client.get("/api/calibration").json()["models"]}["RelayVSR_X4"]
        assert calib["calibrated"] and calib["calibration"]["gpu"] == "Fake RTX 3090"
        assert len(calib["calibration"]["points"]) == 3

        # sizes that run out of VRAM are bisected; the largest that runs becomes a hard limit
        os.environ["VSR_FAKE_OOM_PIXELS"] = str(150 * 150)
        try:
            client.post("/api/bench", json={"gpu": 1, "model": "RelayVSR_X4", "sizes": [64, 128, 256], "frames": 2})
            done = wait_task(client)
        finally:
            del os.environ["VSR_FAKE_OOM_PIXELS"]
        assert done["status"] == "done", done
        sizes = [(p["size"], bool(p.get("oom")), bool(p.get("auto"))) for p in done["points"]]
        assert sizes[:3] == [(64, False, False), (128, False, False), (256, True, False)]
        assert any(auto for _, _, auto in sizes)
        assert done["result"]["largest_ok"] >= 128 and done["result"]["smallest_oom"] > done["result"]["largest_ok"]
        largest = done["result"]["largest_ok"]
        assert done["result"]["max_tile_pixels"] <= largest * largest
        calib = {m["model"]: m for m in client.get("/api/calibration").json()["models"]}["RelayVSR_X4"]
        assert [v["pixels"] for v in calib["limits"].values()] == [largest * largest]
        rtx = [g for g in calib["gpus"] if g["index"] == 1][0]
        assert rtx["max_tile_pixels"] <= largest * largest
        # logs: task log file, app log, downloads
        log_text = client.get(f"/api/tasks/{done['id']}/log").text
        assert "out of memory" in log_text and "bench-task" in log_text
        assert "attachment" in client.get(f"/api/tasks/{done['id']}/log?download=true").headers["content-disposition"]
        assert "benchmark on GPU 1" in client.get("/api/logs?tail=0").text
        assert client.get("/api/logs?tail=3").text.count("\n") <= 3

        # manual edit and reset
        assert client.put("/api/calibration/RelayVSR_X4", json={"gib_per_megapixel": 30, "fixed_gib": 2}).status_code == 200
        calib = {m["model"]: m for m in client.get("/api/calibration").json()["models"]}["RelayVSR_X4"]
        assert calib["calibration"]["manual"] and abs(calib["bytes_per_pixel"] * 1e6 / 2**30 - 30) < 1e-6
        assert client.delete("/api/calibration/RelayVSR_X4").status_code == 200
        assert client.delete("/api/calibration/RelayVSR_X4").status_code == 404

        # a running job holds the GPU lock: GPU tasks are refused, CPU conversion is not
        assert server.runner.gpu_lock.acquire(timeout=5)
        try:
            response = client.post("/api/bench", json={"gpu": 0, "sizes": [64, 128]})
            assert response.status_code == 400 and "job" in response.json()["detail"]
            system = {m["name"]: m for m in client.get("/api/system").json()["models"]}
            assert system["Tiny_X4"]["quant"] == "bf16" and system["Tiny_X4"]["int8_installed"] is False
            task = client.post("/api/models/Tiny_X4/convert", json={"device": "cpu"}).json()
            assert task["kind"] == "convert" and not task["uses_gpu"]
            done = wait_task(client)
        finally:
            server.runner.gpu_lock.release()
        assert done["status"] == "done", done
        system = {m["name"]: m for m in client.get("/api/system").json()["models"]}
        assert system["Tiny_X4_INT8"]["quant"] == "int8" and system["Tiny_X4"]["int8_installed"] is True
        assert client.post("/api/models/Tiny_X4_INT8/convert", json={}).status_code == 400

        assert client.post("/api/bench", json={"gpu": 0, "model": "Nope", "sizes": [64, 128]}).status_code == 400
        # failing task (fake-mode model without weights) -> failed with an error, manager usable again
        assert client.post("/api/models/RelayVSR_X2/convert", json={}).status_code == 200
        failed = wait_task(client)
        assert failed["status"] == "failed" and failed["error"]
        assert client.get("/api/tasks").json()[0]["id"] == failed["id"]


def test_gpu_usage_api(env):
    from fastapi.testclient import TestClient

    from vsrapp import server

    with TestClient(server.app) as client:
        data = client.get("/api/gpus/usage").json()
        assert data["error"] is None and data["job"] is None and data["samples"]
        gpus = data["samples"][-1]["gpus"]
        assert [g["index"] for g in gpus] == [0, 1]
        assert all(g["memory.total"] and 0 <= g["utilization.gpu"] <= 100 for g in gpus)
        assert "ram_total" in data["samples"][-1]["host"]
        later = client.get(f"/api/gpus/usage?since={data['samples'][-1]['t']}").json()
        assert all(sample["t"] > data["samples"][-1]["t"] for sample in later["samples"])


FAKE_NVIDIA_SMI = r"""#!/bin/sh
# stand-in nvidia-smi: rejects the encoder/decoder fields like older drivers, N/A for power
case "$*" in
  --help-query-gpu) for f in index uuid name utilization.gpu utilization.memory memory.used memory.total \
      temperature.gpu power.draw power.limit clocks.sm clocks.max.sm fan.speed pstate pcie.link.gen.current \
      pcie.link.width.current; do echo "\"$f\""; echo "Description of $f."; done; exit 0 ;;
  *utilization.encoder*) echo 'Field "utilization.encoder" is not a valid field to query.' >&2; exit 2 ;;
  *--query-compute-apps*) echo "GPU-aaa, 4242, 9852, /usr/bin/python3"; exit 0 ;;
  *--query-gpu=index,uuid,name,utilization.gpu*)
    echo "0, GPU-aaa, NVIDIA CMP 170HX, 97, 40, 10003, 65536, 61, [N/A], [N/A], 1410, 1410, [N/A], P0, 1, 4"
    echo "1, GPU-bbb, NVIDIA CMP 170HX, 0, 0, 3, 65536, 35, [N/A], [N/A], 210, 1410, [N/A], P8, 1, 4"
    exit 0 ;;
  *--query-gpu=*) echo "0, GPU-aaa, NVIDIA CMP 170HX, 65536, 10003, 97"; echo "1, GPU-bbb, NVIDIA CMP 170HX, 65536, 3, 0"; exit 0 ;;
esac
exit 1
"""


def test_gpu_usage_parses_nvidia_smi_and_assets_are_versioned(env, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from vsrapp import monitor, server

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "nvidia-smi"
    script.write_text(FAKE_NVIDIA_SMI)
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setattr(monitor, "monitor", monitor.Monitor())
    monkeypatch.setattr(server, "monitor", monitor.monitor)
    with TestClient(server.app) as client:
        data = client.get("/api/gpus/usage").json()
        assert data["error"] is None, data
        gpu0, gpu1 = data["samples"][-1]["gpus"]
        assert gpu0["utilization.gpu"] == 97 and gpu0["memory.used"] == 10003 and gpu0["power.draw"] is None
        assert gpu1["pstate"] == "P8" and "utilization.encoder" not in gpu1  # fell back to the base fields
        assert data["samples"][-1]["apps"] == [
            {"gpu_uuid": "GPU-aaa", "pid": 4242, "memory_mb": 9852, "name": "python3", "label": ""}]
        assert monitor.monitor._fields == monitor.BASE_FIELDS  # only the unsupported fields were dropped

        page = client.get("/")
        assert page.headers["cache-control"] == "no-cache"
        assert 'src="app.js?v=' in page.text and 'href="style.css?v=' in page.text
        assert client.get("/app.js").headers["cache-control"] == "no-cache"


def test_app_log_starts_at_server_start(env):
    from fastapi.testclient import TestClient

    from vsrapp import logs, server

    main = logs.main_log_path()
    main.parent.mkdir(parents=True, exist_ok=True)
    main.with_name(main.name + ".1").write_text("ROTATED OLD LINE\n")
    with open(main, "a") as handle:
        handle.write("PREVIOUS RUN LINE\n")
    with TestClient(server.app) as client:
        logging.getLogger("vsrapp.test").warning("CURRENT RUN LINE")
        current = client.get("/api/logs?tail=0")
        assert "CURRENT RUN LINE" in current.text and "PREVIOUS RUN LINE" not in current.text
        assert "ROTATED OLD LINE" not in current.text and float(current.headers["X-Log-Session-Start"]) > 0
        assert "PREVIOUS RUN LINE" not in client.get("/api/logs?tail=5").text
        assert "PREVIOUS RUN LINE" not in client.get("/api/logs?download=true").text
        everything = client.get("/api/logs?tail=0&previous=true").text
        assert everything.index("ROTATED OLD LINE") < everything.index("PREVIOUS RUN LINE") < everything.index("CURRENT RUN LINE")
        assert "PREVIOUS RUN LINE" in client.get("/api/logs?download=true&previous=true").text


def test_upload_same_name_and_size_is_stored_once(env):
    from fastapi.testclient import TestClient

    from vsrapp import config, server

    def upload(client, name, data):
        start = client.post("/api/uploads", json={"filename": name, "size": len(data)}).json()
        if start.get("existing"):
            return start
        return client.put(f"/api/uploads/{start['id']}?offset=0", content=data).json()

    with TestClient(server.app) as client:
        first = upload(client, "clip.mkv", b"a" * 1000)
        assert first["done"] and first["name"] == "clip.mkv" and not first.get("existing")
        again = upload(client, "clip.mkv", b"a" * 1000)  # same name, same size: no transfer, same file
        assert again == {"id": None, "offset": 1000, "done": True, "name": "clip.mkv", "existing": True}
        other = upload(client, "clip.mkv", b"b" * 2000)  # same name, different size: renamed
        assert other["name"] == "clip_1.mkv" and not other.get("existing")
        assert upload(client, "clip.mkv", b"b" * 2000)["name"] == "clip_1.mkv"  # matches the renamed copy
        assert sorted(p.name for p in config.UPLOAD_DIR.iterdir() if p.is_file()) == ["clip.mkv", "clip_1.mkv"]
        # two identical uploads running in parallel end up as one file
        a = client.post("/api/uploads", json={"filename": "par.mp4", "size": 10}).json()
        b = client.post("/api/uploads", json={"filename": "par.mp4", "size": 10}).json()
        assert client.put(f"/api/uploads/{a['id']}?offset=0", content=b"x" * 10).json()["name"] == "par.mp4"
        res = client.put(f"/api/uploads/{b['id']}?offset=0", content=b"x" * 10).json()
        assert res["name"] == "par.mp4" and res["existing"]
        assert not (config.UPLOAD_DIR / "par_1.mp4").exists()
