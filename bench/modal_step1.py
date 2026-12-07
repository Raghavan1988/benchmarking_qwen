#!/usr/bin/env python3
"""Run the H200 latency tests on Modal: Step 1 (configs/step1_latency.yaml, fixed
concurrency) or Step 2 (configs/step2_rate.yaml, Poisson arrivals at fixed rates).

Each layout gets its own container with as many GPUs as its TP (H200:8 or H200:4).
The container starts the SGLang server, runs bench/run_serving.py against it on
localhost (so no network time is added to E2E latency), stops the server, and saves
everything to a Modal volume. The config is checked locally first, so a missing
model id or draft path fails before any GPU is rented.

  python -m bench.step1 --layouts L0 L2            # free dry run: check config, print commands
  modal run bench/modal_step1.py --layouts L0       # run one layout
  modal run bench/modal_step1.py --layouts L2,L3    # several, one after another
  modal run bench/modal_step1.py --layouts L2,L3 --parallel   # several at once (more GPUs at a time)
  modal run bench/modal_step1.py --config configs/step2_rate.yaml --layouts R0   # Step 2
  BENCH_CONFIG=configs/step2_inkling.yaml modal run bench/modal_step1.py --layouts I0  # other image

Modal settings (volumes, timeouts) come from configs/step1_latency.yaml; other configs
build on it with `base:`. The SGLang image is fixed when Modal loads this file, before
--config is read, so a config with its own modal.sglang_image is selected with the
BENCH_CONFIG environment variable (which also becomes the --config default).

The summary table prints at the end and is saved to results/step1/<group>.json.
Raw results (per-level JSONL, GPU telemetry, server log) stay in the volume:
  modal volume get qwen-bench-results <group>_<layout> results/
"""
import datetime as dt
import json
import os
import pathlib
import shlex
import subprocess
import sys
import time
import urllib.request

import modal

LOCAL_ROOT = pathlib.Path(__file__).resolve().parent.parent
REMOTE_ROOT = pathlib.Path("/root/repo")  # where the repo files are mounted in the container
HF_HOME = "/root/hf-cache"  # own folder: the SGLang image already has files in ~/.cache/huggingface
ROOT = LOCAL_ROOT if modal.is_local() else REMOTE_ROOT
sys.path.insert(0, str(ROOT))
from bench import step1  # noqa: E402

DEFAULT_CONFIG = os.environ.get("BENCH_CONFIG", "configs/step1_latency.yaml")
CFG = step1.load_config(ROOT / "configs" / "step1_latency.yaml")
MODAL_CFG = CFG["modal"]
# Only the image may differ between configs; it is read locally (the container already runs it).
SGLANG_IMAGE = (step1.load_config(ROOT / DEFAULT_CONFIG)["modal"]["sglang_image"]
                if modal.is_local() else MODAL_CFG["sglang_image"])
PORT = 30000

image = (
    modal.Image.from_registry(SGLANG_IMAGE)
    .entrypoint([])  # the SGLang image's own entrypoint would get in Modal's way
    .env({"HF_HOME": HF_HOME})  # download weights into the cache volume
    .add_local_dir(LOCAL_ROOT / "bench", str(REMOTE_ROOT / "bench"), ignore=["**/__pycache__"])
    .add_local_dir(LOCAL_ROOT / "configs", str(REMOTE_ROOT / "configs"))
)
hf_cache = modal.Volume.from_name(MODAL_CFG["volumes"]["hf_cache"], create_if_missing=True)
results_volume = modal.Volume.from_name(MODAL_CFG["volumes"]["results"], create_if_missing=True)
VOLUMES = {
    HF_HOME: hf_cache,                           # weights download once, then reload from here
    str(REMOTE_ROOT / "results"): results_volume,
}
SECRETS = [modal.Secret.from_name(MODAL_CFG["hf_secret"])] if MODAL_CFG.get("hf_secret") else []

app = modal.App("qwen-step1-latency")


def _log_tail(path: pathlib.Path, lines: int = 40) -> str:
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])


def _wait_until_ready(server: subprocess.Popen, log_path: pathlib.Path, timeout_s: int) -> None:
    """Block until the server answers a real generation, or fail with its last log lines."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"SGLang server exited with code {server.returncode}:\n{_log_tail(log_path)}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health_generate", timeout=30) as r:
                if r.status == 200:
                    return
        except Exception:  # noqa: BLE001 - not up yet
            pass
        time.sleep(10)
    raise TimeoutError(f"SGLang server not ready after {timeout_s} s:\n{_log_tail(log_path)}")


def _stop(server: subprocess.Popen) -> None:
    server.terminate()
    try:
        server.wait(timeout=60)
    except subprocess.TimeoutExpired:
        server.kill()


# The GPU count here is a default; main() sets it per layout with with_options().
@app.cls(image=image, gpu=f"{CFG['gpu']}:8", volumes=VOLUMES, secrets=SECRETS,
         timeout=MODAL_CFG["timeout_s"])
class Step1Runner:
    @modal.method()
    def run(self, layout_id: str, run_id: str, git_sha: str | None,
            config: str = "configs/step1_latency.yaml") -> dict:
        import importlib.util

        import sglang

        # Fail before loading ~54 GB of weights if the client can't run on this image.
        if importlib.util.find_spec("sglang.benchmark.serving") is None:
            raise RuntimeError(f"SGLang {sglang.__version__} in this image has no sglang.benchmark.serving; "
                               "pin modal.sglang_image to a version that has it")

        cfg = step1.load_config(REMOTE_ROOT / config)
        layout = step1.expand_layout(cfg, layout_id)
        out = REMOTE_ROOT / "results" / run_id
        out.mkdir(parents=True, exist_ok=True)
        log_path = out / "server.log"

        server_cmd = step1.build_server_cmd(cfg, layout, PORT, python=sys.executable)
        client_cmd = step1.build_client_cmd(cfg, layout, PORT, run_id, python=sys.executable,
                                            script=REMOTE_ROOT / "bench" / "run_serving.py")
        print(f"[{layout_id}] server: {shlex.join(server_cmd)}", flush=True)

        try:
            with open(log_path, "w") as log:
                server = subprocess.Popen(server_cmd, stdout=log, stderr=subprocess.STDOUT)
                try:
                    _wait_until_ready(server, log_path, MODAL_CFG["server_ready_timeout_s"])
                    hf_cache.commit()  # keep the downloaded weights for the next layout
                    print(f"[{layout_id}] server ready; client: {shlex.join(client_cmd)}", flush=True)
                    client = subprocess.run(client_cmd, cwd=REMOTE_ROOT)
                finally:
                    _stop(server)

            summary = out / "summary.csv"
            rows = step1.read_summary(summary) if summary.exists() else []
            result = {
                "run_id": run_id,
                "config": config,
                "layout": layout,
                "gpu": f"{cfg['gpu']} x{layout['tp']}",
                "sglang_version": sglang.__version__,
                "image": cfg["modal"]["sglang_image"],
                "git_sha": git_sha,
                "server_cmd": shlex.join(server_cmd),
                "client_cmd": shlex.join(client_cmd),
                "client_returncode": client.returncode,
                "accept_len": step1.mean_accept_len(log_path.read_text(errors="replace")),
                "verdict": step1.judge(rows, cfg["slo"]),
                "rows": rows,
            }
            (out / "step1_result.json").write_text(json.dumps(result, indent=2))
            return result
        finally:
            results_volume.commit()  # keep the server log even when the run fails


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(LOCAL_ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return None


@app.local_entrypoint()
def main(layouts: str = "", parallel: bool = False, config: str = DEFAULT_CONFIG):
    run_cfg = step1.load_config(LOCAL_ROOT / config)
    if run_cfg["modal"]["sglang_image"] != SGLANG_IMAGE:
        raise SystemExit(f"{config} needs image {run_cfg['modal']['sglang_image']}, but this app was built "
                         f"with {SGLANG_IMAGE}. Run it as:\n  BENCH_CONFIG={config} modal run "
                         f"bench/modal_step1.py --layouts {layouts}")
    layout_ids = [x.strip() for x in layouts.split(",") if x.strip()]
    errors = step1.validate(run_cfg, layout_ids)
    if errors:
        raise SystemExit("Config not ready, nothing was started:\n  " + "\n  ".join(errors)
                         + f"\nKnown layouts: {', '.join(run_cfg['layouts'])}")

    test = pathlib.Path(config).stem.split("_")[0]  # "step1" or "step2"
    group = f"{dt.datetime.now():%Y%m%d-%H%M%S}_{test}"
    sha = _git_sha()
    results, pending = [], []
    for layout_id in layout_ids:
        layout = step1.expand_layout(run_cfg, layout_id)
        runner = Step1Runner.with_options(gpu=f"{run_cfg['gpu']}:{layout['tp']}")()
        args = (layout_id, f"{group}_{layout_id}", sha, config)
        print(f"{layout_id}: {run_cfg['gpu']} x{layout['tp']}, {layout['weights']}, spec={layout['spec']}"
              f" - {layout['note']}", flush=True)
        if parallel:
            pending.append((layout, runner.run.spawn(*args)))
            continue
        try:
            results.append(runner.run.remote(*args))
        except Exception as e:  # noqa: BLE001 - one failed layout shouldn't stop the rest
            results.append({"layout": layout, "error": f"{type(e).__name__}: {e}".splitlines()[0]})

    for layout, call in pending:
        try:
            results.append(call.get())
        except Exception as e:  # noqa: BLE001
            results.append({"layout": layout, "error": f"{type(e).__name__}: {e}".splitlines()[0]})

    saved = LOCAL_ROOT / "results" / test / f"{group}.json"
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps(results, indent=2))
    print("\n" + step1.format_table(results))
    print(f"\nSummary: {saved}")
    print(f"Raw results: modal volume get {MODAL_CFG['volumes']['results']} {group}_<layout> results/")
