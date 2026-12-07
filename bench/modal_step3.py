#!/usr/bin/env python3
"""Step 3 on Modal: sustained 1 QPS of LLM calls to N replicas behind a load balancer.

Question: with Qwen3.8-27B in L0's layout (BF16, TP 8, MTP), do N replicas
(N x 8 H200s) serve a steady 1 QPS of 27K-in / 1K-out calls with E2E p90 and p99
under 4 s, without falling behind?

Little's law: requests in the system L = arrival rate lambda x time in system W.
At lambda = 1 QPS and W ~ 4 s, L ~ 4. The load balancer caps requests in service
across the fleet at max_inflight (5); a request arriving while 5 are in service
waits there, and that wait counts in its E2E latency.

Containers:
- Replica i (8 x H200): starts SGLang, waits until it answers a generation, opens a
  Modal tunnel to its port and posts the URL to a shared modal.Dict. It then serves
  until the driver says "done" (or its timeout).
- Driver (CPU only): waits for every replica URL, starts bench/lb.py in front of them,
  measures the round trip to each replica, runs bench/run_serving.py at the target
  rate against the load balancer, and saves the client results and /lb_stats.

The tunnel adds network time that a production router next to its replicas would
not; the driver measures it (rtt_ms in the result) so it can be reported.

  python -m bench.step1 --config configs/step3_fleet.yaml --layouts F0   # free dry run
  modal run bench/modal_step3.py --replicas 3                             # run on Modal
  BENCH_CONFIG=configs/step3_inkling.yaml modal run bench/modal_step3.py --layout F1   # other image

A config with its own modal.sglang_image is selected with the BENCH_CONFIG environment
variable, because Modal fixes the image when it loads this file (as in modal_step1.py).

Cost: N x 8 H200 at about $36 per replica-hour; a 15-minute run with startup is
about 25 minutes per replica (N=3: about $45).
Raw results: modal volume get qwen-bench-results <run_id> results/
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
REMOTE_ROOT = pathlib.Path("/root/repo")
HF_HOME = "/root/hf-cache"
ROOT = LOCAL_ROOT if modal.is_local() else REMOTE_ROOT
sys.path.insert(0, str(ROOT))
from bench import step1  # noqa: E402

DEFAULT_CONFIG = os.environ.get("BENCH_CONFIG", "configs/step3_fleet.yaml")
CFG = step1.load_config(ROOT / "configs" / "step1_latency.yaml")
MODAL_CFG = CFG["modal"]
# Only the image may differ between configs; it is read locally (the container already runs it).
SGLANG_IMAGE = (step1.load_config(ROOT / DEFAULT_CONFIG)["modal"]["sglang_image"]
                if modal.is_local() else MODAL_CFG["sglang_image"])
SERVER_PORT = 30000  # SGLang on each replica
LB_PORT = 31000      # load balancer in the driver
WARMUP_REQUESTS = 2  # run_serving sends these first; the load balancer does not record them
POLL_S = 10

image = (
    modal.Image.from_registry(SGLANG_IMAGE)
    .entrypoint([])
    .env({"HF_HOME": HF_HOME})
    .add_local_dir(LOCAL_ROOT / "bench", str(REMOTE_ROOT / "bench"), ignore=["**/__pycache__"])
    .add_local_dir(LOCAL_ROOT / "configs", str(REMOTE_ROOT / "configs"))
)
hf_cache = modal.Volume.from_name(MODAL_CFG["volumes"]["hf_cache"], create_if_missing=True)
results_volume = modal.Volume.from_name(MODAL_CFG["volumes"]["results"], create_if_missing=True)
VOLUMES = {HF_HOME: hf_cache, str(REMOTE_ROOT / "results"): results_volume}
SECRETS = [modal.Secret.from_name(MODAL_CFG["hf_secret"])] if MODAL_CFG.get("hf_secret") else []

app = modal.App("qwen-step3-fleet")


def _log_tail(path: pathlib.Path, lines: int = 40) -> str:
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])


def _wait_until_ready(server: subprocess.Popen, log_path: pathlib.Path, timeout_s: int) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"SGLang server exited with code {server.returncode}:\n{_log_tail(log_path)}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{SERVER_PORT}/health_generate", timeout=30) as r:
                if r.status == 200:
                    return
        except Exception:  # noqa: BLE001 - not up yet
            pass
        time.sleep(POLL_S)
    raise TimeoutError(f"SGLang server not ready after {timeout_s} s:\n{_log_tail(log_path)}")


def _stop(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()


@app.function(image=image, gpu=f"{CFG['gpu']}:8", volumes=VOLUMES, secrets=SECRETS,
              timeout=MODAL_CFG["timeout_s"])
def replica(index: int, run_id: str, config: str, layout_id: str, dict_name: str) -> dict:
    """Serve one SGLang replica through a tunnel until the driver posts "done"."""
    shared = modal.Dict.from_name(dict_name)
    cfg = step1.load_config(REMOTE_ROOT / config)
    layout = step1.expand_layout(cfg, layout_id)
    out = REMOTE_ROOT / "results" / run_id / f"replica{index}"
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "server.log"
    server_cmd = step1.build_server_cmd(cfg, layout, SERVER_PORT, python=sys.executable,
                                        host="0.0.0.0")  # reachable through the tunnel
    print(f"[replica {index}] server: {shlex.join(server_cmd)}", flush=True)

    server = telemetry = None
    try:
        telemetry = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,index,clocks.sm,temperature.gpu,power.draw,"
             "memory.used,utilization.gpu", "--format=csv", "-l", "1"],
            stdout=open(out / "gpu.csv", "w"), stderr=subprocess.DEVNULL)
        with open(log_path, "w") as log:
            server = subprocess.Popen(server_cmd, stdout=log, stderr=subprocess.STDOUT)
            _wait_until_ready(server, log_path, MODAL_CFG["server_ready_timeout_s"])
            hf_cache.commit()
            with modal.forward(SERVER_PORT) as tunnel:
                shared[f"url{index}"] = tunnel.url
                print(f"[replica {index}] ready at {tunnel.url}", flush=True)
                while not shared.contains("done"):
                    if server.poll() is not None:
                        raise RuntimeError(f"SGLang server died mid-run:\n{_log_tail(log_path)}")
                    time.sleep(POLL_S)
        return {"index": index,
                "accept_len": step1.mean_accept_len(log_path.read_text(errors="replace"))}
    except Exception as e:
        shared[f"error{index}"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        _stop(server)
        _stop(telemetry)
        results_volume.commit()


def _rtt_ms(url: str, tries: int = 5) -> float:
    """Median round trip of a tiny request through the tunnel (network overhead per call)."""
    times = []
    for _ in range(tries):
        start = time.monotonic()
        with urllib.request.urlopen(f"{url}/health", timeout=30) as r:
            r.read()
        times.append((time.monotonic() - start) * 1000)
    return round(sorted(times)[len(times) // 2], 1)


@app.function(image=image, cpu=4, volumes=VOLUMES, secrets=SECRETS, timeout=MODAL_CFG["timeout_s"])
def drive(replicas: int, run_id: str, config: str, layout_id: str, dict_name: str, git_sha: str | None) -> dict:
    """Load balancer + client: send the target rate to the fleet and record what happened."""
    import sglang

    shared = modal.Dict.from_name(dict_name)
    cfg = step1.load_config(REMOTE_ROOT / config)
    layout = step1.expand_layout(cfg, layout_id)
    out = REMOTE_ROOT / "results" / run_id
    out.mkdir(parents=True, exist_ok=True)
    lb = None
    try:
        # 1. Wait for every replica (the first start downloads weights).
        deadline = time.monotonic() + MODAL_CFG["server_ready_timeout_s"] + 600
        urls = {}
        while len(urls) < replicas:
            for i in range(replicas):
                if shared.contains(f"error{i}"):
                    raise RuntimeError(f"replica {i} failed: {shared[f'error{i}']}")
                if i not in urls and shared.contains(f"url{i}"):
                    urls[i] = shared[f"url{i}"]
                    print(f"[driver] replica {i} at {urls[i]} ({len(urls)}/{replicas})", flush=True)
            if time.monotonic() > deadline:
                raise TimeoutError(f"only {len(urls)} of {replicas} replicas came up")
            if len(urls) < replicas:
                time.sleep(POLL_S)
        backends = [urls[i] for i in range(replicas)]
        rtt = {f"replica{i}": _rtt_ms(u) for i, u in enumerate(backends)}
        print(f"[driver] round trip per replica (ms): {rtt}", flush=True)

        # 2. Load balancer in front of the fleet.
        lb_cmd = [sys.executable, str(REMOTE_ROOT / "bench" / "lb.py"), "--port", str(LB_PORT),
                  "--max-inflight", str(layout["max_inflight"]), "--skip-first", str(WARMUP_REQUESTS)]
        for url in backends:
            lb_cmd += ["--backend", url]
        lb = subprocess.Popen(lb_cmd, stdout=open(out / "lb.log", "w"), stderr=subprocess.STDOUT)
        for _ in range(30):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{LB_PORT}/lb_health", timeout=2)
                break
            except Exception:  # noqa: BLE001
                time.sleep(1)
        else:
            raise RuntimeError("load balancer did not start:\n" + _log_tail(out / "lb.log"))

        # 3. Sustained traffic through the load balancer.
        client_cmd = step1.build_client_cmd(cfg, layout, LB_PORT, run_id, python=sys.executable,
                                            script=REMOTE_ROOT / "bench" / "run_serving.py")
        print(f"[driver] client: {shlex.join(client_cmd)}", flush=True)
        client = subprocess.run(client_cmd, cwd=REMOTE_ROOT)

        with urllib.request.urlopen(f"http://127.0.0.1:{LB_PORT}/lb_stats", timeout=30) as r:
            lb_stats = json.load(r)
        (out / "lb_stats.json").write_text(json.dumps(lb_stats, indent=2))

        summary = out / "summary.csv"
        rows = step1.read_summary(summary) if summary.exists() else []
        row = rows[0] if rows else None
        target = layout["request_rates"][0]
        result = {
            "run_id": run_id, "config": config, "layout": layout, "replicas": replicas,
            "gpus": replicas * layout["tp"], "gpu": cfg["gpu"],
            "sglang_version": sglang.__version__, "image": cfg["modal"]["sglang_image"], "git_sha": git_sha,
            "client_cmd": shlex.join(client_cmd), "client_returncode": client.returncode,
            "rtt_ms": rtt, "row": row, "lb_stats": lb_stats,
            "verdict": step1.judge_fleet(row, cfg["slo"], target, cfg["client"]["prompts"]),
        }
        (out / "step3_result.json").write_text(json.dumps(result, indent=2))
        return result
    finally:
        shared["done"] = True
        _stop(lb)
        results_volume.commit()


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(LOCAL_ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def format_result(result: dict) -> str:
    """Plain-text numbers: load, latency, and the Little's law quantities."""
    verdict, row, lb = result["verdict"], result.get("row") or {}, result["lb_stats"]
    little, waits = lb["littles_law"], lb["queue_wait_s"]

    def s(key):
        value = row.get(key)
        return "-" if value is None else f"{value / 1000:.2f} s"

    def num(value, fmt):
        return "-" if value is None else format(value, fmt)

    lines = [
        f"Fleet: {result['replicas']} replicas x {result['layout']['tp']} {result['gpu']} = {result['gpus']} GPUs, "
        f"cap {lb['max_inflight']} in service",
        f"Load: target {verdict['target_rate']:g} req/s, achieved {num(verdict['achieved_rate'], '.3f')} req/s, "
        f"{verdict['completed']}/{verdict['prompts']} completed",
        f"E2E: p50 {s('median_e2e_latency_ms')}  p90 {s('p90_e2e_latency_ms')}  "
        f"p95 {s('p95_e2e_latency_ms')}  p99 {s('p99_e2e_latency_ms')}",
        f"TTFT: p50 {s('median_ttft_ms')}  p99 {s('p99_ttft_ms')}",
        f"Little's law: lambda {num(little['arrival_rate_per_s'], '.3f')}/s x W {num(little['mean_time_in_system_s'], '.2f')} s"
        f" = {num(little['lambda_x_w'], '.2f')}; measured L {num(little['measured_mean_in_system'], '.2f')}"
        f" (peak {little['peak_in_system']}), in service peak {little['peak_in_service']}",
        f"Queue at the cap: {waits['waited_over_10ms']} requests waited > 10 ms; "
        f"p99 wait {num(waits['p99'], '.2f')} s, max {num(waits['max'], '.2f')} s",
        f"Per replica: {lb['requests_per_replica']}  errors {lb['errors_per_replica']}",
        f"Tunnel round trip (ms): {result['rtt_ms']}",
    ]
    return "\n".join(lines)


@app.local_entrypoint()
def main(replicas: int = 0, config: str = DEFAULT_CONFIG, layout: str = "F0"):
    run_cfg = step1.load_config(LOCAL_ROOT / config)
    if run_cfg["modal"]["sglang_image"] != SGLANG_IMAGE:
        raise SystemExit(f"{config} needs image {run_cfg['modal']['sglang_image']}, but this app was built "
                         f"with {SGLANG_IMAGE}. Run it as:\n  BENCH_CONFIG={config} modal run "
                         f"bench/modal_step3.py --layout {layout}")
    errors = step1.validate(run_cfg, [layout])
    lay = step1.expand_layout(run_cfg, layout) if not errors else None
    if lay and (len(lay["request_rates"]) != 1 or not lay["max_inflight"]):
        errors.append(f"{layout}: Step 3 needs exactly one request rate and a max_inflight")
    if errors:
        raise SystemExit("Config not ready, nothing was started:\n  " + "\n  ".join(errors))
    n = replicas or lay["replicas"]

    run_id = f"{dt.datetime.now():%Y%m%d-%H%M%S}_step3_{layout}_n{n}"
    dict_name = f"qwen-step3-{run_id}"
    modal.Dict.objects.create(dict_name)
    print(f"{run_id}: {n} replicas x {run_cfg['gpu']}:{lay['tp']}, {lay['request_rates'][0]:g} req/s, "
          f"{run_cfg['client']['prompts']} requests, cap {lay['max_inflight']}", flush=True)
    sha = _git_sha()
    calls = [replica.with_options(gpu=f"{run_cfg['gpu']}:{lay['tp']}")
             .spawn(i, run_id, config, layout, dict_name) for i in range(n)]
    try:
        result = drive.remote(n, run_id, config, layout, dict_name, sha)
    finally:
        modal.Dict.from_name(dict_name)["done"] = True  # stop the replicas even if the driver failed
        replica_info = []
        for call in calls:
            try:
                replica_info.append(call.get(timeout=300))
            except Exception as e:  # noqa: BLE001
                replica_info.append({"error": f"{type(e).__name__}: {e}".splitlines()[0]})
                call.cancel()
        modal.Dict.objects.delete(dict_name, allow_missing=True)

    result["replica_info"] = replica_info
    saved = LOCAL_ROOT / "results" / "step3" / f"{run_id}.json"
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps(result, indent=2))
    print("\n" + format_result(result))
    print(f"\nSummary: {saved}")
    print(f"Raw results: modal volume get {MODAL_CFG['volumes']['results']} {run_id} results/")
