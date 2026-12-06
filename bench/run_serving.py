#!/usr/bin/env python3
"""Sweep sglang.benchmark.serving over load levels for a workload profile.

Assumes a server is already running (see server/launch.sh). Each load level is either a
fixed concurrency (closed loop: a new request starts when one finishes) or a fixed
request rate (open loop: Poisson arrivals, like real users). For each level it runs the
SGLang serving benchmark with fixed input/output lengths, logs GPU telemetry, and writes
results/<run_id>/{manifest.json, gpu.csv, c<N>.jsonl or r<rate>.jsonl, summary.csv}.

Examples:
  .venv/bin/python bench/run_serving.py --profile M --concurrency 1 2 4 8 --tag B0
  .venv/bin/python bench/run_serving.py --profile L --request-rates 0.25 0.5 --prompts-per-level 200
"""
import argparse
import csv
import datetime as dt
import json
import pathlib
import platform
import subprocess
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROFILES = {  # name: (input_len, output_len)
    "S": (2048, 256),
    "M": (8192, 512),
    "L": (27000, 1000),
}
SUMMARY_KEYS = [
    "request_throughput", "input_throughput", "output_throughput",
    "mean_ttft_ms", "median_ttft_ms", "p99_ttft_ms",
    "mean_itl_ms", "median_itl_ms", "p95_itl_ms", "p99_itl_ms",
    "mean_e2e_latency_ms", "median_e2e_latency_ms", "p90_e2e_latency_ms", "p95_e2e_latency_ms",
    "p99_e2e_latency_ms",
    "completed", "duration", "total_input_tokens", "total_output_tokens",
]
LEVEL_KEYS = ["concurrency", "request_rate"]  # one of the two is set per summary row


def num_prompts(concurrency, prompts_per_level=0):
    """Enough prompts to keep every slot busy several times over."""
    return prompts_per_level or max(10, 4 * concurrency)


def build_cmd(port, model, in_len, out_len, n, concurrency, output_file, request_rate=None):
    """Benchmark command for one load level.

    With request_rate, requests arrive as a Poisson process at that rate with no cap on
    how many run at once; otherwise exactly `concurrency` requests are kept in flight.
    """
    cmd = [sys.executable, "-m", "sglang.benchmark.serving",
           "--backend", "sglang", "--port", str(port),
           "--model", model, "--dataset-name", "random",
           "--random-input-len", str(in_len), "--random-output-len", str(out_len),
           "--random-range-ratio", "1", "--num-prompts", str(n)]
    if request_rate is not None:
        cmd += ["--request-rate", f"{request_rate:g}"]
    else:
        cmd += ["--max-concurrency", str(concurrency)]
    return cmd + ["--warmup-requests", "2", "--seed", "1", "--output-file", str(output_file)]


def summarize(jsonl_text, concurrency, request_rate=None):
    """Take the last JSON line the benchmark appended and keep the summary fields."""
    res = json.loads(jsonl_text.strip().splitlines()[-1])
    return {"concurrency": concurrency, "request_rate": request_rate,
            **{k: res.get(k) for k in SUMMARY_KEYS}}


def server_info(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/get_server_info", timeout=5) as r:
            return json.load(r)
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def git_sha():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=PROFILES, default="M")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--request-rates", type=float, nargs="+", default=None,
                    help="sweep Poisson arrival rates (req/s) instead of concurrency levels")
    ap.add_argument("--prompts-per-level", type=int, default=0,
                    help="prompts per level (default: max(10, 4*concurrency); 50 per request rate)")
    ap.add_argument("--port", type=int, default=30010)
    ap.add_argument("--tag", default="B0", help="config id, e.g. B0, B1, S1")
    ap.add_argument("--model", default="Qwen/Qwen3-8B-FP8")
    ap.add_argument("--run-id", default=None,
                    help="results folder name (default: <timestamp>_<tag>_<profile>)")
    args = ap.parse_args()

    in_len, out_len = PROFILES[args.profile]
    run_id = args.run_id or f"{dt.datetime.now():%Y%m%d-%H%M%S}_{args.tag}_{args.profile}"
    out = ROOT / "results" / run_id
    out.mkdir(parents=True, exist_ok=True)  # a runner may already have put server.log here

    manifest = {
        "run_id": run_id, "git_sha": git_sha(), "tag": args.tag, "model": args.model,
        "profile": args.profile, "input_len": in_len, "output_len": out_len,
        "concurrency": None if args.request_rates else args.concurrency,
        "request_rates": args.request_rates, "python": platform.python_version(),
        "server_info": server_info(args.port),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))

    try:  # GPU telemetry; skipped when the client runs on a machine without GPUs (fleet test)
        telemetry = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,"
             "memory.used,utilization.gpu", "--format=csv", "-l", "1"],
            stdout=open(out / "gpu.csv", "w"), stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        telemetry = None

    if args.request_rates:  # (concurrency, rate, prompts, file name) per level
        levels = [(None, r, args.prompts_per_level or 50, f"r{r:g}.jsonl") for r in args.request_rates]
    else:
        levels = [(c, None, num_prompts(c, args.prompts_per_level), f"c{c}.jsonl") for c in args.concurrency]

    rows = []
    try:
        for c, rate, n, name in levels:
            jsonl = out / name
            cmd = build_cmd(args.port, args.model, in_len, out_len, n, c, jsonl, request_rate=rate)
            level = f"request_rate={rate:g}" if rate is not None else f"concurrency={c}"
            print(f"\n=== {args.tag} profile={args.profile} {level} prompts={n} ===", flush=True)
            subprocess.run(cmd, check=True)
            rows.append(summarize(jsonl.read_text(), c, rate))
    finally:
        if telemetry:
            telemetry.terminate()

    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[*LEVEL_KEYS, *SUMMARY_KEYS])
        w.writeheader()
        w.writerows(rows)

    print(f"\nResults: {out}")
    hdr = f"{'level':>7} {'req/s':>7} {'out tok/s':>9} {'TTFT p50':>9} {'TTFT p99':>9} {'ITL p50':>8} {'E2E p90':>8}"
    print(hdr)
    for r in rows:
        f = lambda k, d=1: f"{r[k]:.{d}f}" if r.get(k) is not None else "-"  # noqa: E731
        level = f"r={r['request_rate']:g}" if r.get("request_rate") is not None else f"c={r['concurrency']}"
        print(f"{level:>7} {f('request_throughput', 3):>7} {f('output_throughput'):>9} "
              f"{f('median_ttft_ms', 0):>9} {f('p99_ttft_ms', 0):>9} {f('median_itl_ms'):>8} "
              f"{f('p90_e2e_latency_ms', 0):>8}")


if __name__ == "__main__":
    main()
