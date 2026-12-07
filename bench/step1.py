#!/usr/bin/env python3
"""Helpers for the H200 latency tests (Step 1 and Step 2), with no Modal dependency.

Step 1 (configs/step1_latency.yaml) finds the fastest single call each layout delivers,
at fixed concurrency. Step 2 (configs/step2_rate.yaml) sends Poisson arrivals at fixed
request rates to one replica, like real traffic. Step 3 (configs/step3_fleet.yaml) sends a
sustained 1 QPS to a fleet of replicas behind a load balancer (bench/modal_step3.py). These helpers load a config, expand a layout, build the
SGLang server and client commands, and judge the measured latency against the SLO; they
can be unit-tested and dry-run for free. bench/modal_step1.py runs either step on Modal.

Dry run (checks the config and prints the commands; starts nothing):
  python -m bench.step1 --layouts L0 L2
  python -m bench.step1 --config configs/step2_rate.yaml --layouts R0
"""
import argparse
import csv
import pathlib
import re
import shlex
import statistics
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "step1_latency.yaml"

WEIGHTS = ("bf16", "fp8", "nvfp4")  # nvfp4 = a checkpoint shipped in NVFP4 (+ MXFP8), e.g. Inkling-2-Mini
SPEC_ALGORITHMS = {"none": None, "eagle3": "EAGLE3", "nextn": "NEXTN",  # config name -> SGLang name
                   "dspark": "DSPARK"}  # DSpark: Inkling-2 models' bundled MTP draft head
SPEC_WITH_STEPS = ("eagle3", "nextn")  # algorithms that take the num_steps / topk / draft-token flags
SPEC_KEYS = ("num_steps", "eagle_topk", "num_draft_tokens")
PERCENTILES = ("p90", "p95", "p99")
PLACEHOLDER = re.compile(r"^<.*>$")
ACCEPT_LEN = re.compile(r"accept len: ([0-9.]+)")  # SGLang decode-log field for spec decoding


def _merge(base: dict, override: dict) -> dict:
    """Recursive dict merge; `layouts` is replaced whole, never merged."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict) and key != "layouts":
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path=DEFAULT_CONFIG) -> dict:
    """Load a config. A `base:` key names another config (same folder) to build on."""
    path = pathlib.Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = cfg.pop("base", None)
    return _merge(load_config(path.parent / base), cfg) if base else cfg


def slo_percentiles(slo: dict) -> list[str]:
    """slo.percentile may be one percentile ("p99") or a list (["p90", "p99"])."""
    value = slo["percentile"]
    return [value] if isinstance(value, str) else list(value)


def is_placeholder(value) -> bool:
    """True for unfilled values like '<QWEN_27B_MODEL_ID>'."""
    return isinstance(value, str) and bool(PLACEHOLDER.match(value.strip()))


def expand_layout(cfg: dict, layout_id: str) -> dict:
    """Return one layout with the shared defaults filled in, so it is self-contained."""
    if layout_id not in cfg["layouts"]:
        raise KeyError(f"unknown layout {layout_id!r} (known: {', '.join(cfg['layouts'])})")
    raw = cfg["layouts"][layout_id]
    layout = {
        "id": layout_id,
        "tp": raw["tp"],
        "ep": raw.get("ep"),  # expert parallelism (MoE models); None = SGLang default
        "weights": raw["weights"],
        "spec": raw.get("spec", "none"),
        "concurrency": list(raw.get("concurrency", cfg["client"]["concurrency"])),
        "request_rates": [float(r) for r in raw.get("request_rates", [])],  # set = Poisson mode
        "replicas": int(raw.get("replicas", 1)),     # Step 3: replicas behind the load balancer
        "max_inflight": raw.get("max_inflight"),     # Step 3: fleet-wide cap on requests in service
        "extra_args": [str(a) for a in raw.get("extra_args", [])],
        "note": raw.get("note", ""),
    }
    for key in SPEC_KEYS:  # per-layout override, else the shared speculative default
        layout[key] = raw.get(key, cfg["speculative"][key])
    return layout


def model_path(cfg: dict, layout: dict) -> str:
    """Checkpoint to serve: the one for the layout's weights if configured, else the BF16 one.

    An FP8 layout without an FP8 checkpoint quantizes the BF16 weights at startup; an nvfp4
    layout needs its own checkpoint (models.nvfp4).
    """
    if layout["weights"] == "nvfp4":
        return cfg["models"].get("nvfp4")
    if layout["weights"] == "fp8" and cfg["models"].get("fp8"):
        return cfg["models"]["fp8"]
    return cfg["models"]["bf16"]


def quantize_at_load(cfg: dict, layout: dict) -> bool:
    """FP8 layout without an FP8 checkpoint: SGLang quantizes the BF16 weights at startup."""
    return layout["weights"] == "fp8" and not cfg["models"].get("fp8")


def validate(cfg: dict, layout_ids: list[str]) -> list[str]:
    """Return every problem that would stop these layouts from running (empty = ready).

    Only checks what the selected layouts need, so e.g. an MTP layout (no draft model)
    can run before an EAGLE-3 draft path is known.
    """
    errors = []
    if not layout_ids:
        errors.append("no layouts selected")
    slo = cfg["slo"]
    if not slo_percentiles(slo) or any(p not in PERCENTILES for p in slo_percentiles(slo)):
        errors.append(f"slo.percentile must be one or a list of {', '.join(PERCENTILES)}")

    for layout_id in layout_ids:
        try:
            layout = expand_layout(cfg, layout_id)
        except KeyError as e:
            errors.append(e.args[0])
            continue

        if layout["tp"] not in (1, 2, 4, 8):
            errors.append(f"{layout_id}: tp must be 1, 2, 4 or 8")
        if layout["ep"] is not None and layout["ep"] not in (1, 2, 4, 8):
            errors.append(f"{layout_id}: ep must be 1, 2, 4 or 8")
        if layout["weights"] not in WEIGHTS:
            errors.append(f"{layout_id}: weights must be one of {', '.join(WEIGHTS)}")
        if layout["spec"] not in SPEC_ALGORITHMS:
            errors.append(f"{layout_id}: spec must be one of {', '.join(SPEC_ALGORITHMS)}")
        if layout["replicas"] < 1:
            errors.append(f"{layout_id}: replicas must be at least 1")
        if layout["max_inflight"] is not None and int(layout["max_inflight"]) < 1:
            errors.append(f"{layout_id}: max_inflight must be a positive integer")
        if layout["request_rates"]:
            if any(r <= 0 for r in layout["request_rates"]):
                errors.append(f"{layout_id}: request_rates must be positive (requests/s)")
            if slo.get("at_concurrency") is not None:
                errors.append(f"{layout_id}: request-rate layouts need slo.at_concurrency: null")
        elif not layout["concurrency"] or any(int(c) < 1 for c in layout["concurrency"]):
            errors.append(f"{layout_id}: concurrency must be a list of positive integers")

        path = model_path(cfg, layout)
        if not path or is_placeholder(path):
            errors.append(f"{layout_id}: set the model id in models.{layout['weights']} (now {path!r})")

        if layout["spec"] == "eagle3" and is_placeholder(cfg["speculative"].get("eagle3_draft") or "<>"):
            errors.append(f"{layout_id}: set speculative.eagle3_draft (EAGLE-3 draft model)")
        if (layout["spec"] in SPEC_WITH_STEPS and layout["eagle_topk"] == 1
                and layout["num_draft_tokens"] != layout["num_steps"] + 1):
            errors.append(f"{layout_id}: with eagle_topk 1, num_draft_tokens must be num_steps + 1")
    return errors


def build_server_cmd(cfg: dict, layout: dict, port: int, python: str = "python3",
                     host: str = "127.0.0.1") -> list[str]:
    """SGLang launch_server command for one layout. Everything except the layout is shared.

    host: 127.0.0.1 when the client runs on the same machine; 0.0.0.0 when it reaches the
    server through a tunnel (Step 3 replicas).
    """
    server = cfg["server"]
    cmd = [python, "-m", "sglang.launch_server",
           "--model-path", model_path(cfg, layout),
           "--tp", str(layout["tp"]),
           *(["--ep", str(layout["ep"])] if layout["ep"] else []),
           "--context-length", str(server["context_length"]),
           "--mem-fraction-static", str(server["mem_fraction_static"]),
           "--chunked-prefill-size", str(server["chunked_prefill_size"]),
           "--enable-metrics",
           "--host", host, "--port", str(port)]
    if server.get("disable_radix_cache"):
        cmd.append("--disable-radix-cache")
    if quantize_at_load(cfg, layout):
        cmd += ["--quantization", "fp8"]

    algorithm = SPEC_ALGORITHMS[layout["spec"]]
    if algorithm:
        cmd += ["--speculative-algorithm", algorithm]
        if layout["spec"] == "eagle3":
            cmd += ["--speculative-draft-model-path", cfg["speculative"]["eagle3_draft"]]
        if layout["spec"] in SPEC_WITH_STEPS:  # DSpark sets its own draft length
            cmd += ["--speculative-num-steps", str(layout["num_steps"]),
                    "--speculative-eagle-topk", str(layout["eagle_topk"]),
                    "--speculative-num-draft-tokens", str(layout["num_draft_tokens"])]

    cmd += [str(a) for a in server.get("extra_args", [])] + layout["extra_args"]
    return cmd


def build_client_cmd(cfg: dict, layout: dict, port: int, run_id: str, python: str = "python3",
                     script="bench/run_serving.py") -> list[str]:
    """bench/run_serving.py command that sweeps this layout's request rates or concurrency levels."""
    client = cfg["client"]
    if layout["request_rates"]:
        levels = ["--request-rates", *[f"{r:g}" for r in layout["request_rates"]]]
    else:
        levels = ["--concurrency", *[str(c) for c in layout["concurrency"]]]
    return [python, str(script),
            "--profile", client["profile"],
            *levels,
            "--prompts-per-level", str(client["prompts"]),
            "--port", str(port),
            "--tag", layout["id"],
            "--model", model_path(cfg, layout),
            "--run-id", run_id]


def mean_accept_len(server_log: str) -> float | None:
    """Average speculative-decoding accept length over the server's decode log lines.

    Includes the warmup requests, so treat it as approximate. None without spec decoding.
    """
    values = [float(v) for v in ACCEPT_LEN.findall(server_log)]
    return round(statistics.fmean(values), 2) if values else None


def read_summary(path) -> list[dict]:
    """Rows of a run_serving.py summary.csv, with numbers parsed and blanks as None."""
    rows = []
    with open(path, newline="") as f:
        for raw in csv.DictReader(f):
            row = {k: (float(v) if v not in ("", None) else None) for k, v in raw.items()}
            if row.get("concurrency") is not None:
                row["concurrency"] = int(row["concurrency"])
            row.setdefault("request_rate", None)
            rows.append(row)
    return rows


def level_label(row: dict) -> str:
    """'c=2' for a concurrency level, 'r=0.333' for a request rate."""
    if row.get("request_rate") is not None:
        return f"r={row['request_rate']:.3g}"
    return f"c={row.get('concurrency')}"


def judge(rows: list[dict], slo: dict) -> dict:
    """Check E2E latency against the limit at every SLO percentile.

    Judged rows: the one at slo.at_concurrency, or every row when at_concurrency is null
    (request-rate tests). passed is True when every check passes, False when any fails,
    and None when there is nothing to check (e.g. the run failed).
    """
    at = slo.get("at_concurrency")
    checks = []
    for row in rows:
        if at is not None and row.get("concurrency") != at:
            continue
        results = {}
        for p in slo_percentiles(slo):
            value = row.get(f"{p}_e2e_latency_ms")
            results[p] = None if value is None else value < slo["e2e_ms"]
        checks.append({"level": level_label(row), "results": results})

    outcomes = [ok for check in checks for ok in check["results"].values()]
    if False in outcomes:
        passed = False
    elif outcomes and None not in outcomes:
        passed = True
    else:
        passed = None
    return {"passed": passed, "percentiles": slo_percentiles(slo), "limit_ms": slo["e2e_ms"],
            "at_concurrency": at, "checks": checks}


def judge_fleet(row: dict | None, slo: dict, target_rate: float, prompts: int,
                min_rate_fraction: float = 0.95) -> dict:
    """Step 3 verdict: the fleet supports the load if all of these hold.

    - every request completed (no errors or timeouts);
    - achieved throughput is at least min_rate_fraction of the target rate, so the fleet
      kept up instead of falling behind;
    - E2E latency at every SLO percentile is under the limit.
    """
    if row is None:
        return {"passed": None, "checks": {}}
    completed = row.get("completed")
    throughput = row.get("request_throughput")
    checks = {
        "all_completed": None if completed is None else int(completed) >= prompts,
        "kept_up": None if throughput is None else throughput >= min_rate_fraction * target_rate,
    }
    for p in slo_percentiles(slo):
        value = row.get(f"{p}_e2e_latency_ms")
        checks[f"{p}_under_limit"] = None if value is None else value < slo["e2e_ms"]
    outcomes = list(checks.values())
    passed = False if False in outcomes else (True if None not in outcomes else None)
    return {"passed": passed, "checks": checks, "target_rate": target_rate,
            "achieved_rate": throughput, "completed": completed, "prompts": prompts,
            "limit_ms": slo["e2e_ms"]}


def format_table(results: list[dict]) -> str:
    """One line per layout x load level: latency numbers only (milliseconds)."""
    header = (f"{'layout':<6} {'tp':>2} {'wts':<5} {'spec':<6} {'level':>7} "
              f"{'TTFT p50':>8} {'TTFT p99':>8} {'ITL p50':>7} {'ITL p99':>7} "
              f"{'E2E p50':>7} {'E2E p90':>7} {'E2E p95':>7} {'E2E p99':>7} {'accept':>6}")
    lines = [header, "-" * len(header)]

    def ms(row, key, digits=0):
        value = row.get(key)
        return "-" if value is None else f"{value:,.{digits}f}"

    for result in results:
        layout = result["layout"]
        prefix = f"{layout['id']:<6} {layout['tp']:>2} {layout['weights']:<5} {layout['spec']:<6}"
        if result.get("error"):
            lines.append(f"{prefix} ERROR: {result['error']}")
            continue
        accept = "-" if result.get("accept_len") is None else f"{result['accept_len']:.2f}"
        for row in result["rows"]:
            lines.append(
                f"{prefix} {level_label(row):>7} "
                f"{ms(row, 'median_ttft_ms'):>8} {ms(row, 'p99_ttft_ms'):>8} "
                f"{ms(row, 'median_itl_ms', 1):>7} {ms(row, 'p99_itl_ms', 1):>7} "
                f"{ms(row, 'median_e2e_latency_ms'):>7} {ms(row, 'p90_e2e_latency_ms'):>7} "
                f"{ms(row, 'p95_e2e_latency_ms'):>7} {ms(row, 'p99_e2e_latency_ms'):>7} {accept:>6}")
        if not result["rows"]:
            lines.append(f"{prefix} no results (client exit code {result.get('client_returncode')})")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Dry run: check a test config and print the commands.")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--layouts", nargs="+", required=True, help="layout ids, e.g. L0 L2")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for layout_id in args.layouts:
        if layout_id not in cfg["layouts"]:
            continue
        layout = expand_layout(cfg, layout_id)
        print(f"# {layout_id}: {cfg['gpu']} x{layout['tp']}  {layout['note']}")
        print(shlex.join(build_server_cmd(cfg, layout, 30000)))
        print(shlex.join(build_client_cmd(cfg, layout, 30000, f"<run_id>_{layout_id}")))
        print()

    errors = validate(cfg, args.layouts)
    if errors:
        print("Not ready to run:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 1
    print("Config OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
