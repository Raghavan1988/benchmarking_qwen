#!/usr/bin/env python3
"""Step 1 of the H200 plan: the fastest single call each server layout can deliver.

Plain helpers with no Modal dependency, so they can be unit-tested and dry-run for free:
load configs/step1_latency.yaml, expand a layout, build the SGLang server and client
commands, and judge the measured latency against the SLO. bench/modal_step1.py uses
them to run the layouts on Modal.

Dry run (checks the config and prints the commands; starts nothing):
  python -m bench.step1 --layouts L0 L2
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

WEIGHTS = ("bf16", "fp8")
SPEC_ALGORITHMS = {"none": None, "eagle3": "EAGLE3", "nextn": "NEXTN"}  # config name -> SGLang name
SPEC_KEYS = ("num_steps", "eagle_topk", "num_draft_tokens")
PERCENTILES = ("p90", "p95", "p99")
PLACEHOLDER = re.compile(r"^<.*>$")
ACCEPT_LEN = re.compile(r"accept len: ([0-9.]+)")  # SGLang decode-log field for spec decoding


def load_config(path=DEFAULT_CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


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
        "weights": raw["weights"],
        "spec": raw.get("spec", "none"),
        "concurrency": list(raw.get("concurrency", cfg["client"]["concurrency"])),
        "extra_args": [str(a) for a in raw.get("extra_args", [])],
        "note": raw.get("note", ""),
    }
    for key in SPEC_KEYS:  # per-layout override, else the shared speculative default
        layout[key] = raw.get(key, cfg["speculative"][key])
    return layout


def model_path(cfg: dict, layout: dict) -> str:
    """Checkpoint to serve: the FP8 one for FP8 layouts if configured, else the BF16 one."""
    if layout["weights"] == "fp8" and cfg["models"].get("fp8"):
        return cfg["models"]["fp8"]
    return cfg["models"]["bf16"]


def quantize_at_load(cfg: dict, layout: dict) -> bool:
    """FP8 layout without an FP8 checkpoint: SGLang quantizes the BF16 weights at startup."""
    return layout["weights"] == "fp8" and not cfg["models"].get("fp8")


def validate(cfg: dict, layout_ids: list[str]) -> list[str]:
    """Return every problem that would stop these layouts from running (empty = ready).

    Only checks what the selected layouts need, so e.g. L4c (MTP heads, no draft model)
    can run before the EAGLE-3 draft path is known.
    """
    errors = []
    if not layout_ids:
        errors.append("no layouts selected")
    slo = cfg["slo"]
    if slo["percentile"] not in PERCENTILES:
        errors.append(f"slo.percentile must be one of {', '.join(PERCENTILES)}")

    for layout_id in layout_ids:
        try:
            layout = expand_layout(cfg, layout_id)
        except KeyError as e:
            errors.append(e.args[0])
            continue

        if layout["tp"] not in (1, 2, 4, 8):
            errors.append(f"{layout_id}: tp must be 1, 2, 4 or 8")
        if layout["weights"] not in WEIGHTS:
            errors.append(f"{layout_id}: weights must be one of {', '.join(WEIGHTS)}")
        if layout["spec"] not in SPEC_ALGORITHMS:
            errors.append(f"{layout_id}: spec must be one of {', '.join(SPEC_ALGORITHMS)}")
        if not layout["concurrency"] or any(int(c) < 1 for c in layout["concurrency"]):
            errors.append(f"{layout_id}: concurrency must be a list of positive integers")

        path = model_path(cfg, layout)
        if not path or is_placeholder(path):
            errors.append(f"{layout_id}: set the model id in models.bf16 / models.fp8 (now {path!r})")

        if layout["spec"] == "eagle3" and is_placeholder(cfg["speculative"].get("eagle3_draft") or "<>"):
            errors.append(f"{layout_id}: set speculative.eagle3_draft (EAGLE-3 draft model)")
        if (layout["spec"] in ("eagle3", "nextn") and layout["eagle_topk"] == 1
                and layout["num_draft_tokens"] != layout["num_steps"] + 1):
            errors.append(f"{layout_id}: with eagle_topk 1, num_draft_tokens must be num_steps + 1")
    return errors


def build_server_cmd(cfg: dict, layout: dict, port: int, python: str = "python3") -> list[str]:
    """SGLang launch_server command for one layout. Everything except the layout is shared."""
    server = cfg["server"]
    cmd = [python, "-m", "sglang.launch_server",
           "--model-path", model_path(cfg, layout),
           "--tp", str(layout["tp"]),
           "--context-length", str(server["context_length"]),
           "--mem-fraction-static", str(server["mem_fraction_static"]),
           "--chunked-prefill-size", str(server["chunked_prefill_size"]),
           "--enable-metrics",
           "--host", "127.0.0.1", "--port", str(port)]
    if server.get("disable_radix_cache"):
        cmd.append("--disable-radix-cache")
    if quantize_at_load(cfg, layout):
        cmd += ["--quantization", "fp8"]

    algorithm = SPEC_ALGORITHMS[layout["spec"]]
    if algorithm:
        cmd += ["--speculative-algorithm", algorithm]
        if layout["spec"] == "eagle3":
            cmd += ["--speculative-draft-model-path", cfg["speculative"]["eagle3_draft"]]
        cmd += ["--speculative-num-steps", str(layout["num_steps"]),
                "--speculative-eagle-topk", str(layout["eagle_topk"]),
                "--speculative-num-draft-tokens", str(layout["num_draft_tokens"])]

    cmd += [str(a) for a in server.get("extra_args", [])] + layout["extra_args"]
    return cmd


def build_client_cmd(cfg: dict, layout: dict, port: int, run_id: str, python: str = "python3",
                     script="bench/run_serving.py") -> list[str]:
    """bench/run_serving.py command that sweeps this layout's concurrency levels."""
    client = cfg["client"]
    return [python, str(script),
            "--profile", client["profile"],
            "--concurrency", *[str(c) for c in layout["concurrency"]],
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
            row["concurrency"] = int(row["concurrency"])
            rows.append(row)
    return rows


def judge(rows: list[dict], slo: dict) -> dict:
    """Pass if the SLO percentile of E2E latency is under the limit at the SLO concurrency.

    passed is None when that concurrency level has no result (e.g. the run failed).
    """
    metric = f"{slo['percentile']}_e2e_latency_ms"
    row = next((r for r in rows if r["concurrency"] == slo["at_concurrency"]), None)
    value = row.get(metric) if row else None
    passed = None if value is None else value < slo["e2e_ms"]
    return {"passed": passed, "metric": metric, "value_ms": value,
            "limit_ms": slo["e2e_ms"], "at_concurrency": slo["at_concurrency"]}


def format_table(results: list[dict]) -> str:
    """One line per layout x concurrency level, with the verdict on the SLO row."""
    header = (f"{'layout':<6} {'tp':>2} {'wts':<4} {'spec':<6} {'conc':>4} "
              f"{'TTFT p50':>8} {'TTFT p99':>8} {'ITL p50':>7} {'ITL p99':>7} "
              f"{'E2E p50':>7} {'E2E p90':>7} {'E2E p95':>7} {'E2E p99':>7} {'accept':>6}  verdict")
    lines = [header, "-" * len(header)]

    def ms(row, key, digits=0):
        value = row.get(key)
        return "-" if value is None else f"{value:,.{digits}f}"

    for result in results:
        layout = result["layout"]
        prefix = f"{layout['id']:<6} {layout['tp']:>2} {layout['weights']:<4} {layout['spec']:<6}"
        if result.get("error"):
            lines.append(f"{prefix} ERROR: {result['error']}")
            continue
        verdict = result["verdict"]
        accept = "-" if result.get("accept_len") is None else f"{result['accept_len']:.2f}"
        for row in result["rows"]:
            note = ""
            if row["concurrency"] == verdict["at_concurrency"]:
                label = {True: "PASS", False: "FAIL", None: "NO DATA"}[verdict["passed"]]
                note = f"{label} ({verdict['metric'].split('_')[0]} < {verdict['limit_ms']:,} ms)"
            lines.append(
                f"{prefix} {row['concurrency']:>4} "
                f"{ms(row, 'median_ttft_ms'):>8} {ms(row, 'p99_ttft_ms'):>8} "
                f"{ms(row, 'median_itl_ms', 1):>7} {ms(row, 'p99_itl_ms', 1):>7} "
                f"{ms(row, 'median_e2e_latency_ms'):>7} {ms(row, 'p90_e2e_latency_ms'):>7} "
                f"{ms(row, 'p95_e2e_latency_ms'):>7} {ms(row, 'p99_e2e_latency_ms'):>7} {accept:>6}  {note}")
        if not result["rows"]:
            lines.append(f"{prefix} no results (client exit code {result.get('client_returncode')})")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Dry run: check the Step 1 config and print the commands.")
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
