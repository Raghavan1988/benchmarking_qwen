import json

from bench.run_serving import PROFILES, SUMMARY_KEYS, build_cmd, num_prompts, summarize


def flag(cmd, name):
    return cmd[cmd.index(name) + 1]


def test_profiles_match_plan():
    assert PROFILES == {"S": (2048, 256), "M": (8192, 512), "L": (27000, 1000)}


def test_num_prompts_default_and_override():
    assert num_prompts(1) == 10
    assert num_prompts(8) == 32
    assert num_prompts(8, prompts_per_level=50) == 50


def test_build_cmd_forces_fixed_lengths():
    cmd = build_cmd(30010, "Qwen/Qwen3-8B-FP8", 8192, 512, 32, 8, "out.jsonl")
    assert cmd[1:3] == ["-m", "sglang.benchmark.serving"]
    assert flag(cmd, "--random-input-len") == "8192"
    assert flag(cmd, "--random-output-len") == "512"
    assert flag(cmd, "--random-range-ratio") == "1"
    assert flag(cmd, "--max-concurrency") == "8"
    assert flag(cmd, "--num-prompts") == "32"
    assert flag(cmd, "--port") == "30010"
    assert "--disable-ignore-eos" not in cmd  # output length stays forced


def test_summarize_uses_last_line_and_known_keys():
    older = json.dumps({"request_throughput": 9.9})
    latest = json.dumps({"request_throughput": 1.5, "median_ttft_ms": 120.0, "extra": "x"})
    row = summarize(f"{older}\n{latest}\n", 4)
    assert row["concurrency"] == 4
    assert row["request_throughput"] == 1.5
    assert row["median_ttft_ms"] == 120.0
    assert "extra" not in row
    assert set(row) == {"concurrency", "request_rate", *SUMMARY_KEYS}
    assert row["request_rate"] is None
    assert row["p99_e2e_latency_ms"] is None


def test_build_cmd_request_rate_uses_poisson_arrivals_without_a_cap():
    cmd = build_cmd(30010, "m", 27000, 1000, 200, None, "out.jsonl", request_rate=1 / 3)
    assert flag(cmd, "--request-rate") == "0.333333"
    assert "--max-concurrency" not in cmd
    assert flag(cmd, "--num-prompts") == "200"


def test_summarize_records_the_request_rate():
    row = summarize(json.dumps({"total_input_tokens": 5400000}), None, 0.25)
    assert (row["concurrency"], row["request_rate"], row["total_input_tokens"]) == (None, 0.25, 5400000)
