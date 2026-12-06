import copy

import pytest

from bench import step1


def flag(cmd, name):
    return cmd[cmd.index(name) + 1]


@pytest.fixture(scope="module")
def shipped():
    """The config as committed."""
    return step1.load_config()


@pytest.fixture
def cfg(shipped):
    """A copy of the committed config that a test may change."""
    return copy.deepcopy(shipped)


def test_shipped_config_has_the_planned_h200_layouts(shipped):
    assert shipped["gpu"] == "H200"
    assert {"L0", "L2", "L3"} <= set(shipped["layouts"])
    assert {lid: step1.expand_layout(shipped, lid)["tp"] for lid in ("L0", "L2", "L3")} == \
        {"L0": 8, "L2": 8, "L3": 4}
    assert shipped["slo"] == {"e2e_ms": 4000, "percentile": "p99", "at_concurrency": 1}


def test_shipped_config_is_ready_for_every_layout(shipped):
    assert shipped["models"]["bf16"] == "Qwen/Qwen3.8-27B"
    assert step1.validate(shipped, list(shipped["layouts"])) == []


def test_placeholder_model_id_blocks_the_run(cfg):
    cfg["models"]["bf16"] = "<QWEN_27B_MODEL_ID>"
    assert any("models.bf16" in e for e in step1.validate(cfg, ["L0"]))


def test_draft_path_only_required_by_eagle3_layouts(cfg):
    assert cfg["speculative"]["eagle3_draft"] is None
    assert step1.validate(cfg, ["L2"]) == []        # NEXTN uses the model's own MTP head
    cfg["layouts"]["L2"]["spec"] = "eagle3"
    assert any("eagle3_draft" in e for e in step1.validate(cfg, ["L2"]))


def test_unknown_layout_and_empty_selection_are_errors(cfg):
    assert any("unknown layout" in e for e in step1.validate(cfg, ["L9"]))
    assert step1.validate(cfg, []) == ["no layouts selected"]


def test_topk1_needs_draft_tokens_equal_steps_plus_one(cfg):
    cfg["layouts"]["L2"]["num_steps"] = 4  # num_draft_tokens stays at the default 4
    assert any("num_steps + 1" in e for e in step1.validate(cfg, ["L2"]))


def test_layout_defaults_and_overrides(cfg):
    l2 = step1.expand_layout(cfg, "L2")
    assert (l2["num_steps"], l2["num_draft_tokens"], l2["concurrency"]) == (3, 4, [1])
    l4b = step1.expand_layout(cfg, "L4b")
    assert (l4b["num_steps"], l4b["num_draft_tokens"]) == (5, 6)
    assert step1.expand_layout(cfg, "L0")["concurrency"] == [1, 2]


def test_shipped_layouts_all_use_spec_decoding(shipped):
    assert all(step1.expand_layout(shipped, lid)["spec"] != "none" for lid in shipped["layouts"])


def test_server_cmd_without_spec_decoding(cfg):
    cfg["layouts"]["X"] = {"tp": 8, "weights": "bf16", "spec": "none"}  # still supported, not in the plan
    cmd = step1.build_server_cmd(cfg, step1.expand_layout(cfg, "X"), 30000)
    assert cmd[1:3] == ["-m", "sglang.launch_server"]
    assert flag(cmd, "--model-path") == "Qwen/Qwen3.8-27B"
    assert flag(cmd, "--tp") == "8"
    assert flag(cmd, "--chunked-prefill-size") == "8192"
    assert "--disable-radix-cache" in cmd
    assert "--quantization" not in cmd
    assert "--speculative-algorithm" not in cmd


def test_fp8_quantizes_at_load_without_an_fp8_checkpoint(cfg):
    cfg["models"]["fp8"] = None
    cmd = step1.build_server_cmd(cfg, step1.expand_layout(cfg, "L3"), 30000)
    assert flag(cmd, "--model-path") == "Qwen/Qwen3.8-27B"
    assert flag(cmd, "--quantization") == "fp8"
    assert flag(cmd, "--tp") == "4"


def test_fp8_checkpoint_is_used_when_configured(cfg):
    cmd = step1.build_server_cmd(cfg, step1.expand_layout(cfg, "L2"), 30000)
    assert flag(cmd, "--model-path") == "Qwen/Qwen3.8-27B-FP8"
    assert "--quantization" not in cmd


def test_nextn_flags(cfg):
    nextn = step1.build_server_cmd(cfg, step1.expand_layout(cfg, "L4b"), 30000)
    assert flag(nextn, "--speculative-algorithm") == "NEXTN"
    assert flag(nextn, "--speculative-num-steps") == "5"
    assert flag(nextn, "--speculative-num-draft-tokens") == "6"
    assert "--speculative-draft-model-path" not in nextn


def test_eagle3_flags(cfg):  # supported, though no EAGLE-3 draft exists for this model
    cfg["speculative"]["eagle3_draft"] = "org/draft"
    cfg["layouts"]["L2"]["spec"] = "eagle3"
    eagle = step1.build_server_cmd(cfg, step1.expand_layout(cfg, "L2"), 30000)
    assert flag(eagle, "--speculative-algorithm") == "EAGLE3"
    assert flag(eagle, "--speculative-draft-model-path") == "org/draft"


def test_extra_args_are_appended(cfg):
    cfg["server"]["extra_args"] = ["--cuda-graph-max-bs", 8]
    cfg["layouts"]["L0"]["extra_args"] = ["--attention-backend", "fa3"]
    cmd = step1.build_server_cmd(cfg, step1.expand_layout(cfg, "L0"), 30000)
    assert cmd[-4:] == ["--cuda-graph-max-bs", "8", "--attention-backend", "fa3"]


def test_client_cmd(cfg):
    cmd = step1.build_client_cmd(cfg, step1.expand_layout(cfg, "L0"), 30000, "grp_L0", python="py")
    assert cmd[:2] == ["py", "bench/run_serving.py"]
    assert flag(cmd, "--profile") == "L"
    assert cmd[cmd.index("--concurrency") + 1:cmd.index("--prompts-per-level")] == ["1", "2"]
    assert flag(cmd, "--prompts-per-level") == "30"
    assert flag(cmd, "--run-id") == "grp_L0"
    assert flag(cmd, "--tag") == "L0"


def test_mean_accept_len():
    log = ("Decode batch, #running-req: 1, accept len: 3.00, accept rate: 0.75, gen throughput: 1\n"
           "Decode batch, #running-req: 1, accept len: 2.50, accept rate: 0.62, gen throughput: 1\n")
    assert step1.mean_accept_len(log) == 2.75
    assert step1.mean_accept_len("Decode batch, #running-req: 1, gen throughput: 1") is None


SLO = {"e2e_ms": 4000, "percentile": "p99", "at_concurrency": 1}


@pytest.mark.parametrize("p99,passed", [(3999.0, True), (4000.0, False), (4500.0, False)])
def test_judge_is_strictly_under_the_limit(p99, passed):
    rows = [{"concurrency": 1, "p99_e2e_latency_ms": p99}, {"concurrency": 2, "p99_e2e_latency_ms": 1.0}]
    verdict = step1.judge(rows, SLO)
    assert verdict["passed"] is passed
    assert verdict["value_ms"] == p99


def test_judge_without_data():
    assert step1.judge([], SLO)["passed"] is None
    assert step1.judge([{"concurrency": 1, "p99_e2e_latency_ms": None}], SLO)["passed"] is None


def test_read_summary_and_table(tmp_path, cfg):
    path = tmp_path / "summary.csv"
    path.write_text("concurrency,median_ttft_ms,p99_e2e_latency_ms,completed\n1,812.5,3900.2,30\n2,,4100,30\n")
    rows = step1.read_summary(path)
    assert rows[0] == {"concurrency": 1, "median_ttft_ms": 812.5, "p99_e2e_latency_ms": 3900.2, "completed": 30.0}
    assert rows[1]["median_ttft_ms"] is None

    ok = {"layout": step1.expand_layout(cfg, "L0"), "rows": rows, "accept_len": 2.8,
          "verdict": step1.judge(rows, SLO)}
    failed = {"layout": step1.expand_layout(cfg, "L3"), "error": "RuntimeError: server exited"}
    table = step1.format_table([ok, failed])
    assert "PASS (p99 < 4,000 ms)" in table
    assert "ERROR: RuntimeError: server exited" in table
