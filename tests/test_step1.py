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
    assert set(shipped["layouts"]) == {"L0", "L4a", "L4b"}
    assert all(step1.expand_layout(shipped, lid)["tp"] == 8 for lid in shipped["layouts"])
    assert shipped["slo"] == {"e2e_ms": 4000, "percentile": "p99", "at_concurrency": 1}


def test_shipped_config_is_ready_for_every_layout(shipped):
    assert shipped["models"]["bf16"] == "Qwen/Qwen3.8-27B"
    assert step1.validate(shipped, list(shipped["layouts"])) == []


def test_placeholder_model_id_blocks_the_run(cfg):
    cfg["models"]["bf16"] = "<QWEN_27B_MODEL_ID>"
    assert any("models.bf16" in e for e in step1.validate(cfg, ["L0"]))


def test_draft_path_only_required_by_eagle3_layouts(cfg):
    assert cfg["speculative"]["eagle3_draft"] is None
    assert step1.validate(cfg, ["L0"]) == []        # NEXTN uses the model's own MTP head
    cfg["layouts"]["L0"]["spec"] = "eagle3"
    assert any("eagle3_draft" in e for e in step1.validate(cfg, ["L0"]))


def test_unknown_layout_and_empty_selection_are_errors(cfg):
    assert any("unknown layout" in e for e in step1.validate(cfg, ["L9"]))
    assert step1.validate(cfg, []) == ["no layouts selected"]


def test_topk1_needs_draft_tokens_equal_steps_plus_one(cfg):
    cfg["layouts"]["L0"]["num_steps"] = 4  # num_draft_tokens stays at the default 4
    assert any("num_steps + 1" in e for e in step1.validate(cfg, ["L0"]))


def test_layout_defaults_and_overrides(cfg):
    l4a = step1.expand_layout(cfg, "L4a")
    assert (l4a["num_steps"], l4a["num_draft_tokens"], l4a["concurrency"]) == (2, 3, [1])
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


def test_shipped_layouts_are_all_bf16(shipped):  # FP8 is out of scope by decision
    assert all(step1.expand_layout(shipped, lid)["weights"] == "bf16" for lid in shipped["layouts"])


def test_fp8_quantizes_at_load_without_an_fp8_checkpoint(cfg):  # still supported, not planned
    cfg["models"]["fp8"] = None
    cfg["layouts"]["X"] = {"tp": 4, "weights": "fp8", "spec": "nextn"}
    cmd = step1.build_server_cmd(cfg, step1.expand_layout(cfg, "X"), 30000)
    assert flag(cmd, "--model-path") == "Qwen/Qwen3.8-27B"
    assert flag(cmd, "--quantization") == "fp8"
    assert flag(cmd, "--tp") == "4"


def test_fp8_checkpoint_is_used_when_configured(cfg):
    cfg["models"]["fp8"] = "Qwen/Qwen3.8-27B-FP8"
    cfg["layouts"]["X"] = {"tp": 8, "weights": "fp8", "spec": "nextn"}
    cmd = step1.build_server_cmd(cfg, step1.expand_layout(cfg, "X"), 30000)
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
    cfg["layouts"]["L0"]["spec"] = "eagle3"
    eagle = step1.build_server_cmd(cfg, step1.expand_layout(cfg, "L0"), 30000)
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
    assert verdict["checks"] == [{"level": "c=1", "results": {"p99": passed}}]  # only the SLO concurrency


def test_judge_every_rate_at_several_percentiles():
    slo = {"e2e_ms": 4000, "percentile": ["p90", "p99"], "at_concurrency": None}
    rows = [{"concurrency": None, "request_rate": 0.25, "p90_e2e_latency_ms": 3000.0, "p99_e2e_latency_ms": 3500.0},
            {"concurrency": None, "request_rate": 0.5, "p90_e2e_latency_ms": 3900.0, "p99_e2e_latency_ms": 5200.0}]
    verdict = step1.judge(rows, slo)
    assert verdict["checks"] == [{"level": "r=0.25", "results": {"p90": True, "p99": True}},
                                 {"level": "r=0.5", "results": {"p90": True, "p99": False}}]
    assert verdict["passed"] is False


def test_judge_without_data():
    assert step1.judge([], SLO)["passed"] is None
    assert step1.judge([{"concurrency": 1, "p99_e2e_latency_ms": None}], SLO)["passed"] is None


def test_read_summary_and_table(tmp_path, cfg):
    path = tmp_path / "summary.csv"
    path.write_text("concurrency,median_ttft_ms,p99_e2e_latency_ms,completed\n1,812.5,3900.2,30\n2,,4100,30\n")
    rows = step1.read_summary(path)
    assert rows[0] == {"concurrency": 1, "request_rate": None, "median_ttft_ms": 812.5,
                       "p99_e2e_latency_ms": 3900.2, "completed": 30.0}
    assert rows[1]["median_ttft_ms"] is None

    ok = {"layout": step1.expand_layout(cfg, "L0"), "rows": rows, "accept_len": 2.8,
          "verdict": step1.judge(rows, SLO)}
    failed = {"layout": step1.expand_layout(cfg, "L4a"), "error": "RuntimeError: server exited"}
    table = step1.format_table([ok, failed])
    assert "3,900" in table                      # numbers only, no verdict labels
    assert "PASS" not in table and "FAIL" not in table
    assert "ERROR: RuntimeError: server exited" in table


@pytest.fixture(scope="module")
def step2():
    return step1.load_config(step1.ROOT / "configs" / "step2_rate.yaml")


def test_step2_builds_on_step1(step2, shipped):
    assert step2["models"] == shipped["models"]          # inherited
    assert step2["modal"] == shipped["modal"]
    assert step2["client"]["profile"] == "L"             # inherited inside a merged section
    assert step2["client"]["prompts"] == 200             # overridden
    assert set(step2["layouts"]) == {"R0"}               # layouts replaced, not merged
    assert step2["slo"] == {"e2e_ms": 4000, "percentile": ["p90", "p99"], "at_concurrency": None}
    assert step1.validate(step2, ["R0"]) == []


def test_step2_layout_matches_l0_and_sends_poisson_rates(step2, shipped):
    r0, l0 = step1.expand_layout(step2, "R0"), step1.expand_layout(shipped, "L0")
    assert step1.build_server_cmd(step2, r0, 30000) == step1.build_server_cmd(shipped, l0, 30000)
    cmd = step1.build_client_cmd(step2, r0, 30000, "grp_R0")
    assert cmd[cmd.index("--request-rates") + 1:cmd.index("--prompts-per-level")] == ["0.25", "0.333", "0.5"]
    assert "--concurrency" not in cmd
    assert flag(cmd, "--prompts-per-level") == "200"


def test_rate_layouts_need_every_level_judged(step2):
    step2 = copy.deepcopy(step2)
    step2["slo"]["at_concurrency"] = 1
    assert any("at_concurrency: null" in e for e in step1.validate(step2, ["R0"]))


def test_bad_percentile_and_rate_are_errors(step2):
    step2 = copy.deepcopy(step2)
    step2["slo"]["percentile"] = ["p90", "p50"]
    step2["layouts"]["R0"]["request_rates"] = [0.25, 0]
    errors = step1.validate(step2, ["R0"])
    assert any("slo.percentile" in e for e in errors)
    assert any("request_rates must be positive" in e for e in errors)


def test_table_shows_rates(step2, tmp_path):
    path = tmp_path / "summary.csv"
    path.write_text("concurrency,request_rate,p90_e2e_latency_ms,p99_e2e_latency_ms\n,0.333,3500,4500\n")
    rows = step1.read_summary(path)
    assert rows[0]["concurrency"] is None and rows[0]["request_rate"] == 0.333
    result = {"layout": step1.expand_layout(step2, "R0"), "rows": rows, "accept_len": None,
              "verdict": step1.judge(rows, step2["slo"])}
    assert "r=0.333" in step1.format_table([result])
    assert "3,500" in step1.format_table([result]) and "4,500" in step1.format_table([result])


# --- Step 3: fleet test ---------------------------------------------------------------

def test_step3_config_builds_on_step1():
    cfg = step1.load_config("configs/step3_fleet.yaml")
    assert step1.validate(cfg, ["F0"]) == []
    layout = step1.expand_layout(cfg, "F0")
    assert (layout["tp"], layout["spec"], layout["weights"]) == (8, "nextn", "bf16")
    assert layout["request_rates"] == [1.0]
    assert layout["max_inflight"] == 5
    assert layout["replicas"] >= 1
    assert cfg["models"]["bf16"] == "Qwen/Qwen3.8-27B"
    assert step1.slo_percentiles(cfg["slo"]) == ["p90", "p99"]
    assert set(cfg["layouts"]) == {"F0"}


def test_bad_replicas_or_cap_is_rejected(cfg):
    cfg["slo"]["at_concurrency"] = None
    cfg["layouts"]["X"] = {"tp": 8, "weights": "bf16", "spec": "nextn", "request_rates": [1.0],
                           "replicas": 0, "max_inflight": 0}
    errors = step1.validate(cfg, ["X"])
    assert any("replicas" in e for e in errors)
    assert any("max_inflight" in e for e in errors)


def _fleet_row(**over):
    row = {"completed": 900, "request_throughput": 0.98,
           "p90_e2e_latency_ms": 3200.0, "p99_e2e_latency_ms": 3900.0}
    row.update(over)
    return row


def test_judge_fleet_passes_when_all_checks_hold():
    slo = {"e2e_ms": 4000, "percentile": ["p90", "p99"]}
    verdict = step1.judge_fleet(_fleet_row(), slo, target_rate=1.0, prompts=900)
    assert verdict["passed"] is True
    assert all(verdict["checks"].values())


def test_judge_fleet_fails_on_tail_falling_behind_or_dropped_requests():
    slo = {"e2e_ms": 4000, "percentile": ["p90", "p99"]}
    assert step1.judge_fleet(_fleet_row(p99_e2e_latency_ms=4100.0), slo, 1.0, 900)["checks"]["p99_under_limit"] is False
    assert step1.judge_fleet(_fleet_row(request_throughput=0.9), slo, 1.0, 900)["passed"] is False
    assert step1.judge_fleet(_fleet_row(completed=899), slo, 1.0, 900)["passed"] is False
    assert step1.judge_fleet(None, slo, 1.0, 900)["passed"] is None


def test_server_host_defaults_to_localhost_and_can_open_for_tunnel(shipped):
    layout = step1.expand_layout(shipped, "L0")
    assert flag(step1.build_server_cmd(shipped, layout, 30000), "--host") == "127.0.0.1"
    assert flag(step1.build_server_cmd(shipped, layout, 30000, host="0.0.0.0"), "--host") == "0.0.0.0"


INKLING = step1.ROOT / "configs" / "step2_inkling.yaml"


def test_inkling_config_is_ready_and_builds_the_cookbook_command():
    cfg = step1.load_config(INKLING)
    assert step1.validate(cfg, ["I0"]) == []
    assert cfg["modal"]["sglang_image"] == "lmsysorg/sglang:inkling-2-mini"
    assert cfg["modal"]["volumes"]["hf_cache"] == "qwen-bench-hf-cache"  # rest comes from base
    layout = step1.expand_layout(cfg, "I0")
    assert layout["request_rates"] == [0.25, 0.5, 1.0]
    cmd = step1.build_server_cmd(cfg, layout, 30000)
    assert flag(cmd, "--model-path") == "thinkingmachines/Inkling-2-Mini"
    assert (flag(cmd, "--tp"), flag(cmd, "--ep")) == ("4", "4")
    assert flag(cmd, "--speculative-algorithm") == "DSPARK"
    assert flag(cmd, "--attention-backend") == "fa4"
    assert "--quantization" not in cmd


def test_dspark_takes_no_draft_length_flags(cfg):
    cfg["models"]["nvfp4"] = "org/model"
    cfg["layouts"]["X"] = {"tp": 4, "ep": 4, "weights": "nvfp4", "spec": "dspark"}
    assert step1.validate(cfg, ["X"]) == []
    cmd = step1.build_server_cmd(cfg, step1.expand_layout(cfg, "X"), 30000)
    assert not any(a.startswith("--speculative-num") or a == "--speculative-eagle-topk" for a in cmd)


def test_nvfp4_layout_needs_its_own_checkpoint(cfg):
    cfg["layouts"]["X"] = {"tp": 4, "weights": "nvfp4", "spec": "dspark"}
    assert any("models.nvfp4" in e for e in step1.validate(cfg, ["X"]))


def test_ep_is_optional_and_checked(cfg):
    assert "--ep" not in step1.build_server_cmd(cfg, step1.expand_layout(cfg, "L0"), 30000)
    cfg["layouts"]["X"] = {"tp": 8, "ep": 3, "weights": "bf16", "spec": "nextn"}
    assert any("ep must be" in e for e in step1.validate(cfg, ["X"]))
