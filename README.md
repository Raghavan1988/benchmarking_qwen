# benchmarking_qwen

Benchmarks Qwen models served with SGLang and turns the results into GPU counts and cost.
The method is in [AGENTS.md](AGENTS.md); its section 0 has the current status.

## Latest result (2026-12-05)

**Qwen3.8-27B on 8×H200 keeps one LLM call under 4 s at p99.** The call is 27,000 input and
1,000 output tokens. The layout is BF16 weights, tensor parallelism 8, and the model's
built-in MTP speculative decoding on SGLang 1.0.0, run on Modal.

| Concurrent requests | E2E p50 | E2E p95 | E2E p99 | Throughput per 8-GPU replica | H200s per 1 QPS of LLM calls |
|---|---|---|---|---|---|
| 1 | 2.39 s | 3.00 s | **3.10 s** (pass) | 0.409 req/s | **24** |
| 2 | 2.99 s | 3.97 s | 4.21 s (over 4 s) | 0.633 req/s | 16 if the target is p90 or p95 |

Confidence is medium-low: it is a per-call benchmark at fixed concurrency, 30 requests per
level, one run. Full report, caveats and next steps:
[reports/step1_progress_2026-12-05.md](reports/step1_progress_2026-12-05.md).

**Open decision:** whether the 4 s target is p90 or p99 (16 vs 24 H200s per 1 QPS). A steady
random-arrival test (Step 2) is running to confirm the count. FP8 weights are out of scope.

## Repository

| Path | What it is |
|---|---|
| `AGENTS.md` | Method, rules for agents, current status (CLAUDE.md imports it) |
| `reports/` | Reviewed summaries; start here |
| `configs/step1_latency.yaml` | The Step 1 test: model ids, layouts, settings, 4 s pass rule |
| `bench/run_serving.py` | Concurrency sweep around SGLang's serving benchmark |
| `bench/step1.py`, `bench/modal_step1.py` | Step 1 dry run and Modal runner |
| `tools/` | Capacity, cost and GPU memory formulas |
| `tests/` | Unit tests (no GPU needed) |
| `PLAN_RTX4090.md` | Earlier laptop GPU plan (paused) |

Raw results are kept out of git in `results/`.

## Running

```bash
./run_tests.sh                                   # unit tests, no GPU needed
python -m bench.step1 --layouts L0 L4a           # free dry run: check the config, print commands
modal run bench/modal_step1.py --layouts L0      # run one layout on Modal (8×H200, about $6–10)
```
