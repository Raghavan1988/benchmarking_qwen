# benchmarking_qwen

Benchmarks Qwen models served with SGLang and turns the results into GPU counts and cost.
The method is in [AGENTS.md](AGENTS.md); its section 0 has the current status.

## Latest result (2026-12-05)

> **Qwen3.8-27B (BF16, built-in MTP speculative decoding, SGLang 1.0) serves 1 QPS of LLM
> calls (27K input / 1K output tokens each) on 24 H200 GPUs (3 servers × 8 GPUs), at
> about 3.0 s median and 4.8 s p90 per call. With 32 H200 GPUs (4 servers), p90 is 4.2 s
> and p95 is 5.0 s. These GPU counts include no failover or headroom.**

Measured on Modal with random (Poisson) arrivals sent to one 8×H200 server at its share
of 1 QPS (Step 2, 200 calls per rate):

| H200 GPUs for 1 QPS | Servers | Load per server | E2E p50 | p90 | p95 | p99 |
|---|---|---|---|---|---|---|
| 16 | 2 | 0.5 req/s | 3.46 s | 6.73 s | 8.07 s | 9.43 s |
| 24 | 3 | 0.333 req/s | 3.04 s | 4.84 s | 5.17 s | 6.94 s |
| 32 | 4 | 0.25 req/s | 2.88 s | 4.23 s | 4.99 s | 6.39 s |

With one call at a time (Step 1), a server gives E2E p50 2.39 s and p99 3.10 s. The tail
under random arrivals comes from calls overlapping on the same server.

Confidence is medium: one run, one server, extrapolated to a fleet by even splitting. The
fleet test behind a load balancer (Step 3) is built but not run yet; Modal could not place
3 free 8×H200 servers at once. Full report, caveats and next steps:
[reports/step1_progress_2026-12-05.md](reports/step1_progress_2026-12-05.md).

**Open decision:** which percentile sets the GPU count. FP8 weights are out of scope; TP stays at 8.

### Comparison: Inkling 2 Mini (2026-12-06)

> **Inkling 2 Mini served 1 QPS on 8 H200s (2 servers × 4 GPUs behind the load balancer,
> Step 3, measured) at 2.39 s median, 3.64 s p90, 3.96 s p95 and 4.62 s p99 per call.**
> 896 of 900 calls completed; 4 prompts exceeded the 32,768-token context limit.

Step 2 numbers for the same model (26.4B total, 5.4B effective active parameters,
NVFP4 / MXFP8 weights, DSpark speculative decoding, TP 4 / EP 4 on 4×H200 servers), one
server at its share of 1 QPS with an even split:

| H200 GPUs for 1 QPS | Qwen3.8-27B E2E p50 / p90 / p95 / p99 | Inkling 2 Mini E2E p50 / p90 / p95 / p99 |
|---|---|---|
| 32 | 2.88 / 4.23 / 4.99 / 6.39 s | — |
| 24 | 3.04 / 4.84 / 5.17 / 6.94 s | — |
| 16 | 3.46 / 6.73 / 8.07 / 9.43 s | 2.03 / 3.77 / 4.52 / 5.11 s |
| 8 | — | 2.56 / 5.47 / 6.94 / 7.97 s |

Inkling 2 Mini decodes about twice as fast (DSpark accepts 6.2 tokens per step vs 3.4 for
Qwen's MTP head); prefill is about the same. Its answer quality is not measured yet, and its
weights exist only in 4- and 8-bit formats. Report:
[reports/step2_inkling_2026-12-05.md](reports/step2_inkling_2026-12-05.md).

## Repository

| Path | What it is |
|---|---|
| `AGENTS.md` | Method, rules for agents, current status (CLAUDE.md imports it) |
| `reports/` | Reviewed summaries; start here |
| `configs/step1_latency.yaml` | The Step 1 test: model ids, layouts, settings, 4 s target |
| `configs/step2_rate.yaml`, `configs/step3_fleet.yaml` | Step 2 (random arrivals, one server) and Step 3 (fleet at 1 QPS) |
| `configs/step2_inkling.yaml`, `configs/step3_inkling.yaml` | Steps 2 and 3 for Inkling 2 Mini (its own SGLang image) |
| `bench/run_serving.py` | Concurrency sweep around SGLang's serving benchmark |
| `bench/step1.py`, `bench/modal_step1.py` | Dry run, and the Modal runner for Steps 1 and 2 |
| `bench/modal_step3.py`, `bench/lb.py` | Step 3 fleet runner and its least-loaded load balancer |
| `tools/` | Capacity, cost and GPU memory formulas |
| `tests/` | Unit tests (no GPU needed) |
| `PLAN_RTX4090.md` | Earlier laptop GPU plan (paused) |

Raw results are kept out of git in `results/`. The Modal plan allows at most 10 GPUs at
a time, so Step 3 with 8-GPU servers needs a larger plan.

## Running

```bash
./run_tests.sh                                   # unit tests, no GPU needed
python -m bench.step1 --layouts L0 L4a           # free dry run: check the config, print commands
modal run bench/modal_step1.py --layouts L0      # run one layout on Modal (8×H200, about $6–10)
modal run bench/modal_step1.py --config configs/step2_rate.yaml --layouts R0   # Step 2 (about $21)
modal run bench/modal_step3.py --replicas 3      # Step 3: 3 servers at 1 QPS (about $45)
BENCH_CONFIG=configs/step2_inkling.yaml modal run bench/modal_step1.py --layouts I0   # Inkling Step 2 (4×H200, about $14)
BENCH_CONFIG=configs/step3_inkling.yaml modal run bench/modal_step3.py --layout F1    # Inkling Step 3 (2 × 4×H200, about $19)
```
