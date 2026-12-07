# AGENTS.md — Qwen-on-SGLang Benchmarking Framework

This file tells an agent (human or AI) working in this repo **what we are measuring, why, and how**.
The goal is a repeatable, defensible method for benchmarking **Qwen series models served with SGLang**
and turning the results into **GPU capacity and cost estimates** for a production workload.

> Scope rule: keep everything in this repo generic. Do not put company names, internal product names,
> internal dashboards/URLs, member/user data, or internal pricing in code, configs, or reports.
> Use placeholders (`<WORKLOAD_NAME>`, `<GPU_COST_PER_YEAR>`) and keep real values in an untracked `.env`/`local/` config.

---

## 0. Current status (as of 2026-12-06)

Read this first; the sections after it describe the full method, most of which is still ahead.

**Active track: Qwen3.8-27B on H200, run on Modal.** The question is how many H200s keep every
LLM call (27,000 input / 1,000 output tokens, the p90 shape) near **4 s end to end** at 1 QPS.
The user accepts 4.x s; report latency as plain numbers, without pass/fail labels. Full write-up: [reports/step1_progress_2026-12-05.md](reports/step1_progress_2026-12-05.md).

| Item | State |
|------|-------|
| Model | `Qwen/Qwen3.8-27B`, BF16 only (FP8 out of scope by decision); speculative decoding uses the model's built-in MTP head (SGLang `NEXTN`). No EAGLE-3 draft exists for this model. |
| Serving stack | SGLang 1.0.0, image `lmsysorg/sglang:v1.0.0`, pinned in `configs/step1_latency.yaml` |
| Step 1 (fastest single call, fixed concurrency) | **L0 done:** BF16, TP 8, MTP → E2E p99 **3.10 s** at 1 call at a time, 4.21 s at 2 |
| Step 2 (Poisson arrivals on one server at its share of 1 QPS) | **Done:** E2E p50 / p90 / p95 / p99 = 2.88 / 4.23 / 4.99 / 6.39 s at 0.25 req/s; 3.04 / 4.84 / 5.17 / 6.94 s at 0.333; 3.46 / 6.73 / 8.07 / 9.43 s at 0.5 |
| **Executive statement** | **24 H200s (3 servers) serve 1 QPS at ~3.0 s median, 4.8 s p90 per call; 32 H200s (4 servers) give 4.2 s p90, 5.0 s p95.** p99 stays above 6 s at both sizes. No failover or headroom included. |
| Step 3 (fleet of N servers behind `bench/lb.py` at 1 QPS) | Built (`bench/modal_step3.py`, `configs/step3_fleet.yaml`); the first attempt was stopped because Modal placed only 1 of 3 8×H200 servers. The Modal plan allows at most 10 GPUs at a time, so fleets of 8-GPU servers need a larger plan. |
| Comparison: Inkling 2 Mini | **Step 3 done** (`configs/step3_inkling.yaml`): 2 servers (8 H200s) behind `bench/lb.py` at 1 QPS, 900 calls: E2E p50 / p90 / p95 / p99 = **2.39 / 3.64 / 3.96 / 4.62 s**; 896 of 900 completed (4 prompts exceeded the 32,768-token context after re-tokenization). **Step 2 done** (`configs/step2_inkling.yaml`, image `lmsysorg/sglang:inkling-2-mini`): NVFP4 / MXFP8 weights, TP 4 / EP 4 on 4×H200, DSpark speculative decoding (accept length 6.2). E2E p50 / p90 / p95 / p99 = 2.03 / 3.77 / 4.52 / 5.11 s at 0.25 req/s (16 H200s per 1 QPS); 2.56 / 5.47 / 6.94 / 7.97 s at 0.5 (8 H200s); 5.80 / 15.31 / 18.13 / 21.69 s at 1.0 (overloaded). Quality not measured. Report (Steps 2 and 3): [reports/step2_inkling_2026-12-05.md](reports/step2_inkling_2026-12-05.md) |
| Not run yet | Qwen Step 3 fleet test (needs more than 10 GPUs); L4a/b (MTP draft length); request-level replay; 1-hour soak; Inkling 2 Mini quality check; Inkling Step 3 rerun with a larger context limit |
| Decisions made | Qwen3.8-27B (not 3.5); BF16 only, no FP8; spec decoding always on; TP 8 only; 4.x s latency is acceptable |
| Decisions pending | Which percentile (p90 / p95 / p99) sets the GPU count; whether Inkling 2 Mini (4- and 8-bit weights only) is a candidate despite the BF16-only decision |
| Confidence | Medium: random-arrival benchmark on one server, extrapolated to a fleet by even splitting; 200 requests per rate, one run |

**Earlier track (paused):** RTX 4090 laptop plan in [PLAN_RTX4090.md](PLAN_RTX4090.md). The Qwen3-8B-FP8
profile-M sweep finished concurrency 1 and 2, then the GPU faulted at concurrency 4 (not resolved).

**How to work on the active track** (commands in §10):
1. Change layouts or settings only in the configs (`step1_latency.yaml`; `step2_rate.yaml`,
   `step3_fleet.yaml` and `step2_inkling.yaml` build on it with `base:`; `step3_inkling.yaml`
   builds on `step2_inkling.yaml`). A config with its own
   `modal.sglang_image` runs with `BENCH_CONFIG=<config>` set, because Modal picks the image
   when it loads the runner.
2. Dry-run first (free): `python -m bench.step1 --config <config> --layouts <ids>`.
3. Run on Modal only with the user's go-ahead. An 8×H200 server costs about $36/hour: a Step 1
   layout about $6–10, Step 2 about $21, and Step 3 about $15 per server. A 4×H200 server costs
   about $18/hour; the Inkling 2 Mini Step 2 cost about $14 and Step 3 (2 servers) about $19. The plan's limit is 10 GPUs at a time.
4. Add results to a dated report in `reports/`; keep raw results in `results/` (gitignored).

---

## 1. Why this exists (lessons that shape the design)

Earlier capacity estimates for a multi-call LLM feature taught us these lessons, and the framework is built around them:

1. **Measure the end-user request, not just one LLM call.** A single user-facing request may fan out
   into several *sequential* LLM calls (agentic / tool-use loops; e.g. p50 = 3, p90 = 6, p99 = 10 calls).
   Benchmarking one call and multiplying by N gave only *medium-to-low* confidence. Latency stacks up
   across sequential calls, and the KV/prefix cache behaves differently when calls share context.
2. **Size for the tail (P90/P99), not the mean.** Input tokens per call can be heavy (~25K+), and
   per-request totals vary a lot (p50 ≈ 50K and p99 ≈ 215K cumulative input tokens). Use P90 token counts as the sizing point
   and P99 as a stress case.
3. **Load matters more than you expect.** A benchmark with only 1–2 concurrent users leaves batching
   and throughput untested. Always sweep concurrency and request rate until latency SLOs break.
4. **Speculative decoding can halve GPU count** (in prior runs, per-replica throughput went from
   ~0.32 → ~0.55 req/s at TP=8 for 25K-in / 1K-out). Every model must be benchmarked with and without it.
5. **Capacity ≠ benchmark throughput.** Add multi-site failover (N sites, survive the loss of 1),
   a headroom buffer (~25%), and round up to whole replicas.
6. **Keep evaluation traffic separate.** Offline evals and self-improvement loops can exhaust capacity;
   size production without eval traffic and give evals their own deployment.
7. **Validate with a stress test** at simulated peak before trusting any number.
8. **Compare against a managed-API baseline** on the same workload (annual cost per unit of capacity),
   so the self-hosted decision is cost-justified.

---

## 2. Objectives & deliverables

| # | Deliverable | Description |
|---|-------------|-------------|
| D1 | Workload model | Traffic → LLM calls/s → input/output tokens/s at P50/P90/P99 |
| D2 | Per-call benchmark | Latency (TTFT, TPOT/ITL, E2E) and throughput per replica layout |
| D3 | Per-request benchmark | Multi-call workflow replay: E2E latency for the whole request |
| D4 | Saturation curves | Throughput vs. latency across concurrency / request-rate sweeps |
| D5 | Capacity model | GPUs needed per site and in total, with failover + headroom |
| D6 | Cost model | Annual self-hosted cost vs. managed-API baselines, hybrid splits |
| D7 | Quality check | Accuracy parity across configs (quantization / spec decoding must not regress quality) |
| D8 | Report | One summary per model/config with confidence level and caveats |

---

## 3. Models under test

Benchmark a **matrix**, not one model. Pin exact model revisions in `configs/models.yaml`.

| Class | Examples (Qwen series) | Notes |
|-------|------------------------|-------|
| Small dense | Qwen3-4B, Qwen3-8B | Candidates for routing / cheap sub-calls; draft models |
| Mid dense | Qwen3-14B, Qwen3-32B, newer ~27B dense releases | Main workhorse candidates |
| MoE | Qwen3-30B-A3B, Qwen3-Next-80B-A3B, Qwen3-235B-A22B | High throughput per GPU; test EP/DP-attention |
| Quantized | FP8 / AWQ / GPTQ variants of the above | Must pass D7 quality parity |

Speculative decoding options per model:
- **Built-in MTP heads** (when the model ships them) → SGLang `NEXTN`/MTP path.
  Qwen3.8-27B ships one MTP layer (`mtp_num_hidden_layers: 1`); this is the path in use.
- **EAGLE / EAGLE-3 draft heads** → `--speculative-algorithm EAGLE` / `EAGLE3`.
- **Small Qwen as draft model** (standalone draft) where supported.

---

## 4. Hardware & layouts

- Target accelerator: a single GPU SKU per run (e.g. 80–141 GB HBM class). Record SKU, driver, CUDA, NCCL, GPU interconnect type.
- Layouts to sweep per model: `TP ∈ {1, 2, 4, 8}`, optional `DP` (multiple replicas per node via router),
  and for MoE: `--enable-dp-attention`, expert parallelism.
- Memory budget = **weights + KV cache + activations/overhead**. Pre-compute it (`tools/mem_calc.py`) to prune
  layouts that cannot hold the target context × concurrency.

---

## 5. Workload model (D1)

All inputs are parameters in `configs/workload.yaml` — never hard-code them.

```
peak_request_qps     = base_peak_qps × ramp_fraction × trigger_rate
llm_calls_per_sec    = peak_request_qps × calls_per_request(P90)
input_tokens_per_sec = llm_calls_per_sec × input_tokens_per_call(P90)
output_tokens_per_sec= llm_calls_per_sec × output_tokens_per_call(P90)
```

Worked example (illustrative numbers):

| Input | Value |
|-------|-------|
| base peak QPS | 117 |
| ramp fraction | 1% |
| trigger rate | 10% |
| → request QPS | 0.117 |
| calls per request (P90) | 6 |
| → LLM calls/s | 0.702 (≈ 42 / min) |
| input tokens per call (P90, rounded) | 27,000 |
| output tokens per call (P90, rounded) | 1,000 |
| → input tok/s | ~18,954 |
| → output tok/s | ~702 |

Also record: system-prompt / shared-prefix length (drives radix-cache hit rate), turns per conversation,
and the distribution (not just percentiles) of input/output lengths so it can be replayed.

---

## 6. Benchmark plan

### Phase 0 — Environment & reproducibility
- Pin SGLang version, container image digest, model revision, GPU driver/CUDA.
- Every run writes a `run_manifest.json` (git SHA, full server args, client args, hardware info, timestamps).
- Warm up (≥ 20 requests) before measuring; discard warmup.

### Phase 1 — Single-call microbenchmarks (D2)
- `sglang.bench_one_batch` / `bench_offline_throughput`: raw prefill & decode throughput per layout.
- `sglang.bench_serving` with **fixed shapes** matching the workload:
  - `random-input-len = P90 input`, `random-output-len = P90 output`, `random-range-ratio = 1`
  - force output length (ignore EOS) so decode cost is controlled.
- Repeat at P50 and P99 shapes.

### Phase 2 — Saturation sweeps (D4)
- Sweep `--max-concurrency ∈ {1, 2, 4, 8, 16, 32, 64}` and/or `--request-rate` (Poisson) up to failure.
- For each point record: req/s, input tok/s, output tok/s, TTFT p50/p90/p99, ITL/TPOT p50/p90/p99,
  E2E p50/p90/p99, queue time, KV-cache usage, cache-hit rate, errors/timeouts.
- **Operating point** = highest throughput where every latency SLO still holds.

### Phase 3 — Request-level workflow replay (D3) ← most important
- Build a replay client (`bench/workflow_replay.py`) that runs a **whole user request**: K sequential
  calls, each call's prompt = shared prefix + growing context (tool outputs, prior turns).
- Draw K and token lengths from the real (anonymized) distribution, or from a synthetic distribution
  fitted to P50/P90/P99.
- Measure **request-level E2E** and **time-to-first-visible-output**, under concurrent load (Poisson arrivals at target request QPS × multipliers 0.5×…4×).
- Compare radix cache **on vs. off** to quantify prefix reuse across the K calls.

### Phase 4 — Optimization matrix
Benchmark each axis against the baseline (one change at a time, then best combo):
- Speculative decoding (MTP / EAGLE / EAGLE-3; tune `num-steps`, `eagle-topk`, `num-draft-tokens`) — record accept length.
- Quantization: FP8 weights, FP8 KV cache.
- `--chunked-prefill-size`, `--mem-fraction-static`, `--max-running-requests`, `--schedule-policy`.
- CUDA graphs batch sizes; torch.compile on/off.
- MoE: DP-attention, EP.
- Prefill/decode disaggregation (for long-prompt-heavy workloads).

### Phase 5 — Quality parity (D7)
- Run a fixed eval set (task-specific golden set + a public benchmark subset) on each config.
- Accept a config only if quality is within a set tolerance of the BF16, non-speculative baseline.

### Phase 6 — Stress / soak test
- Replay simulated peak (and 1.5× peak) for ≥ 1 hour on the chosen layout; watch for memory growth,
  latency drift, errors. Kill one replica mid-run to check failover behavior.

---

## 7. Capacity model (D5)

```
replica_throughput    = max req/s at operating point (from Phase 2/3), per replica
gpus_per_replica      = TP × PP (× DP-per-replica if applicable)

per_site_load         = llm_calls_per_sec / num_sites × (num_sites / (num_sites - 1))   # survive 1 site loss
per_site_load_buffer  = per_site_load × (1 + headroom)                                   # e.g. headroom = 0.25
replicas_per_site     = ceil(per_site_load_buffer / replica_throughput)
total_gpus            = replicas_per_site × gpus_per_replica × num_sites
```

Example: 0.702 calls/s over 3 sites → 0.234/site → 0.351/site when one site has failed (×3/2) → 0.439/site
with 25% headroom. At 0.55 req/s per TP-8 replica (spec decoding), that is 1 replica (8 GPUs) per site, or 24 GPUs in total.
At 0.316 req/s (no spec decoding), it is 2 replicas per site, or 48 GPUs. Conservative rounding, such as rounding total
load up to 2 calls/s before dividing, gives 32 and 64. Always report the formula inputs and the rounding policy next to the result.

Also report latency feasibility: `K_p90 × per_call_E2E_p95` must fit the request-level SLO, and the request-level
replay from Phase 3 should confirm it. If it doesn't fit, more GPUs won't fix it; it needs spec decoding,
smaller models for some sub-calls, or fewer or parallel calls.

---

## 8. Cost model (D6)

```
self_hosted_annual = total_gpus × <GPU_COST_PER_YEAR>            # OPEX per GPU-year
managed_api_annual = capacity_units × <UNIT_COST_PER_MONTH> × 12  # provisioned-throughput style
hybrid_annual      = Σ share_i × cost_i                            # e.g. 50/50 split
cost_per_1M_tokens = annual_cost / annual_tokens_served
```

The comparison table needs one row per option:
`option | capacity (GPUs or units) | annual cost | latency p90/p99 | confidence | caveats`.

Confidence levels:
- **High**: request-level replay plus a stress test at peak, with no eval traffic in the sizing.
- **Medium**: per-call benchmark at realistic concurrency, extrapolated to requests.
- **Low**: public or vendor numbers, or a single-user benchmark.

---

## 9. Repo layout

Files marked `*` exist today; the rest are the target layout.

```
configs/
  step1_latency.yaml * # Step 1 test: model ids, layouts, client/server settings, 4 s target, Modal settings
  step2_rate.yaml    * # Step 2: Poisson arrivals at fixed rates on one server (base: step1_latency.yaml)
  step3_fleet.yaml   * # Step 3: 1 QPS to N servers behind the load balancer, cap 5 in service
  step2_inkling.yaml * # Step 2 for Inkling 2 Mini: TP 4 / EP 4, DSpark, own SGLang image
  step3_inkling.yaml * # Step 3 for Inkling 2 Mini: 2 servers (8 H200s) at 1 QPS (base: step2_inkling.yaml)
  models.yaml          # model id, revision, dtype, spec-decode options
  layouts.yaml         # TP/DP/EP sweeps per model
  workload.yaml        # traffic + token distributions (placeholders in git)
  slo.yaml             # TTFT / E2E / request-level latency targets
server/
  launch.sh          * # wraps `python -m sglang.launch_server` (laptop track)
bench/
  run_serving.py     * # wraps `python -m sglang.benchmark.serving`, sweeps concurrency, writes JSONL + summary.csv
  step1.py           * # Step 1: validates the config, builds server/client commands, judges the SLO (dry run)
  modal_step1.py     * # Steps 1 and 2 on Modal: one H200 container per layout, client on the same machine
  modal_step3.py     * # Step 3 on Modal: N server containers via tunnels + a CPU driver (load balancer + client)
  lb.py              * # least-loaded load balancer with a fleet-wide cap; reports Little's-law stats
  workflow_replay.py   # multi-call request-level load generator (chat-completions-compatible HTTP API)
  stress.py            # long soak / failover test
tools/
  mem_calc.py        * # weights + KV cache memory estimator
  capacity.py        * # D5 formulas
  cost.py            * # D6 formulas
  report.py            # results → markdown tables + charts
tests/               * # unit tests for everything above (no GPU needed): ./run_tests.sh
results/               # gitignored raw outputs; one dir per run_id
reports/             * # committed summaries (no sensitive data)
```

---

## 10. Reference commands (verify flags against the pinned SGLang version)

Step 1 on Modal (active track; needs `modal` logged in):
```bash
./run_tests.sh                                   # unit tests, no GPU
python -m bench.step1 --layouts L0 L4a           # free dry run: check config, print commands
python -m bench.step1 --config configs/step2_rate.yaml --layouts R0   # Step 2 dry run
python -m bench.step1 --config configs/step3_fleet.yaml --layouts F0  # Step 3 dry run
modal run bench/modal_step1.py --layouts L0      # run one layout on 8×H200
modal run bench/modal_step1.py --config configs/step2_rate.yaml --layouts R0   # Step 2
modal run bench/modal_step3.py --replicas 3      # Step 3: 3 servers (24 H200s) at 1 QPS
BENCH_CONFIG=configs/step2_inkling.yaml modal run bench/modal_step1.py --layouts I0   # Inkling 2 Mini Step 2
BENCH_CONFIG=configs/step3_inkling.yaml modal run bench/modal_step3.py --layout F1    # Inkling 2 Mini Step 3
modal volume get qwen-bench-results <group>_<layout> results/   # fetch raw results
```

Launch a server:
```bash
python -m sglang.launch_server \
  --model-path Qwen/<MODEL> --tp 8 \
  --context-length 65536 --mem-fraction-static 0.85 \
  --chunked-prefill-size 8192 --enable-metrics \
  --host 0.0.0.0 --port 30000
```

With speculative decoding (EAGLE-style; use `NEXTN` for models with built-in MTP):
```bash
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path <DRAFT_PATH> \
  --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
```

Fixed-shape serving benchmark:
```bash
python -m sglang.bench_serving --backend sglang --port 30000 \
  --dataset-name random --random-input-len 27000 --random-output-len 1000 \
  --random-range-ratio 1 --num-prompts 200 --max-concurrency 8 \
  --output-file results/<run_id>/serving.jsonl
```

Raw throughput:
```bash
python -m sglang.bench_one_batch --model-path Qwen/<MODEL> --tp 8 \
  --batch-size 1 8 32 --input-len 27000 --output-len 1000
```

---

## 11. Result schema (one JSON line per measured point)

```json
{
  "run_id": "...", "timestamp": "...", "git_sha": "...",
  "model": "Qwen/...", "revision": "...", "dtype": "bf16|fp8", "kv_dtype": "...",
  "gpu": "...", "tp": 8, "dp": 1, "spec_decode": "none|eagle3|nextn", "spec_accept_len": 0.0,
  "level": "call|request", "input_len": 27000, "output_len": 1000, "calls_per_request": 6,
  "concurrency": 8, "request_rate": null,
  "req_per_s": 0.0, "in_tok_per_s": 0.0, "out_tok_per_s": 0.0,
  "ttft_ms": {"p50": 0, "p90": 0, "p99": 0},
  "itl_ms":  {"p50": 0, "p90": 0, "p99": 0},
  "e2e_ms":  {"p50": 0, "p90": 0, "p95": 0, "p99": 0},
  "cache_hit_rate": 0.0, "errors": 0, "slo_pass": true
}
```

---

## 12. Working rules for agents in this repo

- **Don't invent numbers.** Every figure in a report must trace back to a run_id or a config value.
- Change one variable at a time. Put the baseline in every comparison.
- Keep raw results out of git (`results/`). Commit only aggregated reports.
- No secrets, internal URLs, company or product names, or user data in any committed file.
- Mark each estimate with its confidence level and the caveats from §8.
- Use the multi-call request-level numbers from Phase 3 for final sizing, not per-call extrapolation.
- If GPUs are unavailable, still build and unit-test the tooling (`capacity.py`, `cost.py`, `mem_calc.py`)
  against the worked examples in §5 and §7.

## 13. Execution checklist

- [ ] Fill `configs/workload.yaml` (P50/P90/P99 calls, tokens, shared prefix length)
- [ ] Fill `configs/slo.yaml` (per-call and request-level latency targets)
- [x] Phase 0 environment pinned; manifest writer works (SGLang 1.0.0 image on Modal)
- [ ] Phase 1 fixed-shape baselines for each model × layout — in progress: Qwen3.8-27B L0 and Step 2 done; Inkling 2 Mini Steps 2 and 3 done; Qwen Step 3 fleet test needs more than 10 GPUs; FP8 layouts dropped
- [ ] Phase 2 saturation curves; operating points chosen
- [ ] Phase 3 request-level replay at 0.5×–4× target load
- [ ] Phase 4 optimization matrix (spec decode, FP8, chunked prefill, MoE options)
- [ ] Phase 5 quality parity passed for chosen configs
- [ ] Phase 6 stress + failover test at peak
- [ ] Capacity + cost tables generated; confidence levels assigned; report written — progress report with executive statement in `reports/`
