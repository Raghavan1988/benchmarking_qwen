# Qwen3.8-27B on H200: benchmarking progress report

As of 2026-12-05. Status: Step 1 layout L0 measured; other layouts not run yet.

## Summary

Qwen3.8-27B on 8×H200 meets the 4 s per-call target when it serves one request at a
time: p99 end-to-end (E2E) latency is **3.10 s** for a call with 27,000 input and
1,000 output tokens. The layout is BF16 weights, tensor parallelism 8 (TP 8), and the
model's built-in MTP speculative decoding, served with SGLang 1.0.0.

With two concurrent requests, p99 rises to **4.21 s** and misses the target. Holding p99
under 4 s therefore limits each 8-GPU replica to about 0.41 requests/s:

- **1 QPS of LLM calls at this latency needs 24 H200s** (3 replicas × 8 GPUs).
- **The 1% ramp (about 2 QPS with failover and buffer) needs 48 H200s.**

The earlier estimate of 32 GPUs assumed a per-call p95 latency of 4.33 s. At the same
relaxed target (p95, two requests per replica) this run also gives 16 GPUs per 1 QPS and
32 for the ramp.

**For review:** whether the 4 s target applies at p99 or p95 (48 vs 32 GPUs for the ramp),
and whether to run the FP8 layouts that could lower the p99 figure.

## Goal and workload

The goal is to find the H200 layout and GPU count that serve the target load with every
LLM call finishing in under 4 s. One user request makes several sequential calls, so
4 s per call keeps a 6-call request near 24 s.

| Input | Value |
|---|---|
| Peak load | 0.702 LLM calls/s (0.117 requests/s × 6 calls) |
| Peak input tokens/s | 18,954 (0.702 × 27,000) |
| Peak output tokens/s | 702 (0.702 × 1,000) |
| Calls per request (p50 / p90 / p99) | 3 / 6 / 10 |
| Input tokens per call (p90, rounded up) | 27,000 |
| Output tokens per call (p90, rounded up) | 1,000 |
| Latency target | E2E p99 < 4,000 ms per call |
| Deployment assumption | 3 sites, survive the loss of one, 25% headroom |

Every benchmark request uses the p90 call shape. That is the hard case: the median call
generates about 200 output tokens, not 1,000.

## What was built

The repository now holds a tested toolkit that goes from a server layout to a latency
verdict and a GPU count. All 54 unit tests pass without a GPU (`./run_tests.sh`).

| Component | What it does |
|---|---|
| `tools/capacity.py` | Traffic → LLM calls/s → replicas and GPUs, with site failover and headroom |
| `tools/cost.py` | Annual self-hosted, managed-API and hybrid cost; cost per million tokens |
| `tools/mem_calc.py` | Weights + KV-cache memory: how many tokens and concurrent requests fit on a GPU |
| `bench/run_serving.py` | Runs SGLang's serving benchmark over concurrency levels; writes per-level results, GPU telemetry and a summary (now with p95 E2E) |
| `configs/step1_latency.yaml` | The Step 1 test: layouts, client and server settings, the 4 s pass rule |
| `bench/step1.py` | Checks the config and builds the server and client commands; a dry run prints them for free |
| `bench/modal_step1.py` | Runs each layout on Modal in its own H200 container, with the client on the same machine as the server |
| `tests/` | Unit tests for all of the above |

The agent instruction file was renamed to `AGENTS.md`, with a `CLAUDE.md` that imports
it, so coding agents pick it up automatically.

## Step 1 method

Step 1 measures the fastest single call each layout can deliver. A layout that misses
4 s with one request at a time only gets slower under load, so it is dropped before the
load tests.

**Model.** `Qwen/Qwen3.8-27B` (BF16, 56 GB) and `Qwen/Qwen3.8-27B-FP8` (31 GB) from
Hugging Face. Speculative decoding uses the model's built-in MTP head (SGLang `NEXTN`);
no EAGLE-3 draft model exists for this model.

**Layouts.** All on H200 and all with speculative decoding; each changes one setting:

| Layout | TP (GPUs) | Weights | Purpose | Status |
|---|---|---|---|---|
| L0 | 8 | BF16 | Reproduce the earlier benchmark (p95 4.33 s at 2 users) | **Run** |
| L2 | 8 | FP8 | Fastest likely layout | Not run |
| L3 | 4 | FP8 | Can a 4-GPU replica pass? | Not run |
| L4a / L4b | winner's | winner's | MTP drafting 2 vs 5 steps ahead | Not run |

A no-speculative-decoding layout was dropped by decision; the earlier benchmark already
measured that case (6.34 s).

**Client.** 27,000 input and 1,000 output tokens per request, with output forced to full
length; 30 prompts per concurrency level after 2 warmup requests; temperature 0. The
server's own token count confirmed exactly 810,000 input tokens (30 × 27,000) at each
level, and all 60 requests completed.

**Server.** SGLang 1.0.0 (`lmsysorg/sglang:v1.0.0`), context length 32,768, memory
fraction 0.85, chunked prefill 8,192, prefix cache off so every request processes all
27,000 input tokens.

**Pass rule.** E2E p99 under 4,000 ms at concurrency 1.

## Results: layout L0

Run `20261205-174416_step1_L0`: Qwen3.8-27B, BF16, TP 8, MTP (3 draft steps), 8×H200.

| Concurrency | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | E2E p50 | E2E p90 | E2E p95 | E2E p99 | Requests/s | Output tok/s | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 620 ms | 665 ms | 1.5 ms | 6.1 ms | 2.39 s | 2.95 s | 3.00 s | **3.10 s** | 0.409 | 409 | **Pass** |
| 2 | 624 ms | 1,142 ms | 1.6 ms | 6.7 ms | 2.99 s | 3.93 s | 3.97 s | **4.21 s** | 0.633 | 633 | Over 4 s at p99 |

TTFT is time to first token; ITL is time between output tokens.

**Where the time goes (concurrency 1).** About 0.6 s is prefill: processing the 27,000
input tokens. About 1.8 s is generating the 1,000 output tokens, roughly 1.8 ms per
token. MTP accepts about 3.3 tokens per decoding step on average, which is what keeps
decoding this fast. p99 leaves 0.9 s of margin under 4 s.

**Comparison with the earlier benchmark.** The earlier run of the same layout reported
p95 E2E of 4.33 s with 2 users (25,000 input tokens). This run measured 3.97 s at the
same concurrency with slightly longer prompts, about 8% faster. The gap is small enough
to treat Modal as a valid test bed; the newer SGLang version is the likely cause.

## GPU sizing: H200, 1% ramp

**Model:** Qwen3.8-27B (SGLang 1.0.0), BF16, MTP speculative decoding.

**Method.** The same six inputs as the earlier sizing, with the benchmark and latency
steps now measured instead of estimated:

1. **Traffic:** peak user requests/s × ramp × trigger rate = 0.117 requests/s.
2. **Peak workload:** 0.702 LLM calls/s; 18,954 input and 702 output tokens/s.
3. **GPU memory:** 56 GB of BF16 weights fit easily in 8 × 141 GB; the KV cache holds
   6.9 million tokens, far more than 1–2 concurrent 28,000-token requests need.
4. **GPU benchmark:** measured on Modal, 8×H200 per replica (this report, layout L0).
5. **Latency:** every LLM call under 4 s at p99. **Now measured** (previously "not done").
6. **GPUs needed:** peak workload ÷ throughput per replica at the latency target, with
   failover and buffer.

**Benchmark summary.** Input 27,000 tokens; output 1,000 tokens forced; users
(concurrent requests) 1 and 2; 30 requests per level.

| Layout | Users | p95 E2E per LLM call (request of 6 calls) | p99 E2E per LLM call | Throughput per copy | GPUs for 1 QPS of LLM calls | GPUs for the 1% ramp (≈ 2 QPS) |
|---|---|---|---|---|---|---|
| 8 GPUs per replica (TP 8), with spec decoding | **1** | 3.00 s (18.0 s) | **3.10 s** | 0.409 req/s | **24** (3 copies × 8 GPUs) | **48** |
| 8 GPUs per replica (TP 8), with spec decoding | 2 | 3.97 s (23.8 s) | 4.21 s | 0.633 req/s | 16 (2 copies × 8 GPUs) | 32 |
| Earlier benchmark, same layout (25,000 input tokens) | 2 | 4.33 s (26 s) | not reported | 0.550 req/s | 16 (2 copies × 8 GPUs) | 32 |

Only the 1-user row keeps **every** call under 4 s at p99. The 2-user row stays under
4 s at p95 but not at p99.

**GPUs for 1 QPS at this latency: 24 H200s.** One replica completes 0.409 calls/s with
p99 under 4 s, so 1 call/s needs 1 ÷ 0.409 = 2.44, rounded up to 3 replicas of 8 GPUs.
This counts LLM calls. One user request per second (6 calls) would need 6 ÷ 0.409 = 14.7,
rounded up to 15 replicas, or 120 H200s.

**From 1 QPS to the 1% ramp** (3 sites, survive the loss of one, 25% buffer):

```
LLM calls/s per site with failover = 0.702 / 3 × 2 = 0.468
with 25% buffer                    = 0.468 × 1.25  = 0.585 per site
total across 3 sites               = 0.585 × 3     = 1.755 ≈ 2 QPS
GPUs for the ramp                  = 2 × GPUs for 1 QPS = 2 × 24 = 48
```

The earlier sizing rounded the per-site load up to 0.5 first (giving 1.875 ≈ 2 QPS); both
round to 2 QPS. Sizing per site with `tools/capacity.py` (0.585 ÷ 0.409, rounded up to 2
replicas per site × 3 sites) also gives 48. At the relaxed 2-user target, it gives 24
rather than 32, because it rounds per site instead of across all sites.

**Measured vs the public-benchmark estimate.** The earlier estimate used public single-GPU
figures for one call:

| Phase | Public-benchmark estimate (1 H200) | Measured (8×H200, TP 8, MTP) |
|---|---|---|
| Prefill (27,000 tokens) | 3.3 s (8,148 tok/s) | 0.62 s (time to first token, p50) |
| Decode (1,000 tokens) | 5.8 s (173 tok/s) | about 1.8 s (1.5 ms per token, p50) |
| Total per call | 9.1 s | 2.39 s (p50), 3.10 s (p99) |

**Earlier estimates for the same ramp:**

| Estimate | Basis | H200s for the 1% ramp |
|---|---|---|
| Back-of-envelope | Public numbers, one call per GPU, no batching | 21 |
| Earlier benchmark | p95 4.33 s per call, 2 users, spec decoding | 32 |
| Earlier benchmark | p95 6.34 s per call, 2 users, no spec decoding | 64 |
| **This run** | **p99 3.10 s per call, 1 user, spec decoding** | **48** |
| This run | p95 3.97 s per call, 2 users, spec decoding | 32 |

**Against current production latency** (E2E p90 29 s, p99 40 s; TTFT p90 15.7 s, p99
20 s): a 6-call request at this layout takes about 18.6 s if every call hits its p99, and
each call starts streaming after about 0.6 s.

Under a strict p99 target, each replica can only take one request at a time, so the fleet
is sized by latency rather than throughput. FP8 weights (layout L2) are the most likely
way to allow two requests per replica under 4 s at p99, which would bring the ramp back
to 32 GPUs.

## Issues and caveats

**Issues found and fixed**

| Issue | Fix |
|---|---|
| No EAGLE-3 draft model exists for Qwen3.8-27B (only "EAGLE4" community drafts, which SGLang does not support) | Switched all layouts to the model's built-in MTP head |
| First Modal attempt failed at startup: the SGLang image already has files in the default Hugging Face cache folder, so the cache volume could not mount there | Moved the cache to `/root/hf-cache`; no GPU work was lost |
| The source sizing doc names both "Qwen3.5-27B" and "Qwen3.8-27B" | Confirmed Qwen3.8-27B is the intended model; both share the same architecture and size |
| Earlier RTX 4090 laptop sweep (Qwen3-8B-FP8) stopped at concurrency 4 when the GPU faulted ("GPU requires reset") | Not resolved; unrelated to the H200 results |

**Caveats on the L0 result**

- **Confidence: medium-low.** This is a per-call benchmark at fixed low concurrency. It
  is not yet a whole-request replay or a stress test at peak load.
- **p99 rests on few samples.** 30 requests per level means p99 is set by the slowest
  one or two calls. Repeat runs with more prompts would tighten it.
- **Results lean slow (pessimistic).** Every call uses the p90 shape with output forced
  to 1,000 tokens, and the prefix cache is off. Real calls share context across a
  request's 6 calls, which would shorten time to first token.
- **One run, one day.** Run-to-run variation on Modal has not been measured.
- **The acceptance length (3.32) is approximate.** It is averaged from server logs that
  include the warmup requests.

## Cost so far

Modal bills H200s at $0.001261 per GPU-second (about $4.54 per GPU-hour), so an 8×H200
container costs about $36 per hour.

| Run | Duration | Cost |
|---|---|---|
| First attempt (L0 + L2, failed at startup) | seconds | ≈ $0 |
| L0 | about 11 min of 8×H200, including the 56 GB weight download | ≈ $7 |
| **Total** | | **≈ $7** |

The BF16 weights are now cached on a Modal volume, so later BF16 runs skip the download.
L2 and L3 would each cost about $6–10, including a one-time 31 GB FP8 download.

## Next steps and decisions needed

**Decisions for the reviewer**

1. **Target percentile.** For the 1% ramp at BF16, p99 under 4 s means 48 H200s (24 per
   1 QPS); p95 under 4 s means 32 (16 per 1 QPS).
2. **Whether to run L2 (FP8, TP 8).** It was held back by decision. It is the most likely
   way to keep p99 under 4 s with two requests per replica, which would halve the GPU
   count.

**Next steps once decided**

1. L2 (FP8, TP 8), then L3 (FP8, TP 4) if L2 passes with margin.
2. Tune MTP draft length (L4a / L4b) on the winning layout.
3. Step 2: a finer concurrency sweep (1, 2, 3) and steady random arrivals at the target
   rate, to find the operating point under realistic traffic.
4. Whole-request replay (3, 6 and 10 sequential calls with shared context), the basis for
   final sizing.
5. Quality check of FP8 against BF16 before adopting FP8.

## Where the data is

- Raw results: `results/20261205-174416_step1_L0/` (local, not in git), also in the Modal
  volume `qwen-bench-results`.
- Summary JSON: `results/step1/20261205-174416_step1.json`.
- Test definition: `configs/step1_latency.yaml`; runner: `bench/modal_step1.py`.
