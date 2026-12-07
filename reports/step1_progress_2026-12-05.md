# Qwen3.8-27B on H200: benchmarking progress report

As of 2026-12-05. Status: Step 1 layout L0 measured; Step 2 (steady random arrivals) measured;
Step 3 (fleet behind a load balancer) not run yet, as Modal had no free capacity.
Inkling 2 Mini Steps 2 and 3 measured as a comparison: see
[step2_inkling_2026-12-05.md](step2_inkling_2026-12-05.md) and the section below.

## Executive statement: Inkling 2 Mini vs Qwen3.8-27B at 1 QPS (2026-12-06)

> **Inkling 2 Mini serves 1 QPS of LLM calls (27K input / 1K output tokens each) on 8 H200
> GPUs (2 servers × 4 GPUs behind a load balancer) at 2.4 s median, 3.6 s p90, 4.0 s p95 and
> 4.6 s p99 per call, measured over 15 minutes of steady traffic. Qwen3.8-27B needs an
> estimated 24–32 H200 GPUs (3–4 servers × 8 GPUs) for 3.0 s median and 4.2–4.8 s p90, with
> p99 above 6 s. Inkling 2 Mini is 3–4× cheaper in GPUs at equal or better latency, but its
> answer quality is not measured yet. GPU counts include no failover or headroom.**

| | Inkling 2 Mini | Qwen3.8-27B |
|---|---|---|
| **H200s for 1 QPS** | **8** | 24 / 32 |
| E2E p50 / p90 / p95 / p99 | 2.39 / 3.64 / 3.96 / 4.62 s | 24 GPUs: 3.04 / 4.84 / 5.17 / 6.94 s<br>32 GPUs: 2.88 / 4.23 / 4.99 / 6.39 s |
| How it was measured | Real fleet behind the load balancer, 900 calls (Step 3) | One server at its share of 1 QPS, extrapolated with an even split (Step 2) |
| Speed confidence | Medium-high | Medium |
| Weights | NVFP4 / MXFP8 only | BF16 |
| Speculative decoding | DSpark, 6.2 tokens accepted per step | MTP, 3.4 tokens accepted per step |
| Answer quality | Not measured | Baseline |

What a reader must know:

1. **The comparison slightly favours Inkling.** Inkling's fleet was measured behind the load
   balancer; Qwen's numbers assume a blind even split, which for Inkling gave p99 7.97 s
   instead of 4.62 s on the same 8 GPUs. Qwen behind a load balancer would also improve, but
   that is not measured: its 8-GPU servers make a 24–32 GPU fleet, above the Modal plan's
   limit of 10 GPUs at a time.
2. **Quality decides it, and it is not measured.** Inkling 2 Mini exists only in 4- and 8-bit
   formats, which conflicts with the BF16-only decision. It must be compared with
   Qwen3.8-27B on the task eval set before it can replace it.
3. **Production needs about twice as many GPUs.** With 3 sites, surviving the loss of one,
   and 25% headroom, the counts become roughly 16–24 H200s for Inkling 2 Mini and about
   48–64 for Qwen3.8-27B, after rounding to whole servers.
4. **These numbers are per LLM call.** A user request makes about 6 sequential calls at p90;
   whole-request replay has not been run for either model.
5. **Gaps in the test:** random-token prompts (DSpark's acceptance on real text is unknown);
   one run per test; 4 of 900 Inkling calls rejected for exceeding the context limit and
   missing from its tail; no 1-hour soak.

**Recommendation:** treat Inkling 2 Mini as the lead candidate for cost. Before deciding, run
(1) a quality check against Qwen3.8-27B on the task eval set, (2) a Step 3 rerun with a
larger context limit and a 1-hour soak on 8 GPUs, and (3) a whole-request replay with
6 sequential calls.

## Executive statement: Qwen3.8-27B

> **Qwen3.8-27B (BF16, built-in MTP speculative decoding, SGLang 1.0) serves 1 QPS of LLM
> calls (27K input / 1K output tokens each) on 24 H200 GPUs (3 servers × 8 GPUs), at
> about 3.0 s median and 4.8 s p90 per call. With 32 H200 GPUs (4 servers), p90 is 4.2 s
> and p95 is 5.0 s. These GPU counts include no failover or headroom.**

Confidence: medium. The numbers come from Step 2: random (Poisson) arrivals sent to one
8×H200 server at its share of 1 QPS. Splitting random traffic blindly across N servers
gives every server exactly this load, so these are worst-case numbers for an N-server fleet;
a least-loaded load balancer can only do better.

| H200 GPUs for 1 QPS | Servers | Load per server | E2E p50 | p90 | p95 | p99 | Calls in progress, fleet average |
|---|---|---|---|---|---|---|---|
| 16 | 2 | 0.5 req/s | 3.46 s | 6.73 s | 8.07 s | 9.43 s | 4.0 |
| 24 | 3 | 0.333 req/s | 3.04 s | 4.84 s | 5.17 s | 6.94 s | 3.3 |
| 32 | 4 | 0.25 req/s | 2.88 s | 4.23 s | 4.99 s | 6.39 s | 3.2 |

Notes for the reader:

- **p99 is above 6 s at every size measured.** If the target is p99 in the 4.x s range,
  the count is above 32 GPUs; a queueing estimate suggests about 48. That is not measured.
- **Per LLM call, not per user request.** A request makes about 6 sequential calls at p90.
- **Production needs more.** The capacity model (3 sites, survive the loss of one, 25%
  headroom) multiplies these counts by about 1.9 before rounding to whole servers.
- **Sample size.** One run, 200 calls per level; each p99 rests on the 2 slowest calls.
- **To reach high confidence:** run Step 3 on the real fleet (24 or 32 GPUs behind the load
  balancer) at 1 QPS, a 1-hour soak, and a whole-request replay with 6 sequential calls.

**What "32 GPUs (4 servers)" means for concurrency.** By Little's law, calls in progress =
arrival rate × time per call: 1 QPS × about 3.1 s ≈ 3 calls in progress across the fleet
on average (measured: 0.79 per server × 4 servers ≈ 3.2). With 4 servers, up to 4 calls can
each have a server to themselves, which is the fastest case (Step 1: p99 3.10 s at one call
per server). Random arrivals sometimes bring a 5th call while all 4 are busy, and then two
calls share a server. In Step 2 the traffic was split blindly, so two calls could share a
server even while another sat idle; that is what produces the p95/p99 tail. A load
balancer that sends each call to an idle server removes most of those overlaps.

## Comparison: Inkling 2 Mini

Inkling 2 Mini (26.4B total, 5.4B effective active parameters, NVFP4 / MXFP8 weights, DSpark
speculative decoding) was run through the same Step 2 test on 4×H200 servers (TP 4 / EP 4),
then through Step 3: 2 servers (8 H200s) behind the load balancer at 1 QPS for 900 calls.
Full report: [step2_inkling_2026-12-05.md](step2_inkling_2026-12-05.md).

**Step 3 (measured fleet): 8 H200s served 1 QPS at E2E p50 / p90 / p95 / p99 =
2.39 / 3.64 / 3.96 / 4.62 s**, with 896 of 900 calls completed (4 prompts exceeded the
32,768-token context limit after re-tokenization). Step 2 estimates for comparison:

| H200 GPUs for 1 QPS | Qwen3.8-27B E2E p50 / p90 / p95 / p99 | Inkling 2 Mini E2E p50 / p90 / p95 / p99 |
|---|---|---|
| 32 | 2.88 / 4.23 / 4.99 / 6.39 s | — |
| 24 | 3.04 / 4.84 / 5.17 / 6.94 s | — |
| 16 | 3.46 / 6.73 / 8.07 / 9.43 s | 2.03 / 3.77 / 4.52 / 5.11 s |
| 8 | — | 2.56 / 5.47 / 6.94 / 7.97 s (even split); **2.39 / 3.64 / 3.96 / 4.62 s behind the load balancer (Step 3)** |

Inkling 2 Mini reaches lower latency on half the GPUs. The gain is all in decoding (TPOT
p50 1.19 ms vs 2.19 ms; DSpark accepts 6.2 tokens per step vs 3.4 for Qwen's MTP head);
prefill is about the same. Its answer quality has not been measured, and its weights exist
only in 4- and 8-bit formats, which conflicts with the BF16-only decision.

## Step 1 summary

Qwen3.8-27B on 8×H200 meets the 4 s per-call target when it serves one request at a
time: p99 end-to-end (E2E) latency is **3.10 s** for a call with 27,000 input and
1,000 output tokens. The layout is BF16 weights, tensor parallelism 8 (TP 8), and the
model's built-in MTP speculative decoding, served with SGLang 1.0.0.

With two concurrent requests, p99 rises to **4.21 s** and misses the target, while p90
(3.93 s) still passes with little margin. The GPU count for 1 QPS of LLM calls therefore
depends on which percentile the 4 s target applies to:

| Target | Requests per replica | Throughput per 8-GPU replica | H200s per 1 QPS of LLM calls |
|---|---|---|---|
| p99 < 4 s | 1 | 0.409 req/s | **24** (3 replicas) |
| p90 < 4 s | 2 (3.93 s, thin margin) | 0.633 req/s | 16 (2 replicas) |

**These are unvalidated baselines.** They divide 1 QPS by one replica's throughput under
fixed concurrency, from 30 requests per level. They include no headroom or site failover,
and they assume requests arrive one after another. Step 2 (below) measured random
arrivals, which give a longer tail; the executive statement above uses Step 2.

**For review:** whether the 4 s target applies at p90 or p99. FP8 weights are out of scope
by decision, so all layouts stay BF16.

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

**Model.** `Qwen/Qwen3.8-27B` (BF16, 56 GB) from Hugging Face. FP8 weights are out of scope
by decision. Speculative decoding uses the model's built-in MTP head (SGLang `NEXTN`);
no EAGLE-3 draft model exists for this model.

**Layouts.** All on H200 and all with speculative decoding; each changes one setting:

| Layout | TP (GPUs) | Weights | Purpose | Status |
|---|---|---|---|---|
| L0 | 8 | BF16 | Reproduce the earlier benchmark (p95 4.33 s at 2 users) | **Run** |
| L2 | 8 | FP8 | Fastest likely layout | Dropped: no FP8, by decision |
| L3 | 4 | FP8 | Can a 4-GPU replica pass? | Dropped: no FP8, by decision |
| L4a / L4b | 8 | BF16 | MTP drafting 2 vs 5 steps ahead (L0 uses 3) | Not run |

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

| Concurrency | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | E2E p50 | E2E p90 | E2E p95 | E2E p99 | Requests/s | Output tok/s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 620 ms | 665 ms | 1.5 ms | 6.1 ms | 2.39 s | 2.95 s | 3.00 s | **3.10 s** | 0.409 | 409 |
| 2 | 624 ms | 1,142 ms | 1.6 ms | 6.7 ms | 2.99 s | 3.93 s | 3.97 s | **4.21 s** | 0.633 | 633 |

TTFT is time to first token; ITL is time between output tokens.

**Where the time goes (concurrency 1).** About 0.6 s is prefill: processing the 27,000
input tokens. About 1.8 s is generating the 1,000 output tokens, roughly 1.8 ms per
token. MTP accepts about 3.3 tokens per decoding step on average, which is what keeps
decoding this fast. p99 leaves 0.9 s of margin under 4 s.

**Comparison with the earlier benchmark.** The earlier run of the same layout reported
p95 E2E of 4.33 s with 2 users (25,000 input tokens). This run measured 3.97 s at the
same concurrency with slightly longer prompts, about 8% faster. The gap is small enough
to treat Modal as a valid test bed; the newer SGLang version is the likely cause.

## Step 2 results: random arrivals on one server

Run `20261205-181234_step2_R0`: same layout as L0 (BF16, TP 8, MTP, 8×H200). Requests
arrive as a Poisson process at a fixed rate, with no cap on how many run at once; 200
requests per rate after 2 warmup requests; 27,000 input / 1,000 output tokens each. Each
rate is one server's share of 1 QPS split over 4, 3 or 2 servers.

| Rate per server | Same as 1 QPS over | Achieved req/s | Calls in progress (avg) | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | E2E p50 | E2E p90 | E2E p95 | E2E p99 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 4 servers (32 H200) | 0.255 | 0.79 | 625 ms | 1,657 ms | 1.6 ms | 6.9 ms | 2.88 s | 4.23 s | 4.99 s | 6.39 s |
| 0.333 | 3 servers (24 H200) | 0.339 | 1.11 | 628 ms | 2,415 ms | 1.6 ms | 7.1 ms | 3.04 s | 4.84 s | 5.17 s | 6.94 s |
| 0.5 | 2 servers (16 H200) | 0.509 | 2.02 | 676 ms | 2,561 ms | 1.7 ms | 9.9 ms | 3.46 s | 6.73 s | 8.07 s | 9.43 s |

All 600 requests completed. MTP acceptance length was 3.41 tokens per step.

**What it shows.** The server keeps up with every rate (achieved rate matches the arrival
rate), and the median stays near 3 s. The tail comes from overlapping calls: when a new
call's 27,000-token prefill (about 0.6 s) runs while another call is generating, the
generating call pauses. Time per output token (TPOT) is 2.2 ms at the median but 4.2,
4.4 and 6.2 ms at p95 for the three rates, so a 1,000-token answer takes several seconds
longer. At 0.25 req/s, roughly half of all calls arrive while another is still running
(Poisson estimate: 1 − e^(−0.25 × 3 s) ≈ 53%), even though the server averages fewer than
one call in progress.

## Step 3 attempt: fleet behind a load balancer

Step 3 sends 1 QPS for 15 minutes (900 calls) to 3 servers behind a least-loaded load
balancer (`bench/lb.py`, at most 5 calls in progress across the fleet), using
`bench/modal_step3.py` and `configs/step3_fleet.yaml`. Run `20261205-184709_step3_F0_n3`
started, but Modal placed only 1 of the 3 servers (8×H200 each). It was stopped after
about 8 minutes, before any traffic was sent. It needs Modal to provide 3–4 free 8×H200
machines at the same time. The Modal plan allows at most 10 GPUs at a time, which explains
why only one 8-GPU server was placed: a fleet of 8-GPU servers cannot be tested on this plan.

## GPU sizing: H200 per 1 QPS

**Model:** Qwen3.8-27B (SGLang 1.0.0), BF16, MTP speculative decoding.

**Method.** The same six inputs as the earlier sizing, with the benchmark and latency
steps now measured instead of estimated:

1. **Traffic:** 0.117 user requests/s at peak.
2. **Peak workload:** 0.702 LLM calls/s; 18,954 input and 702 output tokens/s.
3. **GPU memory:** 56 GB of BF16 weights fit easily in 8 × 141 GB; the KV cache holds
   6.9 million tokens, far more than 1–2 concurrent 28,000-token requests need.
4. **GPU benchmark:** measured on Modal, 8×H200 per replica (this report, layout L0).
5. **Latency:** every LLM call under 4 s at p99. **Now measured** (previously "not done").
6. **GPUs needed:** GPUs per 1 QPS of LLM calls = replicas needed for 1 call/s at the
   latency target × 8 GPUs per replica.

**Benchmark summary.** Input 27,000 tokens; output 1,000 tokens forced; users
(concurrent requests) 1 and 2; 30 requests per level.

| Layout | Users | p90 E2E per LLM call | p95 E2E per LLM call (request of 6 calls) | p99 E2E per LLM call | Throughput per copy | GPUs for 1 QPS of LLM calls |
|---|---|---|---|---|---|---|
| 8 GPUs per replica (TP 8), with spec decoding | **1** | 2.95 s | 3.00 s (18.0 s) | **3.10 s** | 0.409 req/s | **24** (3 copies × 8 GPUs) |
| 8 GPUs per replica (TP 8), with spec decoding | 2 | 3.93 s | 3.97 s (23.8 s) | 4.21 s | 0.633 req/s | 16 (2 copies × 8 GPUs) |
| Earlier benchmark, same layout (25,000 input tokens) | 2 | not reported | 4.33 s (26 s) | not reported | 0.550 req/s | 16 (2 copies × 8 GPUs) |

Both rows pass at p90. Only the 1-user row keeps calls under 4 s at p99. The request
figures (× 6) describe a whole 6-call request; they do not enter the per-call sizing.
"GPUs for 1 QPS" includes no headroom or failover.

**GPUs for 1 QPS at p99 under 4 s: 24 H200s (baseline, to be confirmed by Step 2).** One replica completes 0.409 calls/s with
p99 under 4 s, so 1 call/s needs 1 ÷ 0.409 = 2.44, rounded up to 3 replicas of 8 GPUs.
This counts LLM calls. One user request per second (6 calls) would need 6 ÷ 0.409 = 14.7,
rounded up to 15 replicas, or 120 H200s.

**Measured vs the public-benchmark estimate.** The earlier estimate used public single-GPU
figures for one call:

| Phase | Public-benchmark estimate (1 H200) | Measured (8×H200, TP 8, MTP) |
|---|---|---|
| Prefill (27,000 tokens) | 3.3 s (8,148 tok/s) | 0.62 s (time to first token, p50) |
| Decode (1,000 tokens) | 5.8 s (173 tok/s) | about 1.8 s (1.5 ms per token, p50) |
| Total per call | 9.1 s | 2.39 s (p50), 3.10 s (p99) |

**Earlier estimates:**

| Estimate | Basis | H200s per 1 QPS of LLM calls |
|---|---|---|
| Earlier benchmark | p95 6.34 s per call, 2 users, no spec decoding | 32 |
| Earlier benchmark | p95 4.33 s per call, 2 users, spec decoding | 16 |
| **This run** | **p99 3.10 s per call, 1 user, spec decoding** | **24** |
| This run | p95 3.97 s per call, 2 users, spec decoding | 16 |

**Against current production latency** (E2E p90 29 s, p99 40 s; TTFT p90 15.7 s, p99
20 s): a 6-call request at this layout takes about 18.6 s if every call hits its p99, and
each call starts streaming after about 0.6 s.

Under a strict p99 target, each replica can only take one request at a time, so the fleet
is sized by latency rather than throughput. With FP8 out of scope, the remaining ways to
fit two requests per replica under 4 s at p99 (16 GPUs per 1 QPS) are tuning the MTP draft
length (L4a / L4b) and server settings such as the chunked-prefill size.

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
| Step 2 (R0, three rates) | about 35 min of 8×H200 | ≈ $21 |
| Step 3 attempt (1 of 3 servers placed, stopped) | about 8 min of 8×H200 | ≈ $5 |
| Inkling 2 Mini Step 2 (I0, three rates) | about 48 min of 4×H200 | ≈ $14 |
| Inkling 2 Mini Step 3 (F1, 2 servers, 900 calls) | about 31 min of 2 × 4×H200 | ≈ $19 |
| **Total** | | **≈ $66** |

The BF16 weights are now cached on a Modal volume, so later BF16 runs skip the download.
L4a and L4b would each cost about $6–10.

## Next steps and decisions needed

**Decisions for the reviewer**

1. **Target percentile.** At BF16, p99 under 4 s means 24 H200s per 1 QPS of LLM calls;
   p90 under 4 s means 16 (thin margin). Step 2 will confirm or correct both.

FP8 weights were considered and dropped by decision (2026-12-05).

**Next steps once decided**

1. Tune MTP draft length (L4a / L4b) on L0's layout.
2. Step 2 is done (above). Step 3: run the fleet test (24 or 32 H200s behind the load
   balancer at 1 QPS) once Modal has capacity, then a 1-hour soak.
3. Whole-request replay (3, 6 and 10 sequential calls with shared context), the basis for
   final sizing.
4. Inkling 2 Mini: quality comparison with Qwen3.8-27B on the task eval set; repeat Step 3
   with a larger context limit and a 1-hour soak on 2 servers (8 H200s).

## Review feedback and changes

An independent review of this report (kept locally, not in git) raised six points.

| Review point | Response |
|---|---|
| 24 H200s is a rough starting point, not validated capacity | Agreed. The summary now labels it an unvalidated baseline. Step 2 tests it under steady random arrivals. |
| No steady 1-QPS arrival test; queueing under random arrivals is untested | Agreed; this is the largest gap. Step 2 sends Poisson arrivals to one replica at its share of 1 QPS with 4, 3 and 2 replicas (0.25, 0.333 and 0.5 req/s). |
| 30 requests is a weak sample for a tail percentile | Agreed. Step 2 uses 200 requests per rate. Repeated runs are still needed. |
| The target in the review is p90, but the pass rule here is p99 | The percentile was never fixed. The report now shows p90 and p99 side by side, and Step 2 judges both. |
| The 24-GPU figure has no headroom or failover | Agreed; it is a per-1-QPS figure by request. The report now says so wherever it appears. |
| Qwen3.8-27B was benchmarked, not Qwen3.5-27B | The model owner chose Qwen3.8-27B. The two share architecture and size, but serving speed has not been compared. A Qwen3.5-27B run is available on request. |

Replica scaling is still assumed: Step 2 tests one replica at its share of the load,
assuming a router spreads requests evenly. Testing 2–4 replicas behind a router comes later.

## Where the data is

- Raw results: `results/20261205-174416_step1_L0/` (local, not in git), also in the Modal
  volume `qwen-bench-results`.
- Summary JSON: `results/step1/20261205-174416_step1.json`.
- Test definition: `configs/step1_latency.yaml`; runner: `bench/modal_step1.py`.
- Inkling 2 Mini Step 2: `results/step2/20261205-213619_step2.json`; config
  `configs/step2_inkling.yaml`.
- Inkling 2 Mini Step 3: `results/step3/20261206-170558_step3_F1_n2.json`; config
  `configs/step3_inkling.yaml`.
