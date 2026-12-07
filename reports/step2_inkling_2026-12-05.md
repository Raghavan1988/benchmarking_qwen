# Inkling 2 Mini on H200: Steps 2 and 3 report

As of 2026-12-06. Status: Step 2 (steady random arrivals on one server, 2026-12-05) and
Step 3 (2 servers behind the load balancer at 1 QPS, 2026-12-06) measured for Inkling 2 Mini,
as a comparison with Qwen3.8-27B. Quality not measured.
Qwen3.8-27B results: [step1_progress_2026-12-05.md](step1_progress_2026-12-05.md).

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

## Summary

> **Inkling 2 Mini (NVFP4 / MXFP8, DSpark speculative decoding, SGLang) serves 1 QPS of LLM
> calls (27K input / 1K output tokens each) on 8 H200 GPUs (2 servers × 4 GPUs behind a
> least-loaded load balancer) at 2.4 s median, 3.6 s p90, 4.0 s p95 and 4.6 s p99 per call,
> measured over 15 minutes of steady traffic. Qwen3.8-27B needs an estimated 32 H200s for
> 4.2 s p90 and 5.0 s p95. These GPU counts include no failover or headroom.**

| Setup | H200s for 1 QPS | E2E p50 / p90 / p95 / p99 |
|---|---|---|
| Inkling 2 Mini, Step 3: 2 servers behind the load balancer (measured) | 8 | 2.39 / 3.64 / 3.96 / 4.62 s |
| Inkling 2 Mini, Step 2: one server at 0.5 req/s (even split, estimated) | 8 | 2.56 / 5.47 / 6.94 / 7.97 s |
| Inkling 2 Mini, Step 2: one server at 0.25 req/s (even split, estimated) | 16 | 2.03 / 3.77 / 4.52 / 5.11 s |
| Qwen3.8-27B, Step 2: one server at 0.25 req/s (even split, estimated) | 32 | 2.88 / 4.23 / 4.99 / 6.39 s |

Confidence: medium-high for speed. The 8-GPU figure is a measured fleet at 1 QPS (Step 3),
not an extrapolation; one run, 900 calls. Answer quality has not been measured, and
Inkling 2 Mini exists only in 4- and 8-bit formats, which reopens the BF16-only decision.

## Setup

| Item | Value |
|---|---|
| Model | `thinkingmachines/Inkling-2-Mini`: looped mixture of experts, 26.4B total and 5.4B effective active parameters, 128 experts (8 per token), 24 layers with the middle 12 run 3 times |
| Weights | One ~20 GB checkpoint: NVFP4 experts in layers 0–19, MXFP8 in layers 20–23. No BF16 release. |
| Speculative decoding | DSpark, using the 3-layer draft head bundled in the checkpoint |
| Serving stack | Image `lmsysorg/sglang:inkling-2-mini` (Inkling support is not in an SGLang release yet) |
| Layout | TP 4 with EP 4 on 4×H200 (half a node), from SGLang's cookbook recipe for H200. EP must equal TP because the NVFP4 experts cannot be split by TP. The cookbook lists the H200 DSpark recipe as not yet run on H200; it ran without errors here. |
| Recipe flags used | `--attention-backend fa4 --bf16-gemm-backend torch --dtype bfloat16 --page-size 128 --max-running-requests 64` |
| Shared with the Qwen runs | `--context-length 32768 --mem-fraction-static 0.85 --chunked-prefill-size 8192 --disable-radix-cache` |
| Left out of the recipe | `--context-length 131072`, `--enable-multimodal`, reasoning and tool-call parsers, grammar backend: the benchmark sends plain token prompts with no images, chat or tools |
| Load | Poisson arrivals at 0.25, 0.5 and 1.0 req/s; 200 calls per rate after 2 warmup calls; prompts of random tokens, 27,000 in, output forced to 1,000 |
| Run | `20261205-213619_step2_I0`; config `configs/step2_inkling.yaml` |

Every rate completed 200 of 200 calls with 5,400,000 input and 200,000 output tokens, so
every call had exactly the 27K / 1K shape.

## Results: one 4×H200 server

| Rate | 1 QPS needs | Calls in progress (avg) | TTFT p50 / p99 | ITL p50 / p99 | E2E p50 | p90 | p95 | p99 |
|---|---|---|---|---|---|---|---|---|
| 0.25 req/s | 4 servers, 16 H200s | 0.60 | 690 / 1,704 ms | 1.0 / 4.2 ms | 2.03 s | 3.77 s | 4.52 s | 5.11 s |
| 0.5 req/s | 2 servers, 8 H200s | 1.58 | 742 / 2,653 ms | 1.1 / 8.5 ms | 2.56 s | 5.47 s | 6.94 s | 7.97 s |
| 1.0 req/s | 1 server, 4 H200s | 7.57 | 1,069 / 3,278 ms | 1.7 / 145.8 ms | 5.80 s | 15.31 s | 18.13 s | 21.69 s |

DSpark accept length: 6.23 tokens per step on average (accept rate about 0.79 in the
server log). At 1.0 req/s one server is past its limit: calls queue, about 7.6 are in
progress on average, and the tail grows to 15–22 s.

## Comparison with Qwen3.8-27B

Qwen3.8-27B: BF16, TP 8 on 8×H200, MTP speculative decoding (NEXTN, 3 draft steps),
run `20261205-181234_step2_R0`, the same client and server settings.

| H200 GPUs for 1 QPS | Qwen3.8-27B E2E p50 / p90 / p95 / p99 | Inkling 2 Mini E2E p50 / p90 / p95 / p99 |
|---|---|---|
| 32 | 2.88 / 4.23 / 4.99 / 6.39 s | — |
| 24 | 3.04 / 4.84 / 5.17 / 6.94 s | — |
| 16 | 3.46 / 6.73 / 8.07 / 9.43 s | 2.03 / 3.77 / 4.52 / 5.11 s |
| 8 | — | 2.56 / 5.47 / 6.94 / 7.97 s |

At the same load per server (0.25 req/s):

| | Qwen3.8-27B (8×H200) | Inkling 2 Mini (4×H200) |
|---|---|---|
| TTFT p50 | 625 ms | 690 ms |
| TPOT p50 | 2.19 ms | 1.19 ms |
| Accept length | 3.40 | 6.23 |
| E2E p50 | 2.88 s | 2.03 s |

## Step 3 results: 2 servers behind the load balancer at 1 QPS

Run `20261206-170558_step3_F1_n2`, config `configs/step3_inkling.yaml`, runner
`bench/modal_step3.py`. Two servers in I0's layout (TP 4 / EP 4 on 4×H200, DSpark), each
reached through a Modal tunnel, behind `bench/lb.py` (least-loaded routing, at most 8 calls
in service across the fleet). The client sent Poisson arrivals at 1 QPS for 900 calls
(15 minutes), after 2 warmup calls.

| Measure | Value |
|---|---|
| Load | target 1.0 req/s, achieved 0.997 req/s |
| Completed | 896 of 900 (4 rejected as too long, see below) |
| E2E p50 / p90 / p95 / p99 | 2.39 / 3.64 / 3.96 / 4.62 s |
| TTFT p50 / p99 | 921 / 2,121 ms |
| ITL p50 / p99 | 1.0 / 6.0 ms |
| Calls in progress (Little's law) | 1.00/s × 2.51 s = 2.51; measured 2.51 on average, peak 12 |
| Calls in service | peak 8 (the cap) |
| Waits at the load balancer | 21 calls waited more than 10 ms; p99 wait 1.0 s, longest 1.7 s |
| Split between servers | 449 / 453 calls |
| DSpark accept length | 6.13 / 6.18 per server |

On the same 8 GPUs, least-loaded routing cut p99 from 7.97 s (Step 2, blind split) to
4.62 s, and p90 from 5.47 s to 3.64 s. Even split sends a second call to a busy server while
the other is idle; the load balancer avoids that.

**Rejected calls.** The client builds each prompt from 27,000 random token ids, decodes them
to text and sends the text; the server tokenizes it again. Four prompts came out at
31,908–35,999 tokens, above the 32,768-token context limit, and were rejected. On average
the length holds: the two servers prefilled 24.17M tokens for 896 calls plus warmups, about
26,900 per call. Individual calls vary in length, and the 4 longest are missing from the
latency numbers, so the tail is slightly optimistic. Fix for later runs: a context limit of
about 40K, or sending token ids.

**Network.** Calls reach the servers through Modal tunnels. TTFT p50 is 921 ms against
690–742 ms in Step 2 (client next to the server), so the tunnel adds roughly 0.2 s per call,
which a production router next to its servers would not. The runner's "tunnel round trip"
figure (about 1.1 s) times 5 separate `/health` requests that each open a new TLS connection;
it is not the per-call cost.

## Why Inkling 2 Mini is faster

The whole gap is in decoding. Prefill (time to first token) is about the same; time per
output token is about half.

1. **Twice the accepted tokens per step.** DSpark drafts blocks of 8 tokens with a 3-layer
   head and accepts 6.2 on average; Qwen's 1-layer MTP head with 3 draft steps can accept at
   most 4 and averages 3.4. Inkling needs about 160 forward passes for 1,000 tokens, Qwen
   about 295.
2. **Less weight data read per step.** Decode at low load is limited by memory bandwidth.
   Qwen is dense and reads all 27B BF16 parameters (about 54 GB) every step. Inkling uses
   8 of 128 experts per token, about 3.4B active parameters stored in 4–8 bits.
3. **Cheaper attention over the long context.** 20 of Inkling's 24 layers attend only to the
   last 1,024 tokens; 4 layers read the full 27K-token cache. Qwen has 16 full-attention layers.

Prefill was expected to be faster too (about 5× less compute per prompt on half the GPUs)
but was not. Likely causes, not measured: the H200 has no FP4 hardware, so the NVFP4
experts are converted on the fly; mixture-of-experts kernels and expert-parallel
communication cost more than dense matrix multiplies; the looped layers run 3 times; and
the prompt is prefilled in 4 chunks of 8,192 tokens.

## Issues and caveats

- **Quality not measured.** Inkling 2 Mini must be checked against Qwen3.8-27B on the task
  eval set (Phase 5) before it can replace it. Its weights are 4- and 8-bit only.
- **Accept length on random prompts.** Speculative decoding was measured on random-token
  prompts; on real text it can be higher or lower, which moves decode time directly.
- **Sample size.** One run each. Step 2: 200 calls per rate, so each p99 rests on 2 calls.
  Step 3: 900 calls, so p99 rests on 9.
  Per-call latencies were not saved, so no confidence intervals were computed.
- **Fleet.** The 8-GPU fleet (2 servers) was measured behind the load balancer (Step 3).
  The 16-GPU figure is still an even-split estimate; the Modal plan allows 10 GPUs at a time.
- **Prompt length varies.** Prompts are sent as text and re-tokenized by the server: about
  26,900 tokens per call on average, but some calls are much longer; 4 of 900 exceeded the
  32,768-token context limit in Step 3 and were rejected.
- **No failover or headroom** in the GPU counts.
- **Warmup.** Only 2 warmup calls; the image compiles kernels at runtime, which may inflate
  the first measured calls.
- **New stack.** The model and its SGLang support are about three weeks old; the image is
  built from an SGLang pull request, not a release.
- **Post-training.** If the model is fine-tuned, the weights must be re-quantized to
  NVFP4 / MXFP8 and the DSpark head checked or retrained, then this test rerun. The speed
  advantage depends mostly on DSpark's accept length.

## Cost

About 48 minutes of 4×H200 at about $18 per hour (image pull, weight download, 17 minutes of
server startup, then 3 rates): **≈ $14** for Step 2. Step 3: about 31 minutes of 2 × 4×H200
(about $36 per hour) plus a CPU driver: **≈ $19**. Total for Inkling 2 Mini: **≈ $33**.

## Next steps

1. Quality comparison with Qwen3.8-27B on the task eval set.
2. Repeat Step 3 with a larger context limit (no rejected calls), per-call latencies saved
   and a second seed; then a 1-hour soak on 2 servers.
3. Whole-request replay (6 sequential calls with shared context) on the 2-server fleet.

## Where the data is

- Summary JSON: `results/step2/20261205-213619_step2.json` (local, not in git).
- Raw results (server log, GPU telemetry, per-rate JSONL): Modal volume `qwen-bench-results`,
  folder `20261205-213619_step2_I0`.
- Client log: `results/logs/step2_inkling_I0.log`.
- Config: `configs/step2_inkling.yaml`; runner: `bench/modal_step1.py` with
  `BENCH_CONFIG=configs/step2_inkling.yaml`.
- Step 3 summary JSON: `results/step3/20261206-170558_step3_F1_n2.json`; raw results (client
  JSONL, load-balancer stats, both server logs): Modal volume `qwen-bench-results`, folder
  `20261206-170558_step3_F1_n2`; client log `results/logs/step3_inkling_F1.log`.
- Step 3 config: `configs/step3_inkling.yaml`; runner: `bench/modal_step3.py` with
  `BENCH_CONFIG=configs/step3_inkling.yaml --layout F1`.
