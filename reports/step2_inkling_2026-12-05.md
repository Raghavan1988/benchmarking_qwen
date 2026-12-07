# Inkling 2 Mini on H200: Step 2 report

As of 2026-12-05. Status: Step 2 (steady random arrivals on one server) measured for
Inkling 2 Mini, as a comparison with Qwen3.8-27B. Quality not measured.
Qwen3.8-27B results: [step1_progress_2026-12-05.md](step1_progress_2026-12-05.md).

## Summary

> **Inkling 2 Mini (NVFP4 / MXFP8, DSpark speculative decoding, SGLang) serves 1 QPS of LLM
> calls (27K input / 1K output tokens each) on 16 H200 GPUs (4 servers × 4 GPUs) at about
> 2.0 s median, 3.8 s p90, 4.5 s p95 and 5.1 s p99 per call. Qwen3.8-27B needs 32 H200s
> for 4.2 s p90 and 5.0 s p95. These GPU counts include no failover or headroom.**

Confidence: medium for speed, the same method as Qwen's Step 2 (one server at its share of
1 QPS, extrapolated to a fleet by even splitting). Answer quality has not been measured, and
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
- **Sample size.** One run, one seed, 200 calls per rate; each p99 rests on the 2 slowest calls.
  Per-call latencies were not saved, so no confidence intervals were computed.
- **Fleet extrapolated.** Even splitting over N servers is assumed; no load-balancer test.
  The Modal plan allows 10 GPUs at a time, so the 16-GPU fleet cannot be tested there;
  the 8-GPU fleet (2 servers) can.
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
server startup, then 3 rates): **≈ $14**.

## Next steps

1. Quality comparison with Qwen3.8-27B on the task eval set.
2. Step 3 with 2 Inkling servers (8 H200s) behind the load balancer at 1 QPS; fits the
   10-GPU limit.
3. Rerun with per-call latencies saved, more calls per rate and 2 seeds, to tighten p95/p99.

## Where the data is

- Summary JSON: `results/step2/20261205-213619_step2.json` (local, not in git).
- Raw results (server log, GPU telemetry, per-rate JSONL): Modal volume `qwen-bench-results`,
  folder `20261205-213619_step2_I0`.
- Client log: `results/logs/step2_inkling_I0.log`.
- Config: `configs/step2_inkling.yaml`; runner: `bench/modal_step1.py` with
  `BENCH_CONFIG=configs/step2_inkling.yaml`.
