# Plan: Benchmarking Qwen on a single RTX 4090 (Laptop, 16 GB) with SGLang

This plan applies the framework in [AGENTS.md](AGENTS.md) to the GPU in this machine.

> **Status (2026-12-05): paused.** Work moved to Qwen3.8-27B on H200 (see AGENTS.md section 0).
> The Qwen3-8B-FP8 B0 profile-M sweep finished concurrency 1 and 2; at concurrency 4 the GPU
> faulted ("GPU requires reset") and the server stopped. The cause is not resolved.

## 0. Hardware on this machine (checked)

| Item | Value |
|------|-------|
| GPU | GeForce RTX 4090 **Laptop** GPU (Ada, sm_89) |
| VRAM | **16 GB** (16,376 MiB). This is *not* the 24 GB desktop card |
| VRAM in use at idle | ~15 MiB (the Intel iGPU drives the display, so almost all 16 GB is free) |
| Max SM clock | 3105 MHz; the driver does not report a power limit (laptop TGP) |
| Driver / CUDA | 580.178 / toolkit 13.5 |
| System RAM | 30 GB |
| SGLang | not installed yet |

What follows from this:
- **TP = 1 only** (one GPU). No tensor, expert or data parallelism across GPUs.
- Ada supports **FP8** tensor cores, so FP8 weights and an FP8 KV cache are the main ways to save memory.
- A laptop GPU slows down when it gets hot or runs on battery. Every run must record clocks, temperature and power,
  and be done on AC power with a fixed performance profile.
- The results check the **method and tooling** and show the **relative effect** of each optimization.
  They are *not* a direct estimate of data-center (H100/H200-class) capacity.

---

## 1. Model selection

### Memory budget (16 GB)

```
usable for SGLang  ≈ 16 GB × mem_fraction_static (0.80–0.85) ≈ 13–13.5 GB   → weights + KV cache
left over          ≈ 2.5–3 GB                                               → activations, CUDA graphs, workspace
KV bytes / token   = 2 (K,V) × layers × kv_heads × head_dim × bytes_per_elem
```

| Model | Weights | KV / token (BF16 / FP8) | KV room left | Max tokens in KV (BF16 / FP8 KV) | Verdict |
|-------|---------|-------------------------|--------------|-------------------------------|---------|
| Qwen3-8B BF16 | ~16.4 GB | 144 / 72 KiB | none | — | ❌ does not fit |
| **Qwen3-8B-FP8** | ~9 GB | 144 / 72 KiB | ~4 GB | ~27K / ~55K | ✅ **primary** |
| Qwen3-4B BF16 | ~8 GB | 144 / 72 KiB | ~5 GB | ~34K / ~68K | ✅ BF16 reference |
| **Qwen3-4B-FP8** | ~4.5 GB | 144 / 72 KiB | ~8.5 GB | ~58K / ~117K | ✅ **concurrency companion** |
| Qwen3-14B-AWQ (4-bit) | ~10 GB | 160 / 80 KiB | ~3 GB | ~19K / ~38K | ⚠️ stretch, short context only |
| Qwen3-30B-A3B (4-bit) | ~17 GB | — | none | — | ❌ does not fit |
| Qwen3-0.6B / 1.7B | 1.2 / 3.4 GB | 112–144 KiB | — | — | used as draft models / smoke tests |

All Qwen3 dense models in this table use 8 KV heads × 128 head_dim (36 layers for 4B/8B, 40 for 14B, 28 for 0.6B/1.7B).
Check these against each model's `config.json` before running, and record the actual KV pool size that SGLang
prints at startup (`max_total_num_tokens`).

### Decision

- **Primary model: `Qwen/Qwen3-8B-FP8`.** It is the strongest Qwen model that fits with a usable KV cache.
  Its native 32K context also covers the long-prompt profile (27K in + 1K out).
- **Companion: `Qwen/Qwen3-4B-FP8`** (plus `Qwen3-4B` BF16 as the quality reference).
  It shows how much a smaller model buys in concurrency and throughput on the same GPU.
- **Stretch: `Qwen/Qwen3-14B-AWQ`**, for the short and medium profiles only, to see where the quality gain stops paying for itself.
- **Speculative-decoding drafts:** an EAGLE-3 draft head for Qwen3-8B (a community checkpoint, if one is available for
  the pinned SGLang version), and `Qwen3-0.6B` as a standalone draft model. Budget ~0.5–1.5 GB extra VRAM for the draft.

Qwen3 models "think" by default. For serving benchmarks that use random tokens this doesn't matter.
For the quality and replay runs, set `enable_thinking=False` in the chat template, or record that thinking was on.

---

## 2. Workload profiles (scaled to 16 GB)

The full production-like shape (27K in / 1K out, 6 sequential calls) barely fits on this GPU, so it becomes one profile among several:

| Profile | Input tokens | Output tokens | Calls / request | Max concurrency that fits (8B-FP8, FP8 KV) | Purpose |
|---------|-------------|---------------|-----------------|---------------------------------------------|---------|
| S | 2,048 | 256 | 1 | ~20+ | Decode-bound throughput, batching behavior |
| M | 8,192 | 512 | 1 | ~6 | Balanced; main saturation sweeps |
| L | 27,000 | 1,000 | 1 | 1–2 | The production shape; prefill-heavy |
| R (replay) | 4K shared prefix + 1–2K growing context per call | 512 | 3 / 6 / 10 (p50/p90/p99) | 2–4 requests in flight | Request-level, multi-call workflow (AGENTS.md Phase 3) |

Output length is forced (ignore EOS), so decode cost stays controlled.

---

## 3. Environment setup (Phase 0)

```bash
cd ~/benchmarking_qwen
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install "sglang[all]"            # pin the exact version in requirements.lock once it works
python -c "import sglang, torch; print(sglang.__version__, torch.__version__, torch.cuda.get_device_name())"
huggingface-cli download Qwen/Qwen3-8B-FP8
huggingface-cli download Qwen/Qwen3-4B-FP8
```

- Set the laptop to performance mode and plug it into AC. Close other GPU apps.
- Log telemetry during every run:
  `nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.used,utilization.gpu --format=csv -l 1 > results/<run_id>/gpu.csv`
- Each run writes `run_manifest.json` (SGLang/torch/driver versions, model revision, server args, client args).
- Smoke test with `Qwen/Qwen3-0.6B` first, to prove the pipeline end to end.

---

## 4. Server configurations

Baseline (primary):
```bash
python -m sglang.launch_server --model-path Qwen/Qwen3-8B-FP8 \
  --context-length 32768 --mem-fraction-static 0.82 \
  --chunked-prefill-size 4096 --max-running-requests 16 \
  --enable-metrics --port 30000
```

Variants (change one at a time):

| ID | Change | Flag(s) (check against the pinned version) |
|----|--------|--------------------------------------|
| B0 | Baseline | as above |
| B1 | FP8 KV cache | `--kv-cache-dtype fp8_e5m2` |
| B2 | Radix (prefix) cache off | `--disable-radix-cache` (to measure how much reuse helps in profile R) |
| B3 | Chunked prefill size | `--chunked-prefill-size {2048, 4096, 8192}` |
| B4 | Memory fraction | `--mem-fraction-static {0.78, 0.82, 0.88}` (watch for OOM) |
| B5 | CUDA graph batch size | `--cuda-graph-max-bs {8, 16, 32}` / `--disable-cuda-graph` |
| S1 | EAGLE-3 spec decode | `--speculative-algorithm EAGLE3 --speculative-draft-model-path <draft> --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4` |
| S2 | Standalone small draft | Qwen3-0.6B as draft model (if supported by the pinned version) |
| Best | Best combination of the above | — |

Run the same matrix (at least B0, B1, S1) for Qwen3-4B-FP8, and run B0 for Qwen3-14B-AWQ on profiles S and M.

---

## 5. Benchmark phases

**Phase 1 — Raw throughput (no HTTP)**
```bash
python -m sglang.bench_one_batch --model-path Qwen/Qwen3-8B-FP8 \
  --batch-size 1 4 8 16 --input-len 2048 8192 --output-len 256
```
Record prefill tok/s and decode tok/s for each batch size.

**Phase 2 — Serving sweeps (per model × config × profile S/M/L)**
```bash
python -m sglang.bench_serving --backend sglang --port 30000 \
  --dataset-name random --random-input-len 8192 --random-output-len 512 \
  --random-range-ratio 1 --num-prompts 100 --max-concurrency {1,2,4,8,16} \
  --output-file results/<run_id>/serving.jsonl
```
Then repeat with Poisson `--request-rate` at 0.25× to 2× the saturation point. Record TTFT, ITL and E2E at p50/p90/p99,
req/s, tok/s, KV usage, cache-hit rate and errors.
**Operating point** = the highest req/s where every SLO holds. Starter SLOs for this GPU (set in `configs/slo.yaml`):
TTFT p90 ≤ 2 s for S/M, ≤ 8 s for L; ITL p90 ≤ 60 ms.

**Phase 3 — Request-level replay (profile R)**
Use `bench/workflow_replay.py`: Poisson arrivals of whole requests. Each request is K sequential calls (K drawn
from 3/6/10) that share a prefix and a growing context. Measure request-level E2E p50/p90/p99 with the radix cache on
and off (B0 vs B2), and with and without speculative decoding.

**Phase 4 — Quality parity**
Run a fixed eval subset (for example ~200 items each from a math/reasoning set and an instruction-following set) on
Qwen3-4B BF16 vs FP8, Qwen3-8B-FP8, Qwen3-8B-FP8 + FP8 KV, and Qwen3-14B-AWQ. Use the same prompts, temperature 0
and the same thinking setting. Speculative decoding must give the same greedy output as without it.

**Phase 5 — Soak / thermal**
Run 30–60 min at the chosen operating point on Qwen3-8B-FP8. Plot req/s, ITL and SM clock over time to show
thermal throttling, and report sustained numbers, not burst numbers.

---

## 6. Expected outputs

1. A **fit table**: model × config → weights GB, KV pool tokens, the largest profile that runs, the highest concurrency reached.
2. **Throughput–latency curves** per model and profile (req/s vs TTFT p90 and ITL p90).
3. **Optimization deltas** vs B0: FP8 KV, chunked prefill, radix cache, EAGLE-3 (with acceptance length).
4. **Request-level table** for profile R: E2E p90/p99 for K = 3/6/10.
5. **Quality table**: score per config vs the BF16 reference.
6. **Sustained vs burst** throughput (thermal impact).
7. A **sizing example** using `tools/capacity.py` with the measured per-GPU throughput, labeled
   *"consumer-GPU, low confidence for data-center sizing"*.

---

## 7. Order of work

1. Set up the environment and smoke-test with Qwen3-0.6B (Phase 0).
2. Build the tools: `mem_calc.py` (reproduce the fit table above), the `run_serving.py` sweep wrapper, the telemetry logger.
3. Run Qwen3-8B-FP8 B0 through Phase 1 and 2, profiles S/M/L.
4. Run variants B1–B5 and S1 on Qwen3-8B-FP8, profile M.
5. Run Qwen3-4B-FP8 (B0, B1, S1) and Qwen3-14B-AWQ (B0, S/M).
6. Build the replay client and run Phase 3.
7. Phase 4 quality, Phase 5 soak.
8. `report.py` → `reports/rtx4090_laptop_qwen3.md`.

## 8. Risks

| Risk | Mitigation |
|------|------------|
| OOM at startup or under long prompts | Lower `--mem-fraction-static`, use FP8 KV, cap `--max-running-requests`, use smaller chunked prefill |
| Thermal or power throttling skews results | AC power, performance mode, log clocks, report sustained numbers, rest between runs |
| A kernel or quant format is unsupported on sm_89 for the pinned SGLang version | Fall back to another format (FP8 → AWQ/GPTQ); record it in the manifest |
| EAGLE-3 draft not available for the model | Use a standalone Qwen3-0.6B draft, or skip spec decoding and note it |
| Thinking-mode tokens inflate output | Force output length in serving runs; set `enable_thinking=False` for quality and replay runs |
