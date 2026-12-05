# Benchmarking Qwen

Run the same single-GPU, single-prompt text-generation benchmark on a local
RTX 4090 or on Modal. The default model is the public
`Qwen/Qwen2.5-0.5B-Instruct`; choose another compatible Hugging Face causal
language model with `--model`. Model weights must fit in GPU memory. Large
models may exceed the 4090's 24 GB, even in float16.

## Local RTX 4090

Install Python 3.12, an NVIDIA driver compatible with your PyTorch CUDA build,
and the dependencies in a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python benchmark.py --model Qwen/Qwen2.5-0.5B-Instruct --runs 5
```

Use the [PyTorch installation instructions](https://pytorch.org/get-started/locally/)
if your system needs a specific CUDA wheel. CUDA must be available to PyTorch;
the benchmark does not fall back to CPU or split models across GPUs.

## Modal

Install the same requirements locally, authenticate with `modal setup`, and run:

```bash
modal run modal_benchmark.py --model Qwen/Qwen2.5-0.5B-Instruct --gpu L40S
```

Modal defaults to an L40S, not an RTX 4090. Use a Modal-supported GPU type
available to your account with `--gpu`; different GPUs are not directly
equivalent to a 4090. Modal usage incurs charges. A named Modal volume caches
downloaded Hugging Face files between runs. The examples use public models;
gated models require Hugging Face authentication to be configured separately.

## Parameters and measurements

Both entry points accept `--model`, `--revision`, `--prompt`,
`--max-new-tokens`, `--warmup`, `--runs`, and `--dtype` (`float16` or
`bfloat16`). Use the same values and an immutable model revision (a commit SHA)
for comparable runs. The prompt is passed as raw text, not formatted with a
chat template. Generation is greedy, batch size is one, and it may stop early
at an end-of-sequence token.

Each run reports elapsed seconds and the actual number of generated tokens.
The aggregate tokens/second is total generated tokens divided by total elapsed
time. CUDA is synchronized around each measurement. Timing includes the full
`generate` call, including prompt processing, but excludes model loading,
tokenization, warmups, and decoding. Peak GPU memory is PyTorch's peak allocated
memory after resetting the counter following warmup; it includes model weights
and is not total device usage. Results are printed as JSON along with settings,
GPU name, and software versions. This does not measure time to first token,
concurrent serving throughput, or model quality.