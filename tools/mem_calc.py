#!/usr/bin/env python3
"""GPU memory estimator: model weights + KV cache, and how many tokens fit.

SGLang reserves ``mem_fraction`` of GPU memory for the model weights plus the KV-cache
pool. Whatever the weights leave over holds KV cache, and that pool sets how many
tokens (and so how many concurrent requests) one GPU can keep in flight.

Example:
  python -m tools.mem_calc --model qwen3-8b --weight-bytes 1 --gpu-gb 16 --mem-fraction 0.82
"""
import argparse
import math
from dataclasses import dataclass

GiB = 1024 ** 3  # binary gigabyte: what nvidia-smi and GPU spec sheets report
GB = 1000 ** 3   # decimal gigabyte: used for model weight sizes


@dataclass(frozen=True)
class ModelShape:
    """The parts of a model's architecture that determine its memory use."""

    params_b: float  # parameter count, in billions
    layers: int      # number of transformer layers (num_hidden_layers)
    kv_heads: int    # key/value heads per layer (num_key_value_heads; fewer than query heads with GQA)
    head_dim: int    # size of each attention head


# Shapes from the models' config.json files.
MODELS = {
    "qwen3-0.6b": ModelShape(params_b=0.6, layers=28, kv_heads=8, head_dim=128),
    "qwen3-1.7b": ModelShape(params_b=1.7, layers=28, kv_heads=8, head_dim=128),
    "qwen3-4b": ModelShape(params_b=4.0, layers=36, kv_heads=8, head_dim=128),
    "qwen3-8b": ModelShape(params_b=8.2, layers=36, kv_heads=8, head_dim=128),
    "qwen3-14b": ModelShape(params_b=14.8, layers=40, kv_heads=8, head_dim=128),
}


def kv_bytes_per_token(shape: ModelShape, kv_bytes: float = 2.0) -> float:
    """Bytes of KV cache one token occupies.

    Each layer stores a key and a value vector (the factor 2) for every KV head:
    2 x layers x kv_heads x head_dim x bytes per element (2 for BF16, 1 for FP8).
    """
    return 2 * shape.layers * shape.kv_heads * shape.head_dim * kv_bytes


def weight_bytes(shape: ModelShape, bytes_per_param: float) -> float:
    """Bytes the model weights occupy (2 for BF16, 1 for FP8, 0.5 for 4-bit)."""
    return shape.params_b * 1e9 * bytes_per_param


def kv_token_capacity(gpu_bytes: float, mem_fraction: float, weights: float,
                      kv_per_token: float) -> int:
    """Number of tokens that fit in the KV-cache pool. Returns 0 if the weights do not fit.

    Args:
        gpu_bytes: total GPU memory in bytes.
        mem_fraction: share of GPU memory SGLang may use for weights + KV cache
            (``--mem-fraction-static``); the rest is left for activations and CUDA graphs.
        weights: bytes taken by the model weights (``weight_bytes``).
        kv_per_token: bytes of KV cache per token (``kv_bytes_per_token``).
    """
    if not 0 < mem_fraction <= 1:
        raise ValueError("mem_fraction must be in (0, 1]")
    if kv_per_token <= 0:
        raise ValueError("kv_per_token must be positive")

    kv_pool_bytes = gpu_bytes * mem_fraction - weights  # negative when the weights don't fit
    return max(0, math.floor(kv_pool_bytes / kv_per_token))


def max_concurrency(kv_tokens: int, input_len: int, output_len: int) -> int:
    """How many requests of this shape can hold their full KV cache at once.

    Worst case: assumes no prefix sharing between requests, and each request keeps
    its whole prompt plus its full output in the cache.
    """
    tokens_per_request = input_len + output_len
    if tokens_per_request <= 0:
        raise ValueError("request length must be positive")
    return kv_tokens // tokens_per_request


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=MODELS, default="qwen3-8b")
    ap.add_argument("--weight-bytes", type=float, default=1.0, help="2=BF16, 1=FP8, 0.5=4-bit")
    ap.add_argument("--kv-bytes", type=float, default=2.0, help="2=BF16 KV, 1=FP8 KV")
    ap.add_argument("--gpu-gb", type=float, default=16.0, help="GPU memory in GiB as nvidia-smi reports")
    ap.add_argument("--mem-fraction", type=float, default=0.82,
                    help="SGLang --mem-fraction-static")
    ap.add_argument("--input-len", type=int, default=27000, help="prompt tokens per request")
    ap.add_argument("--output-len", type=int, default=1000, help="output tokens per request")
    args = ap.parse_args()

    shape = MODELS[args.model]
    weights = weight_bytes(shape, args.weight_bytes)
    kv_per_token = kv_bytes_per_token(shape, args.kv_bytes)
    kv_tokens = kv_token_capacity(args.gpu_gb * GiB, args.mem_fraction, weights, kv_per_token)
    concurrency = max_concurrency(kv_tokens, args.input_len, args.output_len)

    print(f"weights        : {weights / GB:.1f} GB")
    print(f"KV per token   : {kv_per_token / 1024:.0f} KiB")
    print(f"KV pool tokens : {kv_tokens:,}")
    print(f"max concurrent : {concurrency} (at {args.input_len}+{args.output_len} tokens)")


if __name__ == "__main__":
    main()
