#!/usr/bin/env python3
"""GPU memory estimator: model weights + KV cache, and how many tokens fit.

Example:
  python -m tools.mem_calc --model qwen3-8b --weight-bytes 1 --gpu-gb 16 --mem-fraction 0.82
"""
import argparse
import math
from dataclasses import dataclass

GiB = 1024 ** 3
GB = 1000 ** 3


@dataclass(frozen=True)
class ModelShape:
    params_b: float      # parameter count, billions
    layers: int
    kv_heads: int
    head_dim: int


# Shapes from the models' config.json files.
MODELS = {
    "qwen3-0.6b": ModelShape(0.6, 28, 8, 128),
    "qwen3-1.7b": ModelShape(1.7, 28, 8, 128),
    "qwen3-4b": ModelShape(4.0, 36, 8, 128),
    "qwen3-8b": ModelShape(8.2, 36, 8, 128),
    "qwen3-14b": ModelShape(14.8, 40, 8, 128),
}


def kv_bytes_per_token(shape: ModelShape, kv_bytes: float = 2.0) -> float:
    """Bytes of KV cache per token: 2 (K and V) x layers x kv_heads x head_dim x bytes/elem."""
    return 2 * shape.layers * shape.kv_heads * shape.head_dim * kv_bytes


def weight_bytes(shape: ModelShape, bytes_per_param: float) -> float:
    return shape.params_b * 1e9 * bytes_per_param


def kv_token_capacity(gpu_bytes: float, mem_fraction: float, weights: float,
                      kv_per_token: float) -> int:
    """Tokens that fit in the KV pool. Returns 0 if the weights do not fit."""
    if not 0 < mem_fraction <= 1:
        raise ValueError("mem_fraction must be in (0, 1]")
    if kv_per_token <= 0:
        raise ValueError("kv_per_token must be positive")
    room = gpu_bytes * mem_fraction - weights
    return max(0, math.floor(room / kv_per_token))


def max_concurrency(kv_tokens: int, input_len: int, output_len: int) -> int:
    """How many requests of this shape can hold their full KV at once."""
    per_req = input_len + output_len
    if per_req <= 0:
        raise ValueError("request length must be positive")
    return kv_tokens // per_req


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="qwen3-8b")
    ap.add_argument("--weight-bytes", type=float, default=1.0, help="2=BF16, 1=FP8, 0.5=4-bit")
    ap.add_argument("--kv-bytes", type=float, default=2.0, help="2=BF16 KV, 1=FP8 KV")
    ap.add_argument("--gpu-gb", type=float, default=16.0, help="GPU memory in GiB as nvidia-smi reports")
    ap.add_argument("--mem-fraction", type=float, default=0.82)
    ap.add_argument("--input-len", type=int, default=27000)
    ap.add_argument("--output-len", type=int, default=1000)
    a = ap.parse_args()

    s = MODELS[a.model]
    w = weight_bytes(s, a.weight_bytes)
    kv = kv_bytes_per_token(s, a.kv_bytes)
    toks = kv_token_capacity(a.gpu_gb * GiB, a.mem_fraction, w, kv)
    print(f"weights        : {w / GB:.1f} GB")
    print(f"KV per token   : {kv / 1024:.0f} KiB")
    print(f"KV pool tokens : {toks:,}")
    print(f"max concurrent : {max_concurrency(toks, a.input_len, a.output_len)} "
          f"(at {a.input_len}+{a.output_len} tokens)")


if __name__ == "__main__":
    main()
