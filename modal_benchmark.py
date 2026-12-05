import json

import modal

from benchmark import DEFAULT_MODEL, DEFAULT_PROMPT


app = modal.App("qwen-benchmark")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements("requirements.txt")
    .add_local_python_source("benchmark")
)
cache = modal.Volume.from_name("qwen-huggingface-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu="L40S",
    timeout=3600,
    volumes={"/cache": cache},
)
def run_benchmark(model, revision, prompt, max_new_tokens, warmup, runs, dtype):
    import os

    os.environ["HF_HOME"] = "/cache/huggingface"
    from benchmark import benchmark

    result = benchmark(model, revision, prompt, max_new_tokens, warmup, runs, dtype)
    cache.commit()
    return result


@app.local_entrypoint()
def main(
    model: str = DEFAULT_MODEL,
    revision: str = "main",
    prompt: str = DEFAULT_PROMPT,
    max_new_tokens: int = 128,
    warmup: int = 1,
    runs: int = 5,
    dtype: str = "float16",
    gpu: str = "L40S",
):
    if max_new_tokens <= 0 or warmup < 0 or runs <= 0:
        raise ValueError("max-new-tokens and runs must be positive; warmup must be non-negative.")
    if dtype not in ("float16", "bfloat16"):
        raise ValueError("dtype must be float16 or bfloat16.")
    result = run_benchmark.with_options(gpu=gpu).remote(
        model, revision, prompt, max_new_tokens, warmup, runs, dtype
    )
    print(json.dumps(result, indent=2))
