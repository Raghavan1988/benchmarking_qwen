import argparse
import json
import time


DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_PROMPT = "Explain how a GPU accelerates machine learning in a few sentences."


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return value


def nonnegative_int(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return value


def summarize(runs):
    total_seconds = sum(run["seconds"] for run in runs)
    total_tokens = sum(run["generated_tokens"] for run in runs)
    return {
        "runs": runs,
        "mean_seconds": total_seconds / len(runs),
        "generated_tokens_per_second": total_tokens / total_seconds,
    }


def benchmark(model, revision, prompt, max_new_tokens, warmup, runs, dtype):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this benchmark.")

    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    model_instance = AutoModelForCausalLM.from_pretrained(
        model, revision=revision, dtype=getattr(torch, dtype)
    ).to("cuda").eval()
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    input_tokens = inputs["input_ids"].shape[-1]

    def generate():
        return model_instance.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    with torch.inference_mode():
        for _ in range(warmup):
            generate()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        measurements = []
        for _ in range(runs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            output = generate()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            measurements.append({
                "seconds": elapsed,
                "generated_tokens": output.shape[-1] - input_tokens,
            })

    result = summarize(measurements)
    result.update({
        "model": model,
        "revision": revision,
        "dtype": dtype,
        "prompt": prompt,
        "input_tokens": input_tokens,
        "max_new_tokens": max_new_tokens,
        "warmup_runs": warmup,
        "gpu": torch.cuda.get_device_name(),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
    })
    return result


def main():
    parser = argparse.ArgumentParser(description="Benchmark Qwen text generation on one CUDA GPU.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=positive_int, default=128)
    parser.add_argument("--warmup", type=nonnegative_int, default=1)
    parser.add_argument("--runs", type=positive_int, default=5)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    args = parser.parse_args()
    print(json.dumps(benchmark(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
