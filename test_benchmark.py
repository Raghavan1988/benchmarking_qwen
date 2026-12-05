import argparse
import contextlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from benchmark import benchmark, nonnegative_int, positive_int, summarize


class BenchmarkTests(unittest.TestCase):
    def test_summary_uses_total_tokens_over_total_time(self):
        result = summarize([
            {"seconds": 2.0, "generated_tokens": 10},
            {"seconds": 1.0, "generated_tokens": 5},
        ])
        self.assertEqual(result["mean_seconds"], 1.5)
        self.assertEqual(result["generated_tokens_per_second"], 5.0)

    def test_count_validation(self):
        self.assertEqual(positive_int("1"), 1)
        self.assertEqual(nonnegative_int("0"), 0)
        for parse, value in ((positive_int, "0"), (nonnegative_int, "-1")):
            with self.assertRaises(argparse.ArgumentTypeError):
                parse(value)

    def test_benchmark_measures_only_generated_tokens(self):
        inputs = MagicMock()
        inputs.to.return_value = {"input_ids": SimpleNamespace(shape=(1, 4))}
        tokenizer = MagicMock(return_value=inputs, eos_token_id=2)
        model = MagicMock()
        model.to.return_value.eval.return_value = model
        model.generate.return_value = SimpleNamespace(shape=(1, 7))
        cuda = MagicMock()
        cuda.is_available.return_value = True
        cuda.get_device_name.return_value = "test GPU"
        cuda.max_memory_allocated.return_value = 123
        torch = SimpleNamespace(
            cuda=cuda, manual_seed=MagicMock(), inference_mode=contextlib.nullcontext,
            float16="float16", __version__="test", version=SimpleNamespace(cuda="test"),
        )
        transformers = SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=MagicMock(return_value=tokenizer)),
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=MagicMock(return_value=model)),
            __version__="test",
        )
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            with patch("benchmark.time.perf_counter", side_effect=[10.0, 12.0, 20.0, 21.0]):
                result = benchmark("model", "revision", "prompt", 8, 1, 2, "float16")
        self.assertEqual(model.generate.call_count, 3)
        self.assertEqual(result["input_tokens"], 4)
        self.assertEqual([run["generated_tokens"] for run in result["runs"]], [3, 3])
        self.assertEqual(result["generated_tokens_per_second"], 2.0)
        self.assertEqual(result["peak_gpu_memory_bytes"], 123)
        cuda.reset_peak_memory_stats.assert_called_once()

    def test_cuda_is_required(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        transformers = SimpleNamespace(AutoTokenizer=None, AutoModelForCausalLM=None)
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            with self.assertRaisesRegex(RuntimeError, "CUDA GPU"):
                benchmark("model", "revision", "prompt", 8, 1, 1, "float16")


if __name__ == "__main__":
    unittest.main()
