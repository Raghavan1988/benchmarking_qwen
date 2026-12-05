import pytest

from tools.mem_calc import (GiB, MODELS, kv_bytes_per_token, kv_token_capacity,
                            max_concurrency, weight_bytes)

Q8B = MODELS["qwen3-8b"]


def test_kv_per_token_qwen3_8b_bf16_is_144_kib():
    assert kv_bytes_per_token(Q8B, 2) == 144 * 1024


def test_fp8_kv_halves_bytes_per_token():
    assert kv_bytes_per_token(Q8B, 1) == kv_bytes_per_token(Q8B, 2) / 2


def test_qwen3_14b_kv_per_token_is_160_kib():
    assert kv_bytes_per_token(MODELS["qwen3-14b"], 2) == 160 * 1024


def test_weight_bytes_scale_with_precision():
    assert weight_bytes(Q8B, 2) == pytest.approx(16.4e9)
    assert weight_bytes(Q8B, 1) == pytest.approx(8.2e9)


def test_bf16_8b_does_not_fit_16gb():
    assert kv_token_capacity(16 * GiB, 0.82, weight_bytes(Q8B, 2), kv_bytes_per_token(Q8B)) == 0


def test_fp8_8b_fits_16gb_with_room_for_a_long_prompt():
    toks = kv_token_capacity(16 * GiB, 0.82, weight_bytes(Q8B, 1), kv_bytes_per_token(Q8B))
    assert toks >= 28_000


def test_fp8_kv_roughly_doubles_capacity():
    w = weight_bytes(Q8B, 1)
    bf16 = kv_token_capacity(16 * GiB, 0.82, w, kv_bytes_per_token(Q8B, 2))
    fp8 = kv_token_capacity(16 * GiB, 0.82, w, kv_bytes_per_token(Q8B, 1))
    assert fp8 in (2 * bf16, 2 * bf16 + 1)


def test_max_concurrency_uses_input_plus_output():
    assert max_concurrency(26_927, 27_000, 1_000) == 0
    assert max_concurrency(56_000, 27_000, 1_000) == 2
    assert max_concurrency(26_927, 8_192, 512) == 3


@pytest.mark.parametrize("frac", [0, -0.1, 1.5])
def test_invalid_mem_fraction_rejected(frac):
    with pytest.raises(ValueError):
        kv_token_capacity(16 * GiB, frac, 0, 1)


def test_zero_length_request_rejected():
    with pytest.raises(ValueError):
        max_concurrency(1000, 0, 0)
