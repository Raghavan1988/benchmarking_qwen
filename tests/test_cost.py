import pytest

from tools.cost import (cost_per_million_tokens, hybrid_annual, managed_api_annual,
                        self_hosted_annual)


def test_self_hosted_annual():
    assert self_hosted_annual(24, 10_000) == 240_000


def test_managed_api_annual_is_monthly_times_12():
    assert managed_api_annual(100, 50) == 60_000


def test_hybrid_50_50():
    assert hybrid_annual([(0.5, 200_000), (0.5, 100_000)]) == 150_000


def test_hybrid_shares_must_sum_to_one():
    with pytest.raises(ValueError):
        hybrid_annual([(0.5, 1), (0.4, 1)])


def test_cost_per_million_tokens():
    # 1 token/s for a year = 31.536M tokens
    assert cost_per_million_tokens(31_536, 1) == pytest.approx(1000)


@pytest.mark.parametrize("fn,args", [
    (self_hosted_annual, (-1, 1)),
    (managed_api_annual, (1, -1)),
    (cost_per_million_tokens, (1, 0)),
])
def test_invalid_inputs_rejected(fn, args):
    with pytest.raises(ValueError):
        fn(*args)
