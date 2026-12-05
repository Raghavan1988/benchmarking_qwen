import pytest

from tools.capacity import Workload, plan_capacity, request_latency_fits

EXAMPLE = Workload(base_peak_qps=117, ramp_fraction=0.01, trigger_rate=0.10,
                   calls_per_request=6, input_tokens_per_call=27_000, output_tokens_per_call=1_000)


def test_workload_example_from_agent_md():
    assert EXAMPLE.request_qps == pytest.approx(0.117)
    assert EXAMPLE.llm_calls_per_sec == pytest.approx(0.702)
    assert EXAMPLE.llm_calls_per_sec * 60 == pytest.approx(42.12)
    assert EXAMPLE.input_tokens_per_sec == pytest.approx(18_954)
    assert EXAMPLE.output_tokens_per_sec == pytest.approx(702)


def test_capacity_example_with_spec_decoding():
    p = plan_capacity(0.702, replica_throughput=0.55, gpus_per_replica=8)
    assert p.per_site_load == pytest.approx(0.351)
    assert p.per_site_load_with_headroom == pytest.approx(0.43875)
    assert (p.replicas_per_site, p.gpus_per_site, p.total_gpus) == (1, 8, 24)


def test_capacity_example_without_spec_decoding():
    p = plan_capacity(0.702, replica_throughput=0.316, gpus_per_replica=8)
    assert (p.replicas_per_site, p.total_gpus) == (2, 48)


def test_no_failover_spreads_load_over_all_sites():
    p = plan_capacity(0.9, replica_throughput=0.5, gpus_per_replica=1,
                      num_sites=3, headroom=0, survive_site_loss=False)
    assert p.per_site_load == pytest.approx(0.3)
    assert p.total_gpus == 3


def test_exact_fit_does_not_round_up_an_extra_replica():
    p = plan_capacity(1.0, replica_throughput=0.5, gpus_per_replica=1,
                      num_sites=2, headroom=0, survive_site_loss=False)
    assert p.replicas_per_site == 1


def test_zero_load_needs_no_gpus():
    assert plan_capacity(0, 0.5, 8).total_gpus == 0


def test_single_site_cannot_survive_site_loss():
    with pytest.raises(ValueError):
        plan_capacity(1, 1, 1, num_sites=1)


def test_non_positive_throughput_rejected():
    with pytest.raises(ValueError):
        plan_capacity(1, 0, 8)


def test_request_latency_fits():
    assert request_latency_fits(6, 4.33, 29)       # 25.98 s
    assert not request_latency_fits(6, 6.34, 29)   # 38.04 s
