#!/usr/bin/env python3
"""Workload and GPU capacity formulas (AGENTS.md sections 5 and 7)."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Workload:
    base_peak_qps: float
    ramp_fraction: float
    trigger_rate: float
    calls_per_request: float
    input_tokens_per_call: float
    output_tokens_per_call: float

    @property
    def request_qps(self) -> float:
        return self.base_peak_qps * self.ramp_fraction * self.trigger_rate

    @property
    def llm_calls_per_sec(self) -> float:
        return self.request_qps * self.calls_per_request

    @property
    def input_tokens_per_sec(self) -> float:
        return self.llm_calls_per_sec * self.input_tokens_per_call

    @property
    def output_tokens_per_sec(self) -> float:
        return self.llm_calls_per_sec * self.output_tokens_per_call


@dataclass(frozen=True)
class CapacityPlan:
    per_site_load: float
    per_site_load_with_headroom: float
    replicas_per_site: int
    gpus_per_site: int
    total_gpus: int


def plan_capacity(calls_per_sec: float, replica_throughput: float, gpus_per_replica: int,
                  num_sites: int = 3, headroom: float = 0.25,
                  survive_site_loss: bool = True) -> CapacityPlan:
    """GPUs needed so each site carries its share (plus a failed site's share) with headroom."""
    if replica_throughput <= 0:
        raise ValueError("replica_throughput must be positive")
    if num_sites < 1 or (survive_site_loss and num_sites < 2):
        raise ValueError("need at least 2 sites to survive a site loss")
    if calls_per_sec < 0 or headroom < 0 or gpus_per_replica < 1:
        raise ValueError("invalid load, headroom or gpus_per_replica")

    active = num_sites - 1 if survive_site_loss else num_sites
    per_site = calls_per_sec / active
    with_headroom = per_site * (1 + headroom)
    replicas = math.ceil(round(with_headroom / replica_throughput, 9)) if calls_per_sec else 0
    gpus_site = replicas * gpus_per_replica
    return CapacityPlan(per_site, with_headroom, replicas, gpus_site, gpus_site * num_sites)


def request_latency_fits(calls_per_request: int, per_call_latency_s: float, slo_s: float) -> bool:
    """Sequential calls: total time = calls x per-call latency must fit the request SLO."""
    return calls_per_request * per_call_latency_s <= slo_s
