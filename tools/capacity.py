#!/usr/bin/env python3
"""Workload and GPU capacity formulas (AGENTS.md sections 5 and 7).

Two steps turn business traffic into a GPU count:

1. ``Workload`` converts peak user traffic into LLM calls and tokens per second.
2. ``plan_capacity`` converts LLM calls per second into replicas and GPUs, using the
   per-replica throughput measured in the benchmarks.

``request_latency_fits`` is a separate check: adding GPUs raises throughput, but it does
not shorten a request made of several sequential LLM calls.
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Workload:
    """Peak traffic description for one LLM-backed feature (AGENTS.md section 5).

    Use P90 values for the per-request and per-call fields, as the method specifies.
    """

    base_peak_qps: float           # peak requests/s for the surface the feature sits on
    ramp_fraction: float           # share of that traffic in the rollout, e.g. 0.01 for 1%
    trigger_rate: float            # share of ramped requests that actually invoke the LLM feature
    calls_per_request: float       # sequential LLM calls per user request (P90)
    input_tokens_per_call: float   # prompt tokens per LLM call (P90)
    output_tokens_per_call: float  # generated tokens per LLM call (P90)

    @property
    def request_qps(self) -> float:
        """User requests per second that reach the LLM feature at peak."""
        return self.base_peak_qps * self.ramp_fraction * self.trigger_rate

    @property
    def llm_calls_per_sec(self) -> float:
        """LLM calls per second: each user request fans out into several calls."""
        return self.request_qps * self.calls_per_request

    @property
    def input_tokens_per_sec(self) -> float:
        """Prompt tokens per second the serving fleet must prefill."""
        return self.llm_calls_per_sec * self.input_tokens_per_call

    @property
    def output_tokens_per_sec(self) -> float:
        """Generated tokens per second the serving fleet must decode."""
        return self.llm_calls_per_sec * self.output_tokens_per_call


@dataclass(frozen=True)
class CapacityPlan:
    """Result of ``plan_capacity``. Loads are in LLM calls per second."""

    per_site_load: float                # load each site carries (after any site-loss failover)
    per_site_load_with_headroom: float  # per_site_load plus the safety headroom
    replicas_per_site: int              # serving replicas needed at each site
    gpus_per_site: int                  # replicas_per_site x gpus_per_replica
    total_gpus: int                     # gpus_per_site x num_sites


def plan_capacity(calls_per_sec: float, replica_throughput: float, gpus_per_replica: int,
                  num_sites: int = 3, headroom: float = 0.25,
                  survive_site_loss: bool = True) -> CapacityPlan:
    """Return the GPUs needed to serve ``calls_per_sec`` across ``num_sites`` sites.

    Every site is provisioned identically. With ``survive_site_loss``, the remaining sites
    must carry the whole load when one site is down, so the load is divided by
    ``num_sites - 1`` instead of ``num_sites``.

    Args:
        calls_per_sec: peak LLM calls per second (``Workload.llm_calls_per_sec``).
        replica_throughput: calls/s one replica sustains at the operating point, where
            every latency SLO still holds (benchmark Phases 2 and 3).
        gpus_per_replica: GPUs in one replica (TP x PP).
        num_sites: number of sites (data centers) the fleet is spread over.
        headroom: spare capacity on top of the load, e.g. 0.25 for 25%.
        survive_site_loss: size each site to absorb a failed site's share.
    """
    if replica_throughput <= 0:
        raise ValueError("replica_throughput must be positive")
    if num_sites < 1 or (survive_site_loss and num_sites < 2):
        raise ValueError("need at least 2 sites to survive a site loss")
    if calls_per_sec < 0 or headroom < 0 or gpus_per_replica < 1:
        raise ValueError("invalid load, headroom or gpus_per_replica")

    # Sites that share the load: one fewer when we must ride out a site failure.
    serving_sites = num_sites - 1 if survive_site_loss else num_sites
    per_site_load = calls_per_sec / serving_sites
    per_site_load_with_headroom = per_site_load * (1 + headroom)

    if calls_per_sec == 0:
        replicas_per_site = 0
    else:
        # Round before ceil so float noise (e.g. 2.0000000001) does not add a whole replica.
        replicas_needed = round(per_site_load_with_headroom / replica_throughput, 9)
        replicas_per_site = math.ceil(replicas_needed)

    gpus_per_site = replicas_per_site * gpus_per_replica
    return CapacityPlan(
        per_site_load=per_site_load,
        per_site_load_with_headroom=per_site_load_with_headroom,
        replicas_per_site=replicas_per_site,
        gpus_per_site=gpus_per_site,
        total_gpus=gpus_per_site * num_sites,
    )


def request_latency_fits(calls_per_request: int, per_call_latency_s: float, slo_s: float) -> bool:
    """Check whether a request made of sequential LLM calls meets its latency SLO.

    The calls run one after another, so their latencies add up:
    ``calls_per_request x per_call_latency_s`` must be at most ``slo_s``.
    If this fails, more GPUs will not help; the fix is faster calls (e.g. speculative
    decoding, a smaller model) or fewer / parallel calls.
    """
    total_latency_s = calls_per_request * per_call_latency_s
    return total_latency_s <= slo_s
