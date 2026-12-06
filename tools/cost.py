#!/usr/bin/env python3
"""Annual cost formulas (AGENTS.md section 8).

Each function prices one way of serving the workload for a year:

- ``self_hosted_annual``: run our own GPUs.
- ``managed_api_annual``: buy provisioned capacity from a managed API.
- ``hybrid_annual``: split traffic between several options.

``cost_per_million_tokens`` then puts any of them on a common per-token scale.

Prices are always passed in by the caller, never hard-coded defaults: real prices
stay in untracked local config.
"""

MONTHS_PER_YEAR = 12
SECONDS_PER_YEAR = 365 * 24 * 3600  # 31,536,000 (a 365-day year)
TOKENS_PER_MILLION = 1e6


def self_hosted_annual(total_gpus: int, gpu_cost_per_year: float) -> float:
    """Yearly cost of running ``total_gpus`` GPUs ourselves.

    Args:
        total_gpus: GPUs in the fleet, e.g. ``CapacityPlan.total_gpus``.
        gpu_cost_per_year: all-in operating cost of one GPU for one year.
    """
    if total_gpus < 0 or gpu_cost_per_year < 0:
        raise ValueError("inputs must be non-negative")
    return total_gpus * gpu_cost_per_year


def managed_api_annual(capacity_units: float, unit_cost_per_month: float) -> float:
    """Yearly cost of provisioned-throughput capacity on a managed API.

    Args:
        capacity_units: provisioned units needed to carry the peak load.
        unit_cost_per_month: monthly price of one unit (vendors usually quote monthly).
    """
    if capacity_units < 0 or unit_cost_per_month < 0:
        raise ValueError("inputs must be non-negative")
    monthly_cost = capacity_units * unit_cost_per_month
    return monthly_cost * MONTHS_PER_YEAR


def hybrid_annual(parts: list[tuple[float, float]]) -> float:
    """Yearly cost when traffic is split between several serving options.

    Args:
        parts: one ``(share, full_annual_cost)`` pair per option, where ``share`` is the
            fraction of traffic it serves and ``full_annual_cost`` is what that option
            would cost serving 100% of the traffic. Shares must add up to 1.

    Example: ``hybrid_annual([(0.5, 200_000), (0.5, 100_000)])`` is 150,000.
    """
    total_share = sum(share for share, _ in parts)
    if abs(total_share - 1) > 1e-9:  # tolerance for float rounding, e.g. 0.1 + 0.2 + 0.7
        raise ValueError("shares must sum to 1")
    return sum(share * full_annual_cost for share, full_annual_cost in parts)


def cost_per_million_tokens(annual_cost: float, tokens_per_sec: float) -> float:
    """Cost per million tokens, assuming ``tokens_per_sec`` is served all year round.

    Args:
        annual_cost: yearly cost from any of the functions above.
        tokens_per_sec: average tokens served per second (input, output or both,
            but say which when reporting the result).
    """
    if tokens_per_sec <= 0:
        raise ValueError("tokens_per_sec must be positive")
    annual_tokens = tokens_per_sec * SECONDS_PER_YEAR
    return annual_cost / annual_tokens * TOKENS_PER_MILLION
