#!/usr/bin/env python3
"""Annual cost formulas (AGENTS.md section 8). Prices are inputs, never hard-coded defaults."""

SECONDS_PER_YEAR = 365 * 24 * 3600


def self_hosted_annual(total_gpus: int, gpu_cost_per_year: float) -> float:
    if total_gpus < 0 or gpu_cost_per_year < 0:
        raise ValueError("inputs must be non-negative")
    return total_gpus * gpu_cost_per_year


def managed_api_annual(capacity_units: float, unit_cost_per_month: float) -> float:
    if capacity_units < 0 or unit_cost_per_month < 0:
        raise ValueError("inputs must be non-negative")
    return capacity_units * unit_cost_per_month * 12


def hybrid_annual(parts: list[tuple[float, float]]) -> float:
    """parts: (share, annual cost of serving 100% of traffic with that option). Shares must sum to 1."""
    if abs(sum(s for s, _ in parts) - 1) > 1e-9:
        raise ValueError("shares must sum to 1")
    return sum(share * cost for share, cost in parts)


def cost_per_million_tokens(annual_cost: float, tokens_per_sec: float) -> float:
    if tokens_per_sec <= 0:
        raise ValueError("tokens_per_sec must be positive")
    return annual_cost / (tokens_per_sec * SECONDS_PER_YEAR) * 1e6
