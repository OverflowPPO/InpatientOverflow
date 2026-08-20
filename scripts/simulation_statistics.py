"""Reproducible batch-means uncertainty estimates for simulation costs."""

import math

import numpy as np

try:
    from scipy import stats
except ModuleNotFoundError:  # pragma: no cover - exercised only without scipy.
    stats = None


DEFAULT_BLOCK_DAYS = 1000
DEFAULT_CONFIDENCE_LEVEL = 0.95


T_CRITICAL_95_FALLBACK = {
    1: 12.706204736,
    7: 2.364624252,
    19: 2.093024054,
    99: 1.984216952,
    999: 1.962341461,
}


def student_t_critical_value(confidence_level, degrees_of_freedom):
    alpha = 1.0 - confidence_level
    if stats is not None:
        return stats.t.ppf(1.0 - alpha / 2.0, df=degrees_of_freedom)
    if confidence_level == DEFAULT_CONFIDENCE_LEVEL:
        try:
            return T_CRITICAL_95_FALLBACK[degrees_of_freedom]
        except KeyError:
            pass
    raise RuntimeError(
        "scipy is required for this confidence level or block count"
    )


def summarize_daily_costs(
    daily_costs,
    block_days=DEFAULT_BLOCK_DAYS,
    confidence_level=DEFAULT_CONFIDENCE_LEVEL,
):
    """Return a mean, batch-means SE, and Student-t confidence interval.

    Blocks are consecutive and non-overlapping. Any incomplete final block is
    excluded from uncertainty estimation but retained in the overall mean.
    """
    daily_costs = np.asarray(daily_costs, dtype=float).reshape(-1)
    if block_days < 1:
        raise ValueError("block_days must be at least 1")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    if len(daily_costs) < 2 * block_days:
        raise ValueError(
            "at least two complete blocks are required: got "
            + str(len(daily_costs))
            + " days for block_days="
            + str(block_days)
        )

    block_count = len(daily_costs) // block_days
    usable_days = block_count * block_days
    block_means = daily_costs[:usable_days].reshape(block_count, block_days).mean(axis=1)
    block_se = block_means.std(ddof=1) / math.sqrt(block_count)
    critical_value = student_t_critical_value(
        confidence_level,
        block_count - 1,
    )
    mean = daily_costs.mean()
    half_width = critical_value * block_se

    return {
        "daily_cost_mean": float(mean),
        "block_days": int(block_days),
        "block_count": int(block_count),
        "block_mean_se": float(block_se),
        "confidence_level": float(confidence_level),
        "t_critical_value": float(critical_value),
        "ci_half_width": float(half_width),
        "ci_lower": float(mean - half_width),
        "ci_upper": float(mean + half_width),
        "observed_days": int(len(daily_costs)),
        "uncertainty_days": int(usable_days),
        "discarded_tail_days": int(len(daily_costs) - usable_days),
        "block_means": block_means,
        # Diagnostic only. Do not use this serial-independence estimate for
        # tables or error bars.
        "naive_daily_se_diagnostic": float(
            daily_costs.std(ddof=1) / math.sqrt(len(daily_costs))
        ),
    }
