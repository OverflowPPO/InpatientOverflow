"""Stopping rule used by the policy-iteration experiments."""

import numpy as np


def average_daily_cost(epoch_costs, num_epoch):
    """Convert the mean per-epoch cost recorded by simulation to daily cost."""
    return float(np.mean(epoch_costs) * num_epoch)


def adjacent_cost_gap(cost_history, num_epoch):
    """Return the absolute average-daily-cost gap for the last two iterations."""
    if len(cost_history) < 2:
        return None
    previous = average_daily_cost(cost_history[-2], num_epoch)
    current = average_daily_cost(cost_history[-1], num_epoch)
    return abs(current - previous)


def paper_stopping_criterion(cost_history, num_epoch, tolerance=0.1):
    """Apply the paper's rule: stop when two adjacent costs differ by < delta."""
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    gap = adjacent_cost_gap(cost_history, num_epoch)
    return gap is not None and gap < tolerance, gap
